# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Whether the staged tree-load charge of the rig-standard hang reaches the reward terms when it is meant to.

The training env (IsaacContrib-MugHang-Trossen-Std-v0, built with S2R_HANG_TREE_LOAD_COST_SCHEDULE set) carries the
charge as two reward terms whose weights a curriculum term moves. The probe puts the env's step counter and the
curriculum's success rate where it wants them, runs the env's curriculum, and reads the two weights back from the
reward manager. What they are held to comes from ``--expect`` ("<cost>@<learning iteration>,...", the schedule the run
is meant to have) and from the runner's own steps per iteration, never from the config's parsed copy:

- no charge before the first stage's iteration, however well the hang succeeds;
- no charge past that iteration while the hang does not succeed;
- once it succeeds, the weight goes from zero to the first cost over the ramp, halfway there at half the ramp;
- it stays at the first cost until the second stage's iteration, then goes on to the second cost the same way;
- it never comes off when success falls afterwards, and both terms carry the same weight throughout.

    S2R_HANG_TREE_LOAD_COST_SCHEDULE="10@3000,40@4000" ./isaaclab.sh -p scripts/probes/probe_tree_load_schedule.py \\
        --solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--expect", type=str, default=os.environ.get("S2R_HANG_TREE_LOAD_COST_SCHEDULE", ""))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

TERMS = ("tree_load_mug", "tree_load_arm")


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    stages = [(float(k.split("@")[0]), int(k.split("@")[1])) for k in args_cli.expect.split(",") if k.strip()]
    if len(stages) != 2:
        raise SystemExit("give a two-stage schedule in --expect or S2R_HANG_TREE_LOAD_COST_SCHEDULE")
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    per_it = int(agent_cfg.num_steps_per_env)
    (cost1, it1), (cost2, it2) = stages
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        env.reset()
        cm = u.curriculum_manager
        ramps = [cm._term_cfgs[cm.active_terms.index(f"{name}_ramp")] for name in TERMS]
        ramp = int(ramps[0].params["ramp_steps"])
        nobody = torch.zeros(0, dtype=torch.long, device=u.device)
        first, second = it1 * per_it, it2 * per_it
        late = first + ramp  # the hang starts to succeed one ramp after the first stage's iteration
        if late + ramp >= second:
            raise SystemExit("the stages are too close for this probe: the first ramp would not end before the second")

        def weights_at(step: int, success: float) -> list[float]:
            u.common_step_counter = step
            for cfg in ramps:
                cfg.func._rate = success
            cm.compute(env_ids=nobody)
            return [float(u.reward_manager.get_term_cfg(name).weight) for name in TERMS]

        # (label, env step, success rate, the weight both terms must have)
        plan = [
            ("at the start, hang succeeding", 0, 1.0, 0.0),
            ("halfway to the first stage, hang succeeding", first // 2, 1.0, 0.0),
            ("one step before the first stage, hang succeeding", first - 1, 1.0, 0.0),
            ("at the first stage, hang failing", first, 0.0, 0.0),
            ("one step before the hang succeeds", late - 1, 0.0, 0.0),
            ("hang succeeds: the first ramp starts", late, 1.0, 0.0),
            ("half the first ramp", late + ramp // 2, 1.0, -cost1 / 2.0),
            ("the first ramp ends", late + ramp, 1.0, -cost1),
            ("one step before the second stage", second - 1, 1.0, -cost1),
            ("the second ramp starts", second, 1.0, -cost1),
            ("half the second ramp", second + ramp // 2, 1.0, -(cost1 + cost2) / 2.0),
            ("the second ramp ends", second + ramp, 1.0, -cost2),
            ("long after", second + 20 * ramp, 1.0, -cost2),
            ("long after, hang failing", second + 21 * ramp, 0.0, -cost2),
        ]
        rows, checks = [], {}
        for label, step, success, want in plan:
            got = weights_at(step, success)
            rows.append({"label": label, "env_step": step, "success_rate": success, "weights": got, "want": want})
            print(f"[tree-load-schedule] step {step:>7} success {success}: {got} (want {want}) {label}", flush=True)
            checks[label] = all(abs(g - want) < 1e-6 for g in got)
        out = {
            "expect": stages,
            "steps_per_iteration": per_it,
            "ramp_env_steps": ramp,
            "rows": rows,
            "checks": checks,
            "pass": all(checks.values()),
        }
        failed = [k for k, v in checks.items() if not v]
        print(
            f"[tree-load-schedule] {len(checks) - len(failed)}/{len(checks)} checks pass",
            "ALL PASS" if out["pass"] else f"FAIL {failed}",
            flush=True,
        )
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(out, f, indent=1)
        env.close()
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
