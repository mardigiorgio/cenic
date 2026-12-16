# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Whether the stages of the rig-standard hang's paced charges reach what they are meant to move.

The training env (IsaacContrib-MugHang-Trossen-Std-v0, built with S2R_HANG_PACED_CHARGES=1 and both charges set) keeps
one progress value in its ``tree_difficulty`` curriculum term. For each value in ``--progress`` the term is put there,
the env is reset (the curriculum runs, then the reset events), and three things are read back from the env:

- the weights of the tree-load and approach-speed reward terms;
- the tree's mass in every world, in units of its authored mass;
- the stage the learner's noise is read from.

Checks, against the config's own end points and never against the interpolation in between:

- with the progress at or below 1 every tree is inside the heavy bracket, at or above 2 inside the real bracket, and
  in between strictly between the two brackets;
- each charge's weight is its full value times the progress held to [0, 1];
- the noise stage is the progress less 2, held to [0, 1].

    S2R_HANG_PACED_CHARGES=1 S2R_HANG_TREE_LOAD_COST=40 S2R_HANG_APPROACH_SPEED_COST_PER_M=3000 ./isaaclab.sh -p scripts/probes/probe_hang_paced_stages.py --solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--progress", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import gymnasium as gym

    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (
        HANG_APPROACH_SPEED_COST_PER_M,
        HANG_PACED_CHARGES,
        HANG_STAGE_ATTRS,
        HANG_TREE_LOAD_COST,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    assert HANG_PACED_CHARGES and HANG_TREE_LOAD_COST > 0.0 and HANG_APPROACH_SPEED_COST_PER_M > 0.0, (
        "set S2R_HANG_PACED_CHARGES=1 and both charges"
    )
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        heavy = tuple(env_cfg.events.tree_mass.params["start_range"])
        real = tuple(env_cfg.events.tree_mass.params["end_range"])
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        tree = u.scene["tree"]
        authored = tree.data.body_mass.torch[:, 0].clone()
        cm = u.curriculum_manager
        term = cm._term_cfgs[cm.active_terms.index("tree_difficulty")].func
        full = {
            "tree_load_mug": -HANG_TREE_LOAD_COST,
            "tree_load_arm": -HANG_TREE_LOAD_COST,
            "approach_speed": -HANG_APPROACH_SPEED_COST_PER_M,
        }
        rows, checks = [], {}
        for p in args_cli.progress:
            term._progress = p
            env.reset()
            scale = (tree.data.body_mass.torch[:, 0] / authored).cpu()
            weights = {name: float(u.reward_manager.get_term_cfg(name).weight) for name in full}
            noise_stage = float(getattr(u, HANG_STAGE_ATTRS[2]))
            row = {
                "progress": p,
                "tree_mass_scale_min_max": [round(float(scale.min()), 4), round(float(scale.max()), 4)],
                "weights": weights,
                "noise_stage": noise_stage,
            }
            rows.append(row)
            print(f"[paced-stages] {row}", flush=True)
            lo, hi = float(scale.min()), float(scale.max())
            if p <= 1.0:
                mass_ok = heavy[0] - 1e-3 <= lo and hi <= heavy[1] + 1e-3
            elif p >= 2.0:
                mass_ok = real[0] - 1e-4 <= lo and hi <= real[1] + 1e-4
            else:
                mass_ok = real[1] < lo and hi < heavy[0]
            fraction = min(max(p, 0.0), 1.0)
            checks[f"progress {p}: tree mass in its bracket"] = bool(mass_ok)
            checks[f"progress {p}: charge weights"] = all(abs(weights[k] - fraction * full[k]) < 1e-6 for k in full)
            checks[f"progress {p}: noise stage"] = abs(noise_stage - min(max(p - 2.0, 0.0), 1.0)) < 1e-9
        out = {
            "heavy_bracket": heavy,
            "real_bracket": real,
            "rows": rows,
            "checks": checks,
            "pass": all(checks.values()),
        }
        failed = [k for k, v in checks.items() if not v]
        print(
            f"[paced-stages] {len(checks) - len(failed)}/{len(checks)} checks pass",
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
