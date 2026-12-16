# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The per-episode squeeze of the rig gripper (S2R_GRIP_FORCE_RANGE_N, trossen_mug_slide.mdp.randomize_grip_force),
against the force the pads put on the held object.

The rig-standard hang (``--task tree``) or board pick (``--task board``) with every world started from a recorded
state that holds the object clear of everything else. A carriage's position drive stopped short of its commanded position by the mug pushes with its stiffness
times the distance it stopped short, up to its force limit, and an object held still by two opposed pads is pressed
by each with what its carriage pushes; its weight is small beside it. So:

1. the limits written: both carriages of a world carry one value, inside the bracket, the worlds between them cover
   the bracket, and the arm's joints keep one limit across the worlds;
2. the squeeze: with the arm holding its pose, each pad presses the object with the smaller of its world's limit and
   its drive's stiffness times the distance its carriage stopped short; reported: in how many worlds both pads
   press with the limit, which is where the bracket decides the squeeze (``--limit_binds`` requires it of every
   world);
3. a new episode draws anew: the limits of most worlds change at the reset.

``--break one_carriage`` writes the draw to one carriage only; the checks must fail.

    S2R_GRIP_FORCE_RANGE_N=40,85 TROSSEN_RAILS=1 ./isaaclab.sh -p scripts/probes/probe_grip_force_range.py physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

import warp as wp

wp.config.enable_backward = False

TASKS = {"tree": "IsaacContrib-MugHang-Trossen-Std-v0", "board": "IsaacContrib-BoardPick-Trossen-v0"}
# the recorded start every world takes: the mug mid-carry, the board above the rack on its way to the goal
HELD_LEVEL = {"tree": 10, "board": 3}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", type=str, default="tree", choices=tuple(TASKS))
parser.add_argument("--held_level", type=int, default=None, help="the recorded start every world takes")
parser.add_argument("--tolerance", type=float, default=0.05, help="relative tolerance on a pad's force")
parser.add_argument(
    "--limit_binds", action="store_true", help="require the force limit to set the squeeze in every world"
)
parser.add_argument("--break", dest="break_", type=str, default="", choices=("", "one_carriage"))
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
    import torch

    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import S2R_GRIP_FORCE_RANGE_N
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    if not S2R_GRIP_FORCE_RANGE_N:
        raise SystemExit("the bracket is off: run with S2R_GRIP_FORCE_RANGE_N=<low>,<high>")
    low, high = S2R_GRIP_FORCE_RANGE_N
    TASK = TASKS[args_cli.task]
    level = HELD_LEVEL[args_cli.task] if args_cli.held_level is None else args_cli.held_level
    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        env_cfg.episode_length_s = 600.0
        if args_cli.task == "tree":
            mass = env_cfg.events.tree_mass.params
            mass["end_range"] = tuple(mass["start_range"])
        start = env_cfg.events.reset_held_start.params
        start["fraction"] = 1.0
        start["trajectory"] = [st for st in start["trajectory"] if st["level"] == level]
        start["skip_env_ids"] = ()
        if len(start["trajectory"]) != 1:
            raise SystemExit(f"the task has {len(start['trajectory'])} recorded starts at level {level}")
        if args_cli.break_ == "one_carriage":
            names = env_cfg.events.grip_force.params["asset_cfg"].joint_names
            env_cfg.events.grip_force.params["asset_cfg"].joint_names = names[:1]
        env = gym.make(TASK, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        am = u.action_manager
        terms = list(am.active_terms)
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        a1 = a0 + am.action_term_dim[terms.index("arm_action")]
        arm = am.get_term("arm_action")
        robot = u.scene["robot"]
        carriages, _ = robot.find_joints(".*_carriage_joint")
        arm_joints, _ = robot.find_joints("follower_left_joint_[0-5]")
        fails: list[str] = []

        def quantiles(x):
            return [round(float(v), 3) for v in torch.quantile(x.float(), torch.tensor([0.0, 0.5, 1.0], device=dev))]

        def limits():
            return robot.data.joint_effort_limits.torch[:, carriages].clone()

        def hold_action():
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, a0:a1] = (robot.data.joint_pos.torch[:, arm._joint_ids] - arm._offset) / arm._scale
            return act

        u.reset()
        drawn = limits()
        arm_limits = robot.data.joint_effort_limits.torch[:, arm_joints]
        report = {
            "task": TASK,
            "held_level": level,
            "num_envs": n,
            "bracket_n": [low, high],
            "break": args_cli.break_,
            "carriage_limit_n_min_median_max": quantiles(drawn),
            "carriages_differ_n_max": round(float((drawn[:, 0] - drawn[:, 1]).abs().max()), 4),
            "arm_limit_spread_max": round(
                float((arm_limits.max(dim=0).values - arm_limits.min(dim=0).values).max()), 5
            ),
        }
        # 1. the limits written
        if float((drawn[:, 0] - drawn[:, 1]).abs().max()) > 1e-4:
            fails.append(f"the two carriages of a world differ by {report['carriages_differ_n_max']} N")
        if float(drawn.min()) < low - 1e-3 or float(drawn.max()) > high + 1e-3:
            fails.append(f"a limit of {quantiles(drawn)} N lies outside the bracket")
        if float(drawn[:, 0].max() - drawn[:, 0].min()) < 0.8 * (high - low):
            fails.append(
                f"the worlds cover {float(drawn[:, 0].max() - drawn[:, 0].min()):.1f} N of a {high - low:.1f} N bracket"
            )
        if report["arm_limit_spread_max"] > 1e-4:
            fails.append("the arm's limits differ between the worlds")

        # 2. the squeeze
        act = hold_action()
        second = int(round(1.0 / u.step_dt))
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        for _ in range(2 * second):
            _, _, done, trunc, _ = u.step(act)
            ended |= done | trunc
        pads = torch.zeros(n, 2, device=dev)
        for _ in range(second // 2):
            _, _, done, trunc, _ = u.step(act)
            ended |= done | trunc
            pads += _pad_force_mags(u, "pad_object_contact")[:, :2]
        pads /= second // 2
        stiffness = robot.data.joint_stiffness.torch[:, carriages]
        short = (robot.data.joint_pos.torch[:, carriages] - robot.data.joint_pos_target.torch[:, carriages]).abs()
        spring = stiffness * short
        # the limit sets a world's squeeze when both pads press with it: one carriage at its limit pushes the mug
        # along until the other's spring force is the same
        binds = ((pads - drawn).abs() < args_cli.tolerance * drawn).all(dim=1)
        # the sensor's pads and the carriages are not in one order: a world's two pads against its two drives, sorted
        expected = torch.minimum(drawn, spring).sort(dim=1).values
        ratio = pads.sort(dim=1).values / expected
        report["squeeze"] = {
            "episodes_ended": int(ended.sum()),
            "pad_force_n_min_median_max": quantiles(pads),
            "pad_force_over_expected_min_median_max": quantiles(ratio),
            "stopped_short_mm_min_median_max": quantiles(1e3 * short),
            "stiffness_n_per_m_min_median_max": quantiles(stiffness),
            "stiffness_times_short_n_min_median_max": quantiles(spring),
            "worlds_where_the_limit_sets_the_squeeze": int(binds.sum()),
        }
        if bool(ended.any()):
            fails.append(f"{int(ended.sum())} episodes ended during the hold")
        if float((ratio - 1.0).abs().max()) > args_cli.tolerance:
            fails.append(
                f"a pad presses with {float(ratio.min()):.3f}..{float(ratio.max()):.3f} of what its drive pushes"
            )
        if args_cli.limit_binds and int(binds.sum()) < n:
            fails.append(f"the force limit sets the squeeze in {int(binds.sum())} of {n} worlds")

        # 3. a new episode draws anew
        u.reset()
        again = limits()
        changed = (again[:, 0] - drawn[:, 0]).abs() > 0.01 * (high - low)
        report["changed_at_reset"] = int(changed.sum())
        if int(changed.sum()) < 0.9 * n:
            fails.append(f"only {int(changed.sum())} of {n} worlds drew a new limit at the reset")
        if float((again[:, 0] - again[:, 1]).abs().max()) > 1e-4:
            fails.append("the two carriages of a world differ after the reset")

        report["fails"] = fails
        print("[grip-force] " + json.dumps(report), flush=True)
        for f in fails:
            print(f"[grip-force] FAIL: {f}", flush=True)
        print(f"[grip-force] {'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
