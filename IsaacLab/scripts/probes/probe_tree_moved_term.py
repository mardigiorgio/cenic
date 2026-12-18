# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The tree's from-placement limit (trossen_mug_tree.mdp.tree_moved) against trees moved by a known amount.

The slow teacher should detect both a slide and a lean without ending the episode, then clear
the flag when the tree returns to its placement. A zero action keeps the arm still.
Profiles with a hard tree termination retain the following reset checks:

* untouched trees end no episode, wherever the placement randomization put them (the placements span more than a
  centimetre, so a limit measured from one common spot would not be the same for all of them);
* trees set down ``max_shift - margin`` from their own placement end no episode;
* trees set down ``max_shift + margin`` from their own placement end the episode in exactly those worlds, in the step
  after the move, whichever direction they were moved in;
* after those resets the limit holds from the new placement: the reset worlds end no further episode;
* trees leaned over to less than ``max_tilt`` (an edge of the base on the table) end no episode, trees leaned past it
  end the episode in exactly those worlds, in the step after.

    ./isaaclab.sh -p scripts/probes/probe_tree_moved_term.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument(
    "--margin", type=float, default=0.01, help="how far inside and outside the limit the trees are set down [m]"
)
parser.add_argument(
    "--tilt_margin",
    type=float,
    nargs=2,
    default=(0.035, 0.06),
    help="how far inside and outside the tilt limit the trees are leaned [rad]; a leaned tree falls back while the"
    " step runs, so the outside margin is the larger",
)
parser.add_argument("--base_radius", type=float, default=0.077, help="radius of the tree's base [m]")
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import math

    import gymnasium as gym
    import torch

    from isaaclab.utils.math import quat_from_angle_axis, quat_mul

    from isaaclab_tasks.contrib.trossen_mug_tree import mdp as tree_mdp
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        env_cfg.events.reset_held_start.params["fraction"] = 0.0
        recovery = env_cfg.terminations.tree_toppled is None
        if recovery:
            limits = env_cfg.rewards.progress.params["tree_limits"]
        else:
            env_cfg.terminations.tree_toppled.func = tree_mdp.tree_moved
            limits = env_cfg.terminations.tree_toppled.params
        max_shift, max_tilt = float(limits["max_shift"]), float(limits["max_tilt"])
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        tree = u.scene["tree"]
        tm = u.termination_manager
        zero = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
        env.reset()
        placed = (tree.data.root_pos_w.torch - u.scene.env_origins)[:, :2].clone()
        spread = float(torch.linalg.vector_norm(placed - placed.mean(dim=0), dim=-1).max())

        def run(steps: int) -> torch.Tensor:
            ended = torch.zeros(n, dtype=torch.bool, device=dev)
            for _ in range(steps):
                with torch.inference_mode():
                    env.step(zero)
                ended |= tm.terminated if recovery else tm.get_term("tree_toppled").bool()
            return ended

        def set_down(ids: torch.Tensor, dist: float) -> None:
            pose = torch.cat([tree.data.root_pos_w.torch[ids], tree.data.root_quat_w.torch[ids]], dim=1).clone()
            ang = torch.arange(ids.shape[0], device=dev, dtype=torch.float32) * (2.0 * math.pi / max(1, ids.shape[0]))
            pose[:, 0] += dist * torch.cos(ang)
            pose[:, 1] += dist * torch.sin(ang)
            tree.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            tree.write_root_velocity_to_sim_index(root_velocity=torch.zeros(ids.shape[0], 6, device=dev), env_ids=ids)

        def lean(ids: torch.Tensor, angle: float) -> None:
            """Lean the trees by ``angle`` about a horizontal axis through their origin, a different axis per tree,
            raised so the low edge of the base rests on the table."""
            pose = torch.cat([tree.data.root_pos_w.torch[ids], tree.data.root_quat_w.torch[ids]], dim=1).clone()
            ang = torch.arange(ids.shape[0], device=dev, dtype=torch.float32) * (2.0 * math.pi / max(1, ids.shape[0]))
            axis = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)
            pose[:, 3:7] = quat_mul(quat_from_angle_axis(torch.full_like(ang, angle), axis), pose[:, 3:7])
            pose[:, 2] += args_cli.base_radius * math.sin(angle)
            tree.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            tree.write_root_velocity_to_sim_index(root_velocity=torch.zeros(ids.shape[0], 6, device=dev), env_ids=ids)

        if recovery:
            progress = u.reward_manager.get_term_cfg("progress").func
            original = torch.cat([tree.data.root_pos_w.torch, tree.data.root_quat_w.torch], dim=1).clone()
            ids = torch.arange(n, device=dev)
            third = n // 3
            ended = run(5)
            set_down(ids[:third], max_shift + args_cli.margin)
            lean(ids[third : 2 * third], max_tilt + args_cli.tilt_margin[1])
            ended |= run(1)
            observed = progress.tree_outside.clone()
            tree.write_root_pose_to_sim_index(root_pose=original, env_ids=ids)
            tree.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=ids)
            ended |= run(5)
            res = {
                "worlds": n,
                "shift_detected": int(observed[:third].sum()),
                "tilt_detected": int(observed[third : 2 * third].sum()),
                "episodes_ended": int(ended.sum()),
                "still_outside": int(progress.tree_outside.sum()),
                "pass": bool(
                    third and (observed == (ids < 2 * third)).all() and not ended.any()
                    and not progress.tree_outside.any() and (u.episode_length_buf == 11).all()
                ),
            }
            print("[tree-recovery] RESULT " + json.dumps(res), flush=True)
            if args_cli.out:
                with open(args_cli.out, "w") as f:
                    json.dump(res, f, indent=1)
            env.close()
            return 0 if res["pass"] else 1

        untouched = run(15)
        third = n // 3
        inside, outside = torch.arange(0, third, device=dev), torch.arange(third, 2 * third, device=dev)
        set_down(inside, max_shift - args_cli.margin)
        set_down(outside, max_shift + args_cli.margin)
        after_move = run(2)
        expected = torch.zeros(n, dtype=torch.bool, device=dev)
        expected[outside] = True
        later = run(15)
        rest = torch.arange(2 * third, n, device=dev)
        lean_in, lean_out = rest[: rest.shape[0] // 2], rest[rest.shape[0] // 2 :]
        lean(lean_in, max_tilt - args_cli.tilt_margin[0])
        lean(lean_out, max_tilt + args_cli.tilt_margin[1])
        after_lean = run(2)
        expected_lean = torch.zeros(n, dtype=torch.bool, device=dev)
        expected_lean[lean_out] = True
        later_lean = run(15)
        res = {
            "worlds": n,
            "max_shift_m": max_shift,
            "placement_spread_m": round(spread, 4),
            "ended_untouched": int(untouched.sum()),
            "ended_inside_the_limit": int(after_move[inside].sum()),
            "ended_outside_the_limit": [int(after_move[outside].sum()), int(outside.shape[0])],
            "ended_not_moved": int(after_move[2 * third :].sum()),
            "ended_after_the_resets": int(later[outside].sum() + later[2 * third :].sum()),
            "max_tilt_rad": max_tilt,
            "ended_leaned_inside_the_limit": int(after_lean[lean_in].sum() + later_lean[lean_in].sum()),
            "ended_leaned_outside_the_limit": [int(after_lean[lean_out].sum()), int(lean_out.shape[0])],
            "ended_not_leaned": int(after_lean[: 2 * third].sum()),
            "ended_after_the_lean_resets": int(later_lean[lean_out].sum()),
        }
        checks = [
            spread > 0.01,
            res["ended_untouched"] == 0,
            res["ended_inside_the_limit"] == 0,
            bool((after_move == expected).all()),
            res["ended_after_the_resets"] == 0,
            res["ended_leaned_inside_the_limit"] == 0,
            bool((after_lean == expected_lean).all()),
            res["ended_after_the_lean_resets"] == 0,
        ]
        res["pass"] = all(checks)
        print("[tree-moved] RESULT " + json.dumps(res), flush=True)
        if args_cli.out:
            json.dump(res, open(args_cli.out, "w"), indent=1)
        env.close()
        return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
