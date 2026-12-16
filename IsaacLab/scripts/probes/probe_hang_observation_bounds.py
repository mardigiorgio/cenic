# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rig-standard hang's observation of a mug that left the table.

Nothing below the table stops a falling mug, so its position runs away; the policy group's ``object_position`` term
holds it inside the workspace box. After a few zero-action steps the probe moves the mug of every other world far
below the table and reads the policy group:

1. in the untouched worlds the term is the mug's position in the robot root frame, unchanged;
2. in the moved worlds every component lies inside the box and the height reads the box's floor;
3. every value of the group is finite, and per term the largest magnitude is reported.

``--raw`` puts the unbounded term back: check 2 must then fail.

    ./isaaclab.sh -p scripts/probes/probe_hang_observation_bounds.py --solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--drop_m", type=float, default=40.0, help="how far below the table the moved mugs are put")
parser.add_argument("--raw", action="store_true", help="observe the unbounded position (the check must fail)")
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

    from isaaclab_tasks.contrib.trossen_mug_lift import mdp as lift_mdp
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import HANG_WORKSPACE_LOWER, HANG_WORKSPACE_UPPER
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        if args_cli.raw:
            env_cfg.observations.policy.object_position.func = lift_mdp.object_position_in_robot_root_frame
            env_cfg.observations.policy.object_position.params = {}
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        om = u.observation_manager
        names = list(om.active_terms["policy"])
        dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["policy"]]
        starts = [sum(dims[:i]) for i in range(len(dims))]
        k = names.index("object_position")
        hist = dims[k] // 3
        obj = u.scene["object"]
        lo = torch.tensor(HANG_WORKSPACE_LOWER, device=dev)
        hi = torch.tensor(HANG_WORKSPACE_UPPER, device=dev)

        env.reset()
        zero = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
        for _ in range(5):
            env.step(zero)
        moved = torch.arange(n, device=dev) % 2 == 1
        pose = torch.cat([obj.data.root_pos_w.torch, obj.data.root_quat_w.torch], dim=-1).clone()
        pose[moved, 2] -= args_cli.drop_m
        ids = torch.nonzero(moved).flatten()
        obj.write_root_pose_to_sim(pose[ids], env_ids=ids)
        obj.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=ids)

        raw = lift_mdp.object_position_in_robot_root_frame(u)
        group = om.compute_group("policy", update_history=True)
        # the newest entry of the term's history
        seen = group[:, starts[k] : starts[k] + dims[k]].reshape(n, hist, 3)[:, -1]
        res = {
            "worlds": n,
            "moved": int(moved.sum()),
            "box": [list(HANG_WORKSPACE_LOWER), list(HANG_WORKSPACE_UPPER)],
            "raw_height_of_the_moved_min_max": [float(raw[moved, 2].min()), float(raw[moved, 2].max())],
            "untouched_term_minus_position_max": float((seen[~moved] - raw[~moved]).abs().max()),
            "moved_outside_the_box": int(((seen[moved] < lo - 1e-6) | (seen[moved] > hi + 1e-6)).any(dim=1).sum()),
            "moved_height_minus_floor_max": float((seen[moved, 2] - lo[2]).abs().max()),
            "group_all_finite": bool(torch.isfinite(group).all()),
            "largest_magnitude_by_term": {
                name: round(float(group[:, s : s + d].abs().max()), 3) for name, s, d in zip(names, starts, dims)
            },
        }
        checks = {
            "untouched worlds read the position itself": res["untouched_term_minus_position_max"] < 1e-6,
            "the untouched mugs are inside the box": bool(((raw[~moved] > lo) & (raw[~moved] < hi)).all()),
            "the moved mugs are far below it": res["raw_height_of_the_moved_min_max"][1] < lo[2].item() - 1.0,
            "moved worlds read a point of the box": res["moved_outside_the_box"] == 0,
            "moved worlds read the floor's height": res["moved_height_minus_floor_max"] < 1e-6,
            "the group is finite": res["group_all_finite"],
        }
        res["checks"] = checks
        res["pass"] = all(checks.values())
        print(f"[obs-bounds] RESULT {json.dumps(res)}", flush=True)
        for name, ok in checks.items():
            print(f"[obs-bounds] {'PASS' if ok else 'FAIL'}: {name}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(res, f, indent=1)
        env.close()
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
