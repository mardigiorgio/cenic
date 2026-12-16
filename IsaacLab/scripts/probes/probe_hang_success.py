# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does the standard hang's success test fire for a hung mug and only for one?

Half the worlds place the mug on the live tree's goal pose (the authored hung pose, carried by the free tree's
placement), the other half leave it on its table mark; the arm stays at home with zero actions. After the settle the
probe reads the ``hung`` term's consecutive hung count and latched success per world, and where the mug ended up.
The test passes when every placed mug that stays on the tree counts as hung and latched, and no table mug does.

    ./isaaclab.sh -p scripts/probes/probe_hang_success.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-Play-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seconds", type=float, default=3.0)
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

    from isaaclab.utils.math import combine_frame_transforms

    from isaaclab_tasks.contrib.trossen_mug_tree.standard_hang import _threaded
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg import _GATE_PARAMS
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        env.reset()
        robot, obj = u.scene["robot"], u.scene["object"]
        placed = torch.arange(n, device=u.device) < n // 2
        with torch.inference_mode():
            command = u.command_manager.get_command("object_pose")
            goal_p, goal_q = combine_frame_transforms(
                robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3], command[:, 3:7]
            )
            pose = torch.cat([obj.data.root_pos_w.torch.clone(), obj.data.root_quat_w.torch.clone()], dim=-1)
            pose[placed, :3] = goal_p[placed]
            pose[placed, 3:7] = goal_q[placed]
            obj.write_root_pose_to_sim(pose)
            obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=u.device))
            zero = torch.zeros(n, u.action_manager.total_action_dim, device=u.device)
            hung_term = u.reward_manager.get_term_cfg("hung").func
            steps = int(round(args_cli.seconds / u.step_dt))
            for _ in range(steps):
                env.step(zero)
            count = hung_term._count.clone()
            latched = hung_term._succeeded.clone()
            threaded = _threaded(u, **_GATE_PARAMS).bool()
            dz_goal = (obj.data.root_pos_w.torch - goal_p).norm(dim=-1)
        res = {
            "worlds_placed": int(placed.sum()),
            "placed_threaded_at_end": int((threaded & placed).sum()),
            "placed_hung_latched": int((latched & placed).sum()),
            "placed_hung_count_median": float(count[placed].median()),
            "placed_dist_to_goal_m_median": float(dz_goal[placed].median()),
            "table_hung_latched": int((latched & ~placed).sum()),
            "table_threaded": int((threaded & ~placed).sum()),
            "steps": steps,
        }
        res["pass"] = bool(
            res["placed_hung_latched"] == res["placed_threaded_at_end"] > 0 and res["table_hung_latched"] == 0
        )
        for k, v in res.items():
            print(f"[hang-success] {k}: {v}")
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(res, f, indent=1)
        env.close()
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
