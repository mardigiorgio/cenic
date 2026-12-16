# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What does the plate gripper actually do under the initial policy's noise?

Drives the gripper action dims with (a) the initial policy's noise N(0, std)
per step, (b) a constant close, (c) a constant open, (d) a sign flip every
step, and prints the carriage position every few steps plus the total travel.
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-PlatePick-Trossen-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--std", type=float, default=1.5)
parser.add_argument("--seed", type=int, default=42)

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

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        env_cfg.episode_length_s = 60.0
        apply_solver_choice(env_cfg, args_cli.solver)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        robot = u.scene["robot"]
        am = u.action_manager
        arm_dim = am.get_term("arm_action").action_dim
        gdim = am.get_term("gripper_action").action_dim
        gterm = am.get_term("gripper_action")
        cid, _ = robot.find_joints("follower_left_left_carriage_joint")
        print(
            f"[grip] gripper action dims {gdim}, scale {gterm.cfg.scale}, offset default {gterm.cfg.use_default_offset}, clip {gterm.cfg.clip}"
        )
        act_cfg = robot.actuators
        for name, a in act_cfg.items():
            names = list(a.joint_names)
            if any("carriage" in n for n in names):
                print(
                    f"[grip] actuator '{name}': stiffness {a.stiffness[0].tolist()} damping {a.damping[0].tolist()} effort_limit {getattr(a, 'effort_limit_sim', None) if not torch.is_tensor(getattr(a, 'effort_limit_sim', None)) else a.effort_limit_sim[0].tolist()} velocity_limit {getattr(a, 'velocity_limit_sim', None) if not torch.is_tensor(getattr(a, 'velocity_limit_sim', None)) else a.velocity_limit_sim[0].tolist()}"
                )
        gen = torch.Generator(device=u.device).manual_seed(args_cli.seed)
        scenarios = {
            f"noise N(0,{args_cli.std}) on ALL dims": "noise",
            "gripper constant -1 (close), arm 0": "close",
            "gripper constant +1 (open), arm 0": "open",
            "gripper alternating +1/-1 each step, arm 0": "flip",
        }
        with torch.inference_mode():
            for title, mode in scenarios.items():
                env.reset()
                pos = []
                for i in range(args_cli.steps):
                    a = torch.zeros(args_cli.num_envs, am.total_action_dim, device=u.device)
                    if mode == "noise":
                        a = torch.randn(a.shape, generator=gen, device=u.device) * args_cli.std
                    elif mode == "close":
                        a[:, arm_dim:] = -1.0
                    elif mode == "open":
                        a[:, arm_dim:] = 1.0
                    else:
                        a[:, arm_dim:] = 1.0 if i % 2 == 0 else -1.0
                    env.step(a)
                    pos.append(robot.data.joint_pos.torch[:, cid[0]].clone())
                P = torch.stack(pos) * 1000.0  # mm, (steps, envs)
                travel = P.diff(dim=0).abs().sum(dim=0)
                print(f"\n[grip] {title}")
                print("       step: " + " ".join(f"{i:5d}" for i in range(0, args_cli.steps, 5)))
                print("  env0 [mm]: " + " ".join(f"{P[i, 0]:5.1f}" for i in range(0, args_cli.steps, 5)))
                print("  mean [mm]: " + " ".join(f"{P[i].mean():5.1f}" for i in range(0, args_cli.steps, 5)))
                print(
                    f"  carriage range over the run: min {P.min():.1f} mm, max {P.max():.1f} mm; total travel per env median {travel.median():.1f} mm over {args_cli.steps} steps; per-step |dq| max {P.diff(dim=0).abs().max():.2f} mm"
                )
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
