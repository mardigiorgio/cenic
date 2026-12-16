# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What a trained slide policy does after the mug arrives: per env, the arrival step,
whether the end effector then backs away from the mug, how far, whether the arm goes
still, and whether the mug leaves the goal again. Kitless (state policy).

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_slide_arrival.py \\
      --load_run 2026-09-05_22-26-12_icf-adaptive-slide-s42 --checkpoint model_999.pt \\
      --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-v0")
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, default="model_999.pt")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--goal_tol", type=float, default=0.05)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils.math import combine_frame_transforms  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def main() -> int:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    apply_solver_choice(env_cfg, args_cli.solver)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
    )
    path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run, args_cli.checkpoint)
    runner.load(path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    robot, obj = u.scene["robot"], u.scene["object"]
    ee = u.scene["ee_frame"]
    arm_ids, _ = robot.find_joints(["follower_left_joint_[0-5]"])
    n, T = args_cli.num_envs, args_cli.steps
    goal_d = torch.zeros(T, n, device=u.device)
    ee_d = torch.zeros(T, n, device=u.device)
    speed = torch.zeros(T, n, device=u.device)
    act_n = torch.zeros(T, n, device=u.device)
    ended = torch.full((n,), T, device=u.device, dtype=torch.long)  # first step at which an env reset
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(T):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            ended = torch.where((dones > 0) & (ended == T), torch.full_like(ended, t), ended)
            cmd = u.command_manager.get_command("object_pose")
            des_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, cmd[:, :3])
            goal_d[t] = torch.norm(des_w[:, :2] - obj.data.root_pos_w.torch[:, :2], dim=1)
            ee_d[t] = torch.norm(ee.data.target_pos_w[:, 0, :] - obj.data.root_pos_w.torch, dim=1)
            speed[t] = torch.linalg.vector_norm(robot.data.joint_vel.torch[:, arm_ids], dim=1)
            act_n[t] = torch.linalg.vector_norm(actions, dim=1)
    arrived = goal_d < args_cli.goal_tol
    t_arr = torch.where(arrived.any(0), arrived.float().argmax(0), torch.full((n,), -1, device=u.device))
    rows = []
    for e in range(n):
        ta = int(t_arr[e])
        if ta < 0 or ta >= int(ended[e]):
            rows.append((e, -1, float("nan"), float("nan"), float("nan"), False, float("nan")))
            continue
        post = slice(ta, int(ended[e]))  # the episode's remaining steps, not the next episode's
        retreat = float((ee_d[post, e] - ee_d[ta, e]).max())
        left = bool((goal_d[post, e] > args_cli.goal_tol).any())
        rows.append(
            (e, ta, float(ee_d[ta, e]), retreat, float(speed[post, e].mean()), left, float(act_n[post, e].mean()))
        )
    arr = [r for r in rows if r[1] >= 0]
    m = max(1, len(arr))

    def mean(k: int) -> float:
        return sum(r[k] for r in arr) / m

    print(f"[arrival] {len(arr)}/{n} envs reach the goal within {T} steps; mean arrival step {mean(1):.0f}")
    print(f"[arrival] EE-mug distance at arrival: mean {mean(2):.3f} m")
    print(
        f"[arrival] post-arrival EE back-off (max increase of EE-mug distance): mean {mean(3):.3f} m; "
        f"envs backing off > 0.05 m: {sum(1 for r in arr if r[3] > 0.05)}/{len(arr)}"
    )
    print(f"[arrival] post-arrival mean arm joint speed {mean(4):.2f} rad/s; mean |action| {mean(6):.2f}")
    print(f"[arrival] mug leaves the goal again after arriving: {sum(1 for r in arr if r[5])}/{len(arr)}")
    # delivery stage machine: at the end of the episode, has the arm peeled away with the mug still at the goal?
    last = (ended - 1).clamp(min=0)
    ee_end = ee_d[last, torch.arange(n, device=u.device)]
    goal_end = goal_d[last, torch.arange(n, device=u.device)]
    peeled = (ee_end >= 0.25) & (goal_end < args_cli.goal_tol)
    print(
        f"[arrival] episode end: EE-mug distance mean {ee_end.mean():.3f} m; peeled away (>= 0.25 m) with the mug "
        f"at the goal: {int(peeled.sum())}/{n}; mug at goal at the end: {int((goal_end < args_cli.goal_tol).sum())}/{n}"
    )
    # a time profile of the fleet: goal distance, EE distance, speed at a few steps
    for t in (0, 20, 40, 60, 80, 100, 120, 149):
        if t < T:
            print(
                print(
                    f"[profile] t={t:3d}  goal {goal_d[t].mean():.3f}  ee-mug {ee_d[t].mean():.3f}  "
                    f"arm speed {speed[t].mean():.2f}  |act| {act_n[t].mean():.2f}"
                )
            )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
