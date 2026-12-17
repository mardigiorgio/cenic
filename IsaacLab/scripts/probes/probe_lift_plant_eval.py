# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does a lift checkpoint pick the mug up from home, carry it to the goal and hold it there, and how fast does it move?

The deterministic policy runs full episodes in the evaluation variant of the task (every episode from the
home pose, no reset bank). An episode is a success when the mug stays within ``--pos_tol`` of the commanded
goal for the last ``--hold_steps`` steps while both pads press it. Slow pickup also checks the grip
geometry, opposing forces and lift height throughout that window. The goal is 23 cm above
the table, so a mug that never leaves the table cannot pass: ``--zero_policy`` replaces the checkpoint with
zero actions and must report zero successes, which is the check that this score can fail.

Alongside the score it reports what a rig operator needs to know about the motion: the largest speed each arm
joint reaches, the share of steps any arm joint spends above ``--slow`` rad/s, when the mug leaves the table
and when it arrives, the weakest pad's force while holding, and the mug's tilt at the end.

    ./isaaclab.sh -p scripts/probes/probe_lift_plant_eval.py --checkpoint logs/rsl_rl/trossen_mug_lift/<run>/model_999.pt --solver icf-adaptive physics=newton
    ./isaaclab.sh -p scripts/probes/probe_lift_plant_eval.py --zero_policy --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-Lift-Mug-Trossen-Plant-Play-v0")
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--zero_policy", action="store_true", help="Zero actions instead of a checkpoint: must score 0.")
parser.add_argument("--solver", type=str, default="icf-adaptive", help="Match the training run.")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--episodes", type=int, default=1, help="Synchronized full episodes to roll.")
parser.add_argument("--pos_tol", type=float, default=0.05, help="Distance to the commanded goal, all three axes [m].")
parser.add_argument("--hold_steps", type=int, default=30)
parser.add_argument("--slow", type=float, default=1.0, help="Joint speed counted as fast [rad/s].")
parser.add_argument("--out", type=str, default="")
parser.add_argument(
    "--alpha",
    type=float,
    default=None,
    help="Start every world on the approach path: 0 = home, 1 = the banked pre-grasp (gripper open).",
)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args
if not args_cli.zero_policy and not args_cli.checkpoint:
    parser.error("give --checkpoint or --zero_policy")


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab.utils.math import combine_frame_transforms

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs, load_rsl_rl_checkpoint

    from isaaclab_tasks.contrib.trossen_mug_lift import rig_pick
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")

    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        if args_cli.alpha is not None:
            # every world from one point of the reverse-curriculum path, the clamp bank off
            env_cfg.curriculum = None
            bank = env_cfg.events.reset_arm_grasp_bank
            bank.params["bank_fraction"] = 1.0
            bank.params["alpha_min"] = args_cli.alpha
            bank.params["alpha_max"] = args_cli.alpha
            if getattr(env_cfg.events, "reset_arm_clamp_bank", None) is not None:
                env_cfg.events.reset_arm_clamp_bank.params["bank_fraction"] = 0.0
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        pickup = "pickup" in u.reward_manager.active_terms
        dev = u.device
        env_w = RslRlVecEnvWrapper(env)
        if args_cli.zero_policy:

            def policy(_obs):
                return torch.zeros(n, u.action_manager.total_action_dim, device=dev)

        else:
            from rsl_rl.runners import OnPolicyRunner

            runner = OnPolicyRunner(
                env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=dev
            )
            load_rsl_rl_checkpoint(runner, args_cli.checkpoint)
            policy = runner.get_inference_policy(device=dev)

        robot = u.scene["robot"]
        obj = u.scene["object"]
        arm_ids, arm_names = robot.find_joints("follower_left_joint_[0-5]", preserve_order=True)
        horizon = int(u.max_episode_length)

        def goal_error() -> torch.Tensor:
            command = u.command_manager.get_command("object_pose")
            goal_w, _ = combine_frame_transforms(
                robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3]
            )
            return torch.norm(goal_w - obj.data.root_pos_w.torch, dim=1)

        def pad_forces() -> torch.Tensor:
            f = u.scene.sensors["pad_object_contact"].data.force_matrix_w
            if f is None:
                return torch.zeros(n, 2, device=dev)
            return torch.linalg.vector_norm(f.torch.sum(dim=2), dim=-1).nan_to_num(0.0)

        episodes = []
        obs, _ = env_w.reset()
        with torch.inference_mode():
            for _ in range(args_cli.episodes):
                z0 = obj.data.root_pos_w.torch[:, 2].clone()
                held = torch.ones(n, dtype=torch.bool, device=dev)
                at_goal_free = torch.ones(n, dtype=torch.bool, device=dev)
                peak = torch.zeros(n, len(arm_ids), device=dev)
                fast_steps = torch.zeros(n, device=dev)
                liftoff = torch.full((n,), -1, dtype=torch.long, device=dev)
                arrive = torch.full((n,), -1, dtype=torch.long, device=dev)
                weak_hold = torch.full((n,), float("inf"), device=dev)
                weak_peak = torch.zeros(n, device=dev)
                rise = torch.zeros(n, device=dev)
                diverged = torch.zeros(n, dtype=torch.bool, device=dev)
                for k in range(horizon - 1):
                    obs, _, done, _ = env_w.step(policy(obs))
                    held &= ~done.bool()
                    speed = robot.data.joint_vel.torch[:, arm_ids].abs()
                    peak = torch.maximum(peak, speed)
                    fast_steps += (speed.max(dim=1).values > args_cli.slow).float()
                    err = goal_error()
                    dz = obj.data.root_pos_w.torch[:, 2] - z0
                    rise = torch.maximum(rise, dz)
                    weak = pad_forces().min(dim=1).values
                    weak_peak = torch.maximum(weak_peak, weak)
                    liftoff = torch.where((liftoff < 0) & (dz > 0.04), torch.full_like(liftoff, k), liftoff)
                    arrive = torch.where((arrive < 0) & (err < args_cli.pos_tol), torch.full_like(arrive, k), arrive)
                    if k >= horizon - 1 - args_cli.hold_steps:
                        at_goal_free &= err < args_cli.pos_tol
                        held &= (err < args_cli.pos_tol) & (weak > 0.01)
                        if pickup:
                            held &= rig_pick.grip_state(u).lifted
                        weak_hold = torch.minimum(weak_hold, weak)
                    for name in ("physics_diverged", "robot_abnormal"):
                        diverged |= u.termination_manager.get_term(name).bool()
                quat = obj.data.root_quat_w.torch
                up = 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
                episodes.append(
                    {
                        "success": held.clone(),
                        "at_goal_any_grip": at_goal_free.clone(),
                        "peak": peak.clone(),
                        "fast_share": fast_steps / (horizon - 1),
                        "liftoff": liftoff.clone(),
                        "arrive": arrive.clone(),
                        "weak_hold": weak_hold.clone(),
                        "weak_peak": weak_peak.clone(),
                        "rise": rise.clone(),
                        "up": up.clone(),
                        "final_err": goal_error().clone(),
                        "diverged": diverged.clone(),
                    }
                )
                obs, _, _, _ = env_w.step(policy(obs))  # the reset step of the synchronized batch

        def cat(key):
            return torch.cat([e[key] for e in episodes], dim=0)

        def med(x):
            return float(x.float().median()) if x.numel() else float("nan")

        success = cat("success")
        peak = cat("peak")
        liftoff, arrive = cat("liftoff"), cat("arrive")
        step_s = float(u.step_dt)
        res = {
            "task": args_cli.task,
            "checkpoint": args_cli.checkpoint if not args_cli.zero_policy else "ZERO POLICY",
            "start_alpha": args_cli.alpha,
            "solver": args_cli.solver,
            "episodes": int(success.numel()),
            "success": int(success.sum()),
            "success_rate": float(success.float().mean()),
            "at_goal_last_window_any_grip": int(cat("at_goal_any_grip").sum()),
            "lifted_off_table": int((liftoff >= 0).sum()),
            "liftoff_s_median": med(liftoff[liftoff >= 0]) * step_s,
            "arrival_s_median": med(arrive[arrive >= 0]) * step_s,
            "mug_rise_m_median": med(cat("rise")),
            "final_goal_error_m_median": med(cat("final_err")),
            "final_up_cos_median": med(cat("up")),
            "weakest_pad_N_during_hold_median": med(cat("weak_hold")[success]) if success.any() else float("nan"),
            "weakest_pad_N_peak_median": med(cat("weak_peak")),
            "peak_joint_speed_rad_s_median_per_joint": {
                nm.replace("follower_left_", ""): round(med(peak[:, i]), 3) for i, nm in enumerate(arm_names)
            },
            "peak_joint_speed_rad_s_max_per_joint": {
                nm.replace("follower_left_", ""): round(float(peak[:, i].max()), 3) for i, nm in enumerate(arm_names)
            },
            "peak_any_joint_rad_s_median": med(peak.max(dim=1).values),
            "share_of_steps_above_slow_median": med(cat("fast_share")),
            "slow_rad_s": args_cli.slow,
            "diverged_or_abnormal_episodes": int(cat("diverged").sum()),
        }
        for key, val in res.items():
            print(f"[lift-eval] {key}: {val}")
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(res, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
