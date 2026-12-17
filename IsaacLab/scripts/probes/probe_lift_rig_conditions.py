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

Rig conditions, each switch on its own:

* ``--rig_obs``: the policy sees only what the rig can give it. The pad contact forces read zero (no force
  sensor), the mug position and orientation stay at their values after reset (the mug's mark; no tracker),
  and joint velocity is the finite difference of joint position over one control period (the deploy loop's
  velocity). The score still uses the true mug and pad state.
* ``--cmd_vel_cap`` / ``--cmd_acc_cap``: the deploy loop's arm command shaping in front of the action term.
  The command moves toward the policy's target by at most cmd_vel_cap x period per step, that move differs
  from the joint's measured motion over the last period by at most cmd_acc_cap x period^2, and the command
  never leads the measured position by more than ``--cmd_lead``. The policy's last-action input stays its own
  unshaped output, as in the deploy runtime.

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
parser.add_argument(
    "--rig_obs",
    action="store_true",
    help="Zero pad contact, mug pose frozen after reset, finite-difference joint velocity.",
)
parser.add_argument("--cmd_vel_cap", type=float, default=0.0, help="Deploy arm command speed cap [rad/s]; 0 = off.")
parser.add_argument(
    "--cmd_acc_cap", type=float, default=0.0, help="Deploy arm command acceleration cap [rad/s^2]; 0 = off."
)
parser.add_argument(
    "--cmd_lead", type=float, default=0.3, help="Largest lead of the command over the measured position [rad]."
)
parser.add_argument(
    "--grip_obs_shift",
    type=float,
    default=0.0,
    help="Every observation group sees the carriages this much more closed [m] while they are closed on something (reading below --grip_closed_below), floored at the fully-closed reading: the rig's hold reading against the sim's.",
)
parser.add_argument(
    "--grip_closed_below",
    type=float,
    default=0.03,
    help="Carriage reading [m] below which the gripper counts as closed for --grip_obs_shift.",
)
parser.add_argument(
    "--dump_traj",
    type=str,
    default="",
    help="CSV of every arm joint and carriage of envs 0-3 per step, plus the per-joint median excursion from home.",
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
        frozen: dict = {}
        fd_state: dict = {}
        raw_state: dict = {}
        shaping = args_cli.cmd_vel_cap > 0.0
        if shaping and getattr(env_cfg.actions.arm_action, "cmd_vel_cap", 0.0) > 0.0:
            raise ValueError("This task already shapes commands. Remove the probe's --cmd_vel_cap.")
        from isaaclab_tasks.utils.rig_motion import check_training_motion

        if not args_cli.zero_policy:
            check_training_motion(env_cfg, args_cli.checkpoint)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        pickup = "pickup" in u.reward_manager.active_terms
        dev = u.device
        # Swap observation functions in the built manager: it resolved and checked the originals' signatures
        # at construction and calls term_cfg.func(env, **term_cfg.params) on every compute.
        om = u.observation_manager
        policy_terms = dict(zip(om._group_obs_term_names["policy"], om._group_obs_term_cfgs["policy"]))
        if args_cli.rig_obs:

            def zero_contact(env, **kwargs):
                return torch.zeros(env.num_envs, 6, device=env.device)

            def freeze(name, func):
                def frozen_term(env, **kwargs):
                    return frozen[name] if name in frozen else func(env, **kwargs)

                return frozen_term

            def fd_joint_vel(env, asset_cfg=None, **kwargs):
                # joint_vel_rel's default asset is the whole robot
                name, ids = (asset_cfg.name, asset_cfg.joint_ids) if asset_cfg is not None else ("robot", slice(None))
                q = env.scene[name].data.joint_pos.torch[:, ids].clone()
                prev = fd_state.get("q")
                fd_state["q"] = q
                if prev is None or prev.shape != q.shape:
                    return torch.zeros_like(q)
                return (q - prev) / env.step_dt

            policy_terms["contact"].func = zero_contact
            for name in ("object_position", "object_orientation"):
                policy_terms[name].func = freeze(name, policy_terms[name].func)
            policy_terms["joint_vel"].func = fd_joint_vel
        if args_cli.grip_obs_shift > 0.0:
            carriage_ids, _ = u.scene["robot"].find_joints(".*_carriage_joint")

            def shifted(func):
                def joint_pos_shifted(env, **kwargs):
                    out = func(env, **kwargs).clone()
                    q = env.scene["robot"].data.joint_pos.torch
                    for j in carriage_ids:
                        closed = q[:, j] < args_cli.grip_closed_below
                        moved = torch.clamp(q[:, j] - args_cli.grip_obs_shift, min=0.0005) - q[:, j]
                        out[:, j] = torch.where(closed, out[:, j] + moved, out[:, j])
                    return out

                return joint_pos_shifted

            for group, names in om._group_obs_term_names.items():
                for name, tc in zip(names, om._group_obs_term_cfgs[group]):
                    if name == "joint_pos":
                        tc.func = shifted(tc.func)
        if shaping:

            def own_last_action(env, **kwargs):
                return raw_state["raw"] if "raw" in raw_state else env.action_manager.action

            for group, names in om._group_obs_term_names.items():
                for name, tc in zip(names, om._group_obs_term_cfgs[group]):
                    if name == "actions":
                        tc.func = own_last_action
        env_w = RslRlVecEnvWrapper(env)
        if args_cli.zero_policy:

            def base_policy(_obs):
                return torch.zeros(n, u.action_manager.total_action_dim, device=dev)

        else:
            from rsl_rl.runners import DistillationRunner, OnPolicyRunner

            # a distilled student loads through its own runner; its inference policy reads the student group
            runner_cls = DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner
            runner = runner_cls(env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=dev)
            load_rsl_rl_checkpoint(runner, args_cli.checkpoint)
            base_policy = runner.get_inference_policy(device=dev)

        arm_term = u.action_manager.get_term("arm_action")
        arm_dim = arm_term.action_dim
        period = float(u.step_dt)
        cmd_state: dict = {}

        def policy(obs):
            raw = base_policy(obs)
            if not shaping:
                return raw
            raw_state["raw"] = raw.clone()
            goal = raw[:, :arm_dim] * arm_term._scale + arm_term._offset
            q = arm_term._asset.data.joint_pos.torch[:, arm_term._joint_ids]
            qd = arm_term._asset.data.joint_vel.torch[:, arm_term._joint_ids]
            if "cmd" not in cmd_state:
                cmd_state["cmd"] = q.clone()
            step = args_cli.cmd_vel_cap * period
            move = torch.clamp(goal - cmd_state["cmd"], -step, step)
            if args_cli.cmd_acc_cap > 0.0:
                prev = torch.clamp(qd * period, -step, step)
                dv = args_cli.cmd_acc_cap * period * period
                move = prev + torch.clamp(move - prev, -dv, dv)
            cmd = cmd_state["cmd"] + move
            cmd = torch.minimum(torch.maximum(cmd, q - args_cli.cmd_lead), q + args_cli.cmd_lead)
            cmd_state["cmd"] = cmd
            shaped = raw.clone()
            shaped[:, :arm_dim] = (cmd - arm_term._offset) / arm_term._scale
            return shaped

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
        if args_cli.rig_obs:
            # the mug on its mark, as the policy will keep seeing it
            om = u.observation_manager
            for name, tc in zip(om._group_obs_term_names["policy"], om._group_obs_term_cfgs["policy"]):
                if name in ("object_position", "object_orientation"):
                    frozen[name] = tc.func(u, **tc.params).clone()
            print(f"[lift-eval] frozen mug obs env0: {[frozen[k][0].tolist() for k in sorted(frozen)]}")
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
                traj = []
                q_home = robot.data.joint_pos.torch.clone()
                excursion = torch.zeros_like(q_home)
                for k in range(horizon - 1):
                    obs, _, done, _ = env_w.step(policy(obs))
                    held &= ~done.bool()
                    at_goal_free &= ~done.bool()
                    q_now = robot.data.joint_pos.torch
                    excursion = torch.maximum(excursion, (q_now - q_home).abs())
                    if args_cli.dump_traj:
                        traj.append([k * float(u.step_dt)] + q_now[:4].flatten().tolist())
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
            "rig_obs": args_cli.rig_obs,
            "cmd_vel_cap": args_cli.cmd_vel_cap if shaping else getattr(env_cfg.actions.arm_action, "cmd_vel_cap", 0.0),
            "cmd_acc_cap": args_cli.cmd_acc_cap if shaping else getattr(env_cfg.actions.arm_action, "cmd_acc_cap", 0.0),
            "episode_s": horizon * float(u.step_dt),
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
        if args_cli.dump_traj:
            import csv

            names = robot.joint_names
            with open(args_cli.dump_traj, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t"] + [f"env{e}_{nm}" for e in range(4) for nm in names])
                w.writerows(traj)
            med_exc = excursion.median(dim=0).values
            print(
                "[lift-eval] median max excursion from home per joint: "
                + ", ".join(f"{nm}={float(v):.3f}" for nm, v in zip(names, med_exc))
            )
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(res, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
