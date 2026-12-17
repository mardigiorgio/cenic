# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The speed the arm reaches under the command limiter, and how far it runs past a target.

Run --moves step targets from home, alternating between the requested displacement and the initial pose.
Each move lasts --seconds or a full point-to-point profile plus a settling window by default.

Measure the commanded position change, acceleration and lead for every arm joint in every world, including
the start from rest and the transition between moves. Report measured joint motion and post-firmware drive
targets separately. The command bounds alone cannot establish how a physical arm will move.

Use --check with the braking profile to enforce command limits, timing, overshoot and settling in simulation.
Replay the commands in the first world against the NumPy implementation used for deployment.
For example, set S2R_CMD_VEL_CAP=0.5 S2R_CMD_ACC_CAP=1.0 S2R_CMD_BRAKE=1 in the training environment and run

    ./isaaclab.sh -p scripts/probes/probe_limiter_speed.py --moves 2 --check --solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import closing
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--joint", type=int, default=5)
parser.add_argument("--delta", type=float, default=2.6)
parser.add_argument("--seconds", type=float, default=None, help="Seconds per move, auto by default.")
parser.add_argument("--moves", type=int, default=1, help="Alternate between the target and the initial pose.")
parser.add_argument("--window", type=float, nargs=2, default=[1.5, 2.5], help="[s] window of the steady-speed mean")
parser.add_argument("--settle_band", type=float, default=0.01, help="[rad] band around the target that counts as there")
parser.add_argument("--check", action="store_true", help="fail unless the command is a point-to-point profile")
parser.add_argument("--joint_overrun", type=float, default=0.02, help="[rad] with --check: the joint's largest overrun")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import gymnasium as gym

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.episode_length_s = 600.0
        for name in ("reset_arm_grasp_bank", "reset_arm_clamp_bank", "reset_held_start"):
            event = getattr(env_cfg.events, name, None)
            if event is not None:
                event.params["fraction" if name == "reset_held_start" else "bank_fraction"] = 0.0
                if "anchor_pose" in event.params:
                    event.params["anchor_pose"] = None
        cfg = env_cfg.actions.arm_action
        if getattr(cfg, "cmd_vel_cap", 0.0) <= 0 or getattr(cfg, "relative_step", 0):
            raise SystemExit("Use the firmware action with a positive command speed cap and absolute targets.")
        if args_cli.moves < 1 or args_cli.delta == 0 or not math.isfinite(args_cli.delta):
            raise SystemExit("Specify at least one move and a finite, nonzero displacement.")
        with closing(gym.make(args_cli.task, cfg=env_cfg)) as env:
            return _probe(env)


def _probe(env) -> int:
    import torch

    n = args_cli.num_envs
    u = env.unwrapped
    dev = u.device
    robot = u.scene["robot"]
    am = u.action_manager
    term = am.get_term("arm_action")
    cfg = term.cfg
    if not all(math.isfinite(v) for v in (cfg.cmd_vel_cap, cfg.cmd_acc_cap, cfg.cmd_lead)):
        raise SystemExit("Command limits must be finite.")
    arm_ids = robot.find_joints(list(term._joint_names), preserve_order=True)[0]
    names = list(am.active_terms)
    dims = am.action_term_dim
    arm_cols = slice(sum(dims[: names.index("arm_action")]), sum(dims[: names.index("arm_action") + 1]))
    grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
    dt = float(u.step_dt)
    env.reset()
    j = args_cli.joint
    if not 0 <= j < len(arm_ids):
        raise SystemExit(f"--joint must be in [0, {len(arm_ids) - 1}]")
    q0 = robot.data.joint_pos.torch[:, arm_ids].clone()
    q_des = q0.clone()
    q_des[:, j] += args_cli.delta
    v_cap, a_cap, dist = float(term.cfg.cmd_vel_cap), float(term.cfg.cmd_acc_cap), abs(args_cli.delta)
    ideal = None
    if v_cap > 0.0 and a_cap > 0.0:
        ideal = dist / v_cap + v_cap / a_cap if dist >= v_cap * v_cap / a_cap else 2.0 * (dist / a_cap) ** 0.5
    seconds = args_cli.seconds if args_cli.seconds is not None else max(4.0, (ideal or dist / v_cap) + 1.0)
    steps = round(seconds / dt)
    if steps < 2 or steps * dt * args_cli.moves >= u.max_episode_length_s:
        raise SystemExit("Use at least two steps per move and less than 600 seconds in total.")
    if term._clip is not None and bool(((q_des < term._clip[..., 0]) | (q_des > term._clip[..., 1])).any()):
        raise SystemExit("The requested target would be clipped. Choose a smaller --delta.")
    profile = None
    if args_cli.check and cfg.cmd_brake and a_cap > 0:
        import numpy as np

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))
        from rig_command_profile import RigCommandProfile  # noqa: PLC0415

        if cfg.cmd_zone_body is not None:
            raise SystemExit("The deployment command profile cannot reproduce a simulation-only slow zone.")
        limits = term._cmd_hard[0].cpu().numpy()
        profile = RigCommandProfile(dt, v_cap, a_cap, cfg.cmd_lead, limits[:, 0], limits[:, 1])
        profile.reset(q0[0].cpu().numpy())

    prev = last_cmd = q0
    last_step = torch.zeros_like(q0)
    failures = []
    three = torch.tensor([0.0, 0.5, 1.0], device=dev)

    def times(values):
        return [round(v, 2) if math.isfinite(v) else None for v in torch.nanquantile(values, three).tolist()]

    for move in range(args_cli.moves):
        start, goal = (q_des, q0) if move % 2 else (q0, q_des)
        delta = -args_cli.delta if move % 2 else args_cli.delta
        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, arm_cols] = (goal - term._offset) / term._scale
        act[:, grip_cols] = 1.0
        speeds, pos, cmd, lead = [], [], [], []
        replay = []
        peak = torch.zeros(4, device=dev)
        fault = torch.zeros((), dtype=torch.bool, device=dev)
        for _ in range(steps):
            _, _, terminated, truncated, _ = env.step(act)
            fault |= (terminated | truncated).any()
            fault |= term._cmd_fault.any()
            q = robot.data.joint_pos.torch[:, arm_ids].clone()
            current = term._cmd.clone()
            if profile is not None:
                replay.append(torch.stack((prev[0], current[0])))
            # Preserve the command history across moves. The first step starts at rest.
            step = current - last_cmd
            peak = torch.maximum(
                peak,
                torch.stack(
                    (
                        step.abs().amax(),
                        (step - last_step).abs().amax(),
                        (current - prev).abs().amax(),
                        (q - prev).abs().amax(),
                    )
                ),
            )
            fault |= ~torch.isfinite(term._target).all()
            lead.append((term._target[:, j] - prev[:, j]).abs())
            speeds.append((q[:, j] - prev[:, j]) / dt)
            pos.append(q[:, j] - start[:, j])
            cmd.append(current[:, j] - start[:, j])
            prev, last_cmd, last_step = q, current, step
        if bool(fault) or not bool(torch.isfinite(peak).all() & torch.isfinite(prev).all()):
            raise RuntimeError("Reset, limiter fault or invalid motion during the probe")
        parity_error = None
        if profile is not None:
            # Replay world zero with the same readings and reconstructed target, including action scaling roundoff.
            target = (act[:, arm_cols] * term._scale + term._offset)[0].cpu().numpy()
            trace = torch.stack(replay).cpu().numpy()
            predicted = np.stack([profile.step(target, q).copy() for q in trace[:, 0]])
            parity_error = float(np.max(np.abs(predicted - trace[:, 1])))
            if not math.isfinite(parity_error) or parity_error > 2e-5:
                failures.append(f"move {move + 1}: deployment command differed by {parity_error:g} rad")
        dq, ddq, gap, measured_dq = peak.tolist()
        S, P, C = torch.stack(speeds), torch.stack(pos), torch.stack(cmd)
        lead_max = torch.stack(lead).max(dim=0).values
        step_acc = ((S[1:] - S[:-1]) / dt).abs().max(dim=0).values
        # along the direction of the move: how far past the target, when first there, from when it stays there
        sign = 1.0 if delta >= 0.0 else -1.0
        past = sign * (P - delta)
        past_cmd = sign * (C - delta)
        reached = past.max(dim=0).values > -args_cli.settle_band
        first_at = torch.full((n,), float("nan"), device=dev)
        settled_at = torch.full((n,), float("nan"), device=dev)
        for i in range(n):
            hit = torch.nonzero(past[:, i] >= -args_cli.settle_band)
            if hit.numel():
                first_at[i] = (int(hit[0]) + 1) * dt
            out_of_band = torch.nonzero(past[:, i].abs() > args_cli.settle_band)
            if not out_of_band.numel():
                settled_at[i] = dt
            elif int(out_of_band[-1]) + 1 < past.shape[0]:
                settled_at[i] = (int(out_of_band[-1]) + 2) * dt
        cmd_at = torch.full((n,), float("nan"), device=dev)
        for i in range(n):
            hit = torch.nonzero(past_cmd[:, i] >= -1e-4)
            if hit.numel():
                cmd_at[i] = (int(hit[0]) + 1) * dt
        a, b = (int(round(t / dt)) for t in args_cli.window)
        steady = S[a:b].mean(dim=0) if S[a:b].numel() else None
        first_rad = torch.full((n,), float("nan"), device=dev)
        for i in range(n):
            hit = torch.nonzero(sign * P[:, i] >= 1.0)
            if hit.numel():
                first_rad[i] = (int(hit[0]) + 1) * dt
        qs = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=dev)
        out = {
            "vel_cap": float(term.cfg.cmd_vel_cap),
            "brake": bool(term.cfg.cmd_brake),
            "acc_cap": float(term.cfg.cmd_acc_cap),
            "joint": args_cli.joint,
            "move": move + 1,
            "deployment_command_max_abs_error_rad_world_0": parity_error,
            "command_peak_speed_rad_s": dq / dt,
            "command_peak_acceleration_rad_s2": ddq / dt**2,
            "command_peak_lead_rad": gap,
            "measured_peak_step_speed_rad_s": measured_dq / dt,
            "steady_speed_rad_s_min_p10_median_p90_max": [round(float(v), 3) for v in torch.quantile(steady, qs)]
            if steady is not None
            else [],
            "peak_step_speed_rad_s_median": round(float(S.abs().max(dim=0).values.median()), 3),
            "peak_speed_change_per_step_rad_s2_median_max": [
                round(float(step_acc.median()), 2),
                round(float(step_acc.max()), 2),
            ],
            "drive_target_lead_over_the_joint_rad_median_max": [
                round(float(lead_max.median()), 4),
                round(float(lead_max.max()), 4),
            ],
            "seconds_to_first_radian_min_median_max": times(first_rad),
            "worlds_not_reaching_1_rad": int(torch.isnan(first_rad).sum()),
            "target_rad": delta,
            "worlds_reaching_the_target": int(reached.sum()),
            "joint_past_the_target_rad_min_median_max": [
                round(float(v), 4) for v in torch.quantile(past.max(dim=0).values[reached], three)
            ]
            if bool(reached.any())
            else [],
            "command_past_the_target_rad_min_median_max": [
                round(float(v), 4) for v in torch.quantile(past_cmd.max(dim=0).values[reached], three)
            ]
            if bool(reached.any())
            else [],
            "speed_at_first_reach_rad_s_median": round(
                float(
                    torch.stack(
                        [
                            S[int(round(float(first_at[i]) / dt)) - 1, i]
                            for i in range(n)
                            if not torch.isnan(first_at[i])
                        ]
                    ).median()
                ),
                3,
            )
            if bool(reached.any())
            else None,
            "seconds_to_first_reach_min_median_max": times(first_at),
            "seconds_until_it_stays_min_median_max": times(settled_at),
            "worlds_not_settled": int(torch.isnan(settled_at).sum()),
            "command_seconds_to_the_target_min_median_max": times(cmd_at),
            "profile_seconds": round(ideal, 3) if ideal is not None else None,
        }
        print("[limiter-speed]", json.dumps(out, allow_nan=False), flush=True)
        if args_cli.check:
            if float(past_cmd[-1].abs().amax()) > 1e-4:
                failures.append("command did not finish on the target")
            if dq > v_cap * dt + 1e-6 or gap > cfg.cmd_lead + 1e-6:
                failures.append("command exceeded its velocity or lead bound")
            if not cfg.cmd_brake or a_cap <= 0:
                failures.append("a braking profile and positive acceleration cap are required for --check")
            elif ddq > a_cap * dt**2 + 1e-6:
                failures.append("command exceeded its acceleration bound")
            if int(reached.sum()) < n or bool(torch.isnan(cmd_at).any()):
                failures.append(f"the target was reached in {int(reached.sum())} of {n} worlds")
            else:
                # a move that is not a whole number of per-period speed changes ends up to an eighth of one past
                # the target: the stopping distance the profile plans with is exact only on that grid
                over_cmd = float(past_cmd.max())
                if over_cmd > 1.05 * a_cap * dt * dt / 8.0 + 1e-6:
                    failures.append(f"the command ran {over_cmd:.5f} rad past the target")
                # the profile's time on a grid of control steps, and the periods a command limited to the joint's
                # lead waits for the joint
                if ideal is None or float((cmd_at - ideal).abs().max()) > 0.1 + 2.0 * dt:
                    failures.append(
                        f"the command reached the target after {out['command_seconds_to_the_target_min_median_max']} s,"
                        f" the profile takes {out['profile_seconds']} s"
                    )
                over_q = float(past.max())
                if over_q > args_cli.joint_overrun:
                    failures.append(f"the joint ran {over_q:.4f} rad past the target")
                if bool(torch.isnan(settled_at).any()):
                    failures.append(f"{int(torch.isnan(settled_at).sum())} worlds did not stay at the target")
    if args_cli.check:
        for failure in failures:
            print(f"[limiter-speed] FAIL: {failure}", flush=True)
        print(f"[limiter-speed] {'ALL PASS' if not failures else str(len(failures)) + ' FAILED'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
