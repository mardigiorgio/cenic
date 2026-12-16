# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The speed the arm reaches under the command limiter, and how far it runs past a target.

The rig-standard hang from home starts (no start banks). One arm joint (``--joint``) is commanded ``--delta`` rad away
through the action manager, the others held, for ``--seconds``; the limiter caps come from S2R_CMD_VEL_CAP and
S2R_CMD_ACC_CAP as in training. Per world: the joint's speed over each control step (position difference over the
step), its mean over the window where the commanded target is still ahead (``--window``), the time to cover the
first radian, and, for a target the joint reaches inside the run, how far past it the joint and the limiter's own
command go (a command that only slows by its acceleration cap once the target is inside one step's reach runs on
by about speed^2 / (2 x acceleration cap)), when the joint first reaches it and from when it stays within
``--settle_band`` of it. Printed as quantiles over worlds, with the limiter's caps, beside the time a
point-to-point profile under the two caps takes for the move (``D / v + v / a``, or ``2 sqrt(D / a)`` for a move too
short to reach the speed cap).

``--check`` (for the braking profile, S2R_CMD_BRAKE=1): the command must end on the target without running past it,
in the profile's time, and the joint must stay within ``--joint_overrun`` of the target once it is there.

    ./isaaclab.sh -p scripts/probes/probe_limiter_speed.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--joint", type=int, default=5)
parser.add_argument("--delta", type=float, default=2.6)
parser.add_argument("--seconds", type=float, default=4.0)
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
    import torch

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.episode_length_s = 600.0
        env_cfg.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        if getattr(env_cfg.events, "reset_held_start", None) is not None:
            env_cfg.events.reset_held_start.params["fraction"] = 0.0
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        robot = u.scene["robot"]
        am = u.action_manager
        term = am.get_term("arm_action")
        arm_ids = robot.find_joints(list(term._joint_names), preserve_order=True)[0]
        names = list(am.active_terms)
        dims = am.action_term_dim
        arm_cols = slice(sum(dims[: names.index("arm_action")]), sum(dims[: names.index("arm_action") + 1]))
        grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
        dt = float(u.step_dt)
        env.reset()
        q0 = robot.data.joint_pos.torch[:, arm_ids].clone()
        q_des = q0.clone()
        q_des[:, args_cli.joint] += args_cli.delta
        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, arm_cols] = (q_des - term._offset) / term._scale
        act[:, grip_cols] = 1.0
        prev = q0[:, args_cli.joint].clone()
        speeds, pos, cmd, lead = [], [], [], []
        for _ in range(int(round(args_cli.seconds / dt))):
            env.step(act)
            q = robot.data.joint_pos.torch[:, arm_ids[args_cli.joint]].clone()
            # the drive target of this period against where the joint stood when the period began
            lead.append((term._target[:, args_cli.joint] - prev).abs())
            speeds.append((q - prev) / dt)
            pos.append(q - q0[:, args_cli.joint])
            cmd.append(term._cmd[:, args_cli.joint] - q0[:, args_cli.joint])
            prev = q
        S, P, C = torch.stack(speeds), torch.stack(pos), torch.stack(cmd)
        lead_max = torch.stack(lead).max(dim=0).values
        step_acc = ((S[1:] - S[:-1]) / dt).abs().max(dim=0).values
        # along the direction of the move: how far past the target, when first there, from when it stays there
        sign = 1.0 if args_cli.delta >= 0.0 else -1.0
        past = sign * (P - args_cli.delta)
        past_cmd = sign * (C - args_cli.delta)
        reached = past.max(dim=0).values > -args_cli.settle_band
        first_at = torch.full((n,), float("nan"), device=dev)
        settled_at = torch.full((n,), float("nan"), device=dev)
        for i in range(n):
            hit = torch.nonzero(past[:, i] >= -args_cli.settle_band)
            if hit.numel():
                first_at[i] = (int(hit[0]) + 1) * dt
            out_of_band = torch.nonzero(past[:, i].abs() > args_cli.settle_band)
            if out_of_band.numel() and int(out_of_band[-1]) + 1 < past.shape[0]:
                settled_at[i] = (int(out_of_band[-1]) + 2) * dt
        three = torch.tensor([0.0, 0.5, 1.0], device=dev)
        cmd_at = torch.full((n,), float("nan"), device=dev)
        for i in range(n):
            hit = torch.nonzero(past_cmd[:, i] >= -1e-4)
            if hit.numel():
                cmd_at[i] = (int(hit[0]) + 1) * dt
        v_cap, a_cap, dist = float(term.cfg.cmd_vel_cap), float(term.cfg.cmd_acc_cap), abs(args_cli.delta)
        ideal = None
        if v_cap > 0.0 and a_cap > 0.0:
            ideal = dist / v_cap + v_cap / a_cap if dist >= v_cap * v_cap / a_cap else 2.0 * (dist / a_cap) ** 0.5
        a, b = (int(round(t / dt)) for t in args_cli.window)
        steady = S[a:b].mean(dim=0)
        first_rad = torch.full((n,), float("nan"), device=dev)
        for i in range(n):
            hit = torch.nonzero(P[:, i] >= 1.0)
            if hit.numel():
                first_rad[i] = (int(hit[0]) + 1) * dt
        qs = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=dev)
        out = {
            "vel_cap": float(term.cfg.cmd_vel_cap),
            "brake": bool(term.cfg.cmd_brake),
            "acc_cap": float(term.cfg.cmd_acc_cap),
            "joint": args_cli.joint,
            "steady_speed_rad_s_min_p10_median_p90_max": [round(float(v), 3) for v in torch.quantile(steady, qs)],
            "peak_step_speed_rad_s_median": round(float(S.max(dim=0).values.median()), 3),
            "peak_speed_change_per_step_rad_s2_median_max": [
                round(float(step_acc.median()), 2),
                round(float(step_acc.max()), 2),
            ],
            "drive_target_lead_over_the_joint_rad_median_max": [
                round(float(lead_max.median()), 4),
                round(float(lead_max.max()), 4),
            ],
            "seconds_to_first_radian_min_median_max": [
                round(float(v), 2) for v in torch.nanquantile(first_rad, torch.tensor([0.0, 0.5, 1.0], device=dev))
            ],
            "worlds_not_reaching_1_rad": int(torch.isnan(first_rad).sum()),
            "target_rad": args_cli.delta,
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
            "seconds_to_first_reach_min_median_max": [round(float(v), 2) for v in torch.nanquantile(first_at, three)],
            "seconds_until_it_stays_min_median_max": [round(float(v), 2) for v in torch.nanquantile(settled_at, three)],
            "worlds_not_settled": int(torch.isnan(settled_at).sum()),
            "command_seconds_to_the_target_min_median_max": [
                round(float(v), 2) for v in torch.nanquantile(cmd_at, three)
            ],
            "profile_seconds": round(ideal, 3) if ideal is not None else None,
        }
        print("[limiter-speed]", json.dumps(out), flush=True)
        fails = []
        if args_cli.check:
            if int(reached.sum()) < n or bool(torch.isnan(cmd_at).any()):
                fails.append(f"the target was reached in {int(reached.sum())} of {n} worlds")
            else:
                # a move that is not a whole number of per-period speed changes ends up to an eighth of one past
                # the target: the stopping distance the profile plans with is exact only on that grid
                over_cmd = float(past_cmd.max())
                if over_cmd > 1.05 * a_cap * dt * dt / 8.0 + 1e-6:
                    fails.append(f"the command ran {over_cmd:.5f} rad past the target")
                # the profile's time on a grid of control steps, and the periods a command limited to the joint's
                # lead waits for the joint
                if ideal is None or float((cmd_at - ideal).abs().max()) > 0.1 + 2.0 * dt:
                    fails.append(
                        f"the command reached the target after {out['command_seconds_to_the_target_min_median_max']} s,"
                        f" the profile takes {out['profile_seconds']} s"
                    )
                over_q = float(past.max())
                if over_q > args_cli.joint_overrun:
                    fails.append(f"the joint ran {over_q:.4f} rad past the target")
                if bool(torch.isnan(settled_at).any()):
                    fails.append(f"{int(torch.isnan(settled_at).sum())} worlds did not stay at the target")
            for f in fails:
                print(f"[limiter-speed] FAIL: {f}", flush=True)
            print(f"[limiter-speed] {'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}", flush=True)
        env.close()
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
