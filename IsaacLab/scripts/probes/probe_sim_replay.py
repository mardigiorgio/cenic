# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drive the simulated WidowX AI arm with a recorded setpoint stream and log its response in the
system-identification block schema, so the sim plant and the rig plant are fitted by one toolkit.

Input: a rig block CSV (`sent_j0..6` with `send_t`, one row per sample) or a legacy deploy log
(`SENT_setpoint_j0..6` at 30 Hz). The unique setpoints are replayed at the control rate into the
sim's joint-position targets, no policy, no randomization. Output: one CSV with the block columns
`t, hdr_id, hdr_ts_us, sent_j*, send_t, q_j*, qd_j*, eff_j*, ext_j*, comp_j*, rotor_temp_j*` at the
physics rate (ext, comp and temperatures are NaN in sim) and a JSON sidecar.

`--mode step` lands each setpoint whole at its control tick (the rig with goal_time 0);
`--mode interp` ramps it linearly over the period (a linear-branch goal_time of one period).
`--gravcomp` sets disable_gravity on the arm, the ICF gravity compensation.

  python scripts/probes/probe_sim_replay.py --stream <block.csv> --out <dir> --solver icf --mode step physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stream", type=str, required=True, help="rig block CSV or legacy *_io.csv")
parser.add_argument("--out", type=str, required=True, help="output directory")
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--solver", type=str, default="icf", choices=["icf", "icf-adaptive", "mujoco"])
parser.add_argument(
    "--mode", type=str, default="step", choices=["step", "interp", "planner", "linear_move", "endpoint"]
)
parser.add_argument("--gain_scale", type=float, default=1.0, help="multiply every arm actuator's stiffness and damping")
parser.add_argument("--delay_s", type=float, default=0.0, help="transport delay applied to the setpoint stream (s)")
parser.add_argument(
    "--goal_time_periods",
    type=float,
    default=10.0,
    help="planner mode: the firmware's goal_time in control periods; > 0.2 s plans a quintic from the "
    "measured state with zero terminal velocity, otherwise a linear move, replanned every tick",
)
parser.add_argument("--gravcomp", action="store_true", help="disable_gravity on the arm (ICF gravity compensation)")
parser.add_argument("--control_hz", type=float, default=30.0)
parser.add_argument("--label", type=str, default="", help="free text stored in the sidecar")
args_cli, extra = parser.parse_known_args()
if "physics=newton" not in extra:
    extra.append("physics=newton")
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_task_config
from isaaclab_tasks.utils.physics_presets import apply_solver_choice

ARM = [f"follower_left_joint_{i}" for i in range(6)]
GRIP = ["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]
NJ = 7


def load_stream(path: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (send_t, setpoints[n, 7]) with one row per distinct setpoint, plus source metadata."""
    d = pd.read_csv(path)
    if "sent_j0" in d.columns and "send_t" in d.columns:
        first = d.groupby("send_t", sort=True).first().reset_index()
        t = first["send_t"].to_numpy(dtype=np.float64)
        s = first[[f"sent_j{i}" for i in range(NJ)]].to_numpy(dtype=np.float64)
        meta = {"source": "block", "rows": int(len(d))}
    elif "SENT_setpoint_j0" in d.columns:
        s = d[[f"SENT_setpoint_j{i}" for i in range(NJ)]].to_numpy(dtype=np.float64)
        t = d["t_s"].to_numpy(dtype=np.float64) if "t_s" in d.columns else np.arange(len(d)) / args_cli.control_hz
        meta = {"source": "legacy_io", "rows": int(len(d))}
    else:
        raise ValueError(f"{path}: no sent_j*/send_t or SENT_setpoint_j* columns")
    t = t - t[0]
    return t, s, meta


send_t, setpoints, meta = load_stream(args_cli.stream)
env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
env_cfg.seed = 3
apply_solver_choice(env_cfg, args_cli.solver)
for name in ("arm_gains", "gripper_gains", "randomize_arm_start"):
    if getattr(env_cfg.events, name, None) is not None:
        setattr(env_cfg.events, name, None)
for g in ("left_shoulder", "left_wrist_pitch", "left_wrist_distal", "left_gripper"):
    if g in env_cfg.scene.robot.actuators:
        env_cfg.scene.robot.actuators[g].velocity_limit_sim = 50.0  # the stream is already rate-limited
        if g != "left_gripper" and args_cli.gain_scale != 1.0:
            env_cfg.scene.robot.actuators[g].stiffness = (
                float(env_cfg.scene.robot.actuators[g].stiffness) * args_cli.gain_scale
            )
            env_cfg.scene.robot.actuators[g].damping = (
                float(env_cfg.scene.robot.actuators[g].damping) * args_cli.gain_scale
            )
if args_cli.delay_s > 0:
    # shift the whole stream later by the transport delay; the arm holds the first setpoint meanwhile
    send_t = np.concatenate([[0.0], send_t + args_cli.delay_s])
    setpoints = np.vstack([setpoints[:1], setpoints])
if args_cli.gravcomp:
    env_cfg.scene.robot.spawn.rigid_props.disable_gravity = True
env = gym.make(args_cli.task, cfg=env_cfg)
u = env.unwrapped
robot = u.scene["robot"]
ids = [robot.find_joints(j)[0][0] for j in ARM + GRIP]
dt = float(u.physics_dt)
period = 1.0 / args_cli.control_hz
sub = max(1, int(round(period / dt)))
env.reset()


def full8(s7: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.concatenate([s7[:6], [s7[6], s7[6]]]).astype(np.float32), device=u.device)


def read7() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = robot.data.joint_pos.torch[0, ids].cpu().numpy()
    qd = robot.data.joint_vel.torch[0, ids].cpu().numpy()
    tau = robot.data.applied_torque.torch[0, ids].cpu().numpy()
    to7 = lambda a: np.concatenate([a[:6], [float(np.mean(a[6:8]))]])  # noqa: E731
    return to7(q), to7(qd), to7(tau)


def plan(
    q0: torch.Tensor, v0: torch.Tensor, goal: torch.Tensor, goal_time: float, tau: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The firmware's move law, replanned from the measured state: position and velocity `tau`
    seconds into a move that reaches `goal` at rest after `goal_time`. Quintic above 0.2 s,
    linear between 0.001 and 0.2 s, immediate at or below 0.001 s."""
    if goal_time <= 1.0e-3:
        return goal, torch.zeros_like(goal)
    if tau >= goal_time:
        return goal, torch.zeros_like(goal)
    h = goal - q0
    if goal_time <= 0.2:
        return q0 + h * (tau / goal_time), h / goal_time
    T = goal_time
    a3 = (10.0 * h - 6.0 * v0 * T) / T**3
    a4 = (-15.0 * h + 8.0 * v0 * T) / T**4
    a5 = (6.0 * h - 3.0 * v0 * T) / T**5
    p = q0 + v0 * tau + a3 * tau**3 + a4 * tau**4 + a5 * tau**5
    v = v0 + 3.0 * a3 * tau**2 + 4.0 * a4 * tau**3 + 5.0 * a5 * tau**4
    return p, v


# start from the first setpoint, at rest
qq = robot.data.joint_pos.torch.clone()
qq[0, ids] = full8(setpoints[0])
robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
rows = []
step_idx = 0
prev = full8(setpoints[0])
planned = full8(setpoints[0])
goal_time = args_cli.goal_time_periods * period
t_start = time.time()
with torch.inference_mode():
    for k in range(len(setpoints)):
        target = full8(setpoints[k])
        q_tick = robot.data.joint_pos.torch[0, ids].clone()
        v_tick = robot.data.joint_vel.torch[0, ids].clone()
        for s in range(sub):
            if args_cli.mode == "step":
                sub_t, sub_v = target, None
            elif args_cli.mode == "interp":
                sub_t, sub_v = prev + (target - prev) * (s + 1) / sub, None
            elif args_cli.mode == "endpoint":
                # the 1/N law with the period's end point held as the PD target for the whole period,
                # the form an adaptive solver that steps the control interval at once can express
                frac = min(1.0, 1.0 / max(args_cli.goal_time_periods, 1.0))
                sub_t = planned + (target - planned) * frac
                sub_v = (target - planned) * frac / period
            elif args_cli.mode == "linear_move":
                # the measured firmware law in its linear branch: each period the planned position moves
                # a fraction 1/N of the remaining distance to the goal, uniformly across the period
                frac = min(1.0, 1.0 / max(args_cli.goal_time_periods, 1.0))
                sub_t = planned + (target - planned) * frac * (s + 1) / sub
                sub_v = (target - planned) * frac / period
            else:
                sub_t, sub_v = plan(q_tick, v_tick, target, goal_time, (s + 1) * dt)
            tt = robot.data.joint_pos_target.torch.clone()
            tt[0, ids] = sub_t
            robot.set_joint_position_target(tt)
            if sub_v is not None:
                vv = robot.data.joint_vel_target.torch.clone()
                vv[0, ids] = sub_v
                robot.set_joint_velocity_target(vv)
            u.scene.write_data_to_sim()
            u.sim.step()
            u.scene.update(dt)
            step_idx += 1
            q, qd, tau = read7()
            row = {"t": send_t[k] + (s + 1) * dt, "hdr_id": step_idx, "hdr_ts_us": int(round(1e6 * step_idx * dt))}
            row.update({f"sent_j{i}": float(setpoints[k][i]) for i in range(NJ)})
            row["send_t"] = float(send_t[k])
            row.update({f"q_j{i}": float(q[i]) for i in range(NJ)})
            row.update({f"qd_j{i}": float(qd[i]) for i in range(NJ)})
            row.update({f"eff_j{i}": float(tau[i]) for i in range(NJ)})
            row.update({f"ext_j{i}": float("nan") for i in range(NJ)})
            row.update({f"comp_j{i}": float("nan") for i in range(NJ)})
            row.update({f"rotor_temp_j{i}": float("nan") for i in range(NJ)})
            rows.append(row)
        prev = target
        if args_cli.mode in ("linear_move", "endpoint"):
            planned = planned + (target - planned) * min(1.0, 1.0 / max(args_cli.goal_time_periods, 1.0))

os.makedirs(args_cli.out, exist_ok=True)
stem = os.path.splitext(os.path.basename(args_cli.stream))[0]
mode_tag = args_cli.mode + (
    f"_gt{args_cli.goal_time_periods:g}" if args_cli.mode in ("planner", "linear_move", "endpoint") else ""
)
mode_tag += f"_k{args_cli.gain_scale:g}" if args_cli.gain_scale != 1.0 else ""
mode_tag += f"_d{1e3 * args_cli.delay_s:g}ms" if args_cli.delay_s > 0 else ""
name = f"sim_{args_cli.solver}_{mode_tag}{'_gravcomp' if args_cli.gravcomp else ''}_{stem}"
pd.DataFrame(rows).to_csv(os.path.join(args_cli.out, name + ".csv"), index=False)
stream_side = {}
stream_json = os.path.splitext(args_cli.stream)[0] + ".json"
if os.path.exists(stream_json):
    with open(stream_json) as f:
        stream_side = json.load(f)
side = {
    "block": stream_side.get("block", "replay"),
    "joint": stream_side.get("joint"),
    "pose": stream_side.get("pose"),
    "plant": "sim",
    "stream": os.path.abspath(args_cli.stream),
    "stream_meta": meta,
    "stream_sidecar": stream_side,
    "task": args_cli.task,
    "solver": args_cli.solver,
    "mode": args_cli.mode,
    "goal_time_periods": args_cli.goal_time_periods if args_cli.mode == "planner" else None,
    "gravcomp": args_cli.gravcomp,
    "gain_scale": args_cli.gain_scale,
    "delay_s": args_cli.delay_s,
    "control_hz": args_cli.control_hz,
    "physics_dt": dt,
    "substeps_per_control": sub,
    "setpoints": int(len(setpoints)),
    "label": args_cli.label,
    "wall_s": time.time() - t_start,
    "actuators": {
        g: {
            k: getattr(env_cfg.scene.robot.actuators[g], k, None)
            for k in ("stiffness", "damping", "armature", "effort_limit_sim")
        }
        for g in env_cfg.scene.robot.actuators
    },
}
with open(os.path.join(args_cli.out, name + ".json"), "w") as f:
    json.dump(side, f, indent=1, default=str)
print(f"[replay] {len(rows)} samples at {1.0 / dt:.0f} Hz -> {os.path.join(args_cli.out, name)}.csv", flush=True)
env.close()
simulation_app.close()
