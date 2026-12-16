# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The open-loop trajectory test: the same q_desired(t) on the rig and on the training model.

``make`` writes a scripted 8 s trajectory at 30 Hz (hold, three small steps, a ramp under
the velocity cap, two sinusoids) as a CSV the deploy loop plays with --trajectory.
``sim`` plays that CSV through the sim's actuator with no policy, at the physics rate,
two ways: ``step`` (each setpoint lands whole at the start of its control period, the
rig with goal_time 0) and ``interp`` (the setpoint ramps linearly over the period's
physics ticks, the rig with goal_time = period), and writes the response in the rig
log's own CSV format. ``compare`` overlays a rig log against a sim response: per-joint
rms error, the ring numbers, and a figure. If the two disagree, the gains need tuning;
if they agree, the actuator model is right and the policy's action sequence is next.

  P=scripts/probes/probe_openloop_trajectory.py
  python $P make --out to_rig/openloop_test/traj.csv
  python $P sim --traj to_rig/openloop_test/traj.csv --mode step --out to_rig/openloop_test/sim_step.csv physics=newton
  python $P compare --rig trial_...io.csv --sim to_rig/openloop_test/sim_step.csv --fig compare.png
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
sub = parser.add_subparsers(dest="cmd", required=True)
p_make = sub.add_parser("make")
p_make.add_argument("--out", type=str, required=True)
p_sim = sub.add_parser("sim")
p_sim.add_argument("--traj", type=str, required=True)
p_sim.add_argument("--mode", type=str, choices=("step", "interp"), default="step")
p_sim.add_argument("--out", type=str, required=True)
p_sim.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
p_cmp = sub.add_parser("compare")
p_cmp.add_argument("--rig", type=str, required=True)
p_cmp.add_argument("--sim", type=str, required=True)
p_cmp.add_argument("--fig", type=str, default="")
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

ARM = [f"follower_left_joint_{i}" for i in range(6)]
GRIP = ["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]
HOME = np.array([0.0, np.pi / 2, np.pi / 2, 0.0, 0.0, 0.0, 0.044], dtype=np.float64)
HZ = 30


def make(out: str) -> None:
    """Hold 1 s; steps of 0.05 rad on joints 1 and 2 and 0.10 on joint 3 (one per second);
    a 0.4 rad ramp on joint 1 at 0.4 rad/s; then 2 s of sinusoids, 0.08 rad at 0.5 Hz on
    joint 2 and at 1 Hz on joint 3. Everything moves the arm the way the reach did, forward
    and down over the table, and stays within a few degrees of poses the rig has run."""
    t = np.arange(0, 8.0, 1.0 / HZ)
    q = np.tile(HOME, (len(t), 1))
    q[t >= 1.0, 1] += 0.05
    q[t >= 2.0, 2] -= 0.05
    q[t >= 3.0, 3] += 0.10
    ramp = np.clip((t - 4.0) * 0.4, 0.0, 0.4)
    q[:, 1] += ramp
    sine = t >= 6.0
    q[sine, 2] += 0.08 * np.sin(2 * np.pi * 0.5 * (t[sine] - 6.0))
    q[sine, 3] += 0.08 * np.sin(2 * np.pi * 1.0 * (t[sine] - 6.0))
    df = pd.DataFrame({"t_s": t, **{f"q_des_j{i}": q[:, i] for i in range(7)}})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[traj] {len(t)} setpoints at {HZ} Hz -> {out}")


def sim(traj: str, mode: str, out: str, task: str) -> None:
    os.environ.setdefault("TROSSEN_RAILS", "1")
    import gymnasium as gym
    import torch

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    d = pd.read_csv(traj)
    # A rig log carries the setpoints its loop actually sent (already rate-limited): play
    # those as they are. A raw trajectory goes through the same rate limiter the deploy
    # loop applies, so the sim receives what the rig would.
    from_rig = "SENT_setpoint_j0" in d.columns
    cols = [f"SENT_setpoint_j{i}" if from_rig else f"q_des_j{i}" for i in range(7)]
    q_des = d[cols].values.astype(np.float32)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy"))
    from vision_student_runtime import RateLimit

    limiter = None if from_rig else RateLimit([0.5, 0.5, 0.5, 0.75, 0.75, 0.75, 10.0, 10.0], 1.0 / HZ)
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 3
    apply_solver_choice(env_cfg, "icf")
    env_cfg.events.arm_gains = None
    env_cfg.events.gripper_gains = None
    env_cfg.events.randomize_arm_start = None
    for g in ("left_shoulder", "left_wrist_pitch", "left_wrist_distal", "left_gripper"):
        env_cfg.scene.robot.actuators[g].velocity_limit_sim = 50.0  # the loop shapes the setpoint, not the physics
    env = gym.make(task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    ids = [robot.find_joints(j)[0][0] for j in ARM + GRIP]
    dec = int(u.cfg.decimation)
    dt = float(u.physics_dt)
    env.reset()
    qq = robot.data.joint_pos.torch.clone()
    home = torch.as_tensor(np.concatenate([q_des[0][:6], [q_des[0][6], q_des[0][6]]]), device=u.device)
    qq[0, ids] = home
    robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
    rows = []
    prev = home.clone()
    with torch.inference_mode():
        for k in range(len(d)):
            want = np.concatenate([q_des[k][:6], [q_des[k][6], q_des[k][6]]]).astype(np.float32)
            if limiter is not None:
                want = limiter(want, robot.data.joint_pos.torch[0, ids].cpu().numpy())
            target = torch.as_tensor(want, device=u.device)
            for s in range(dec):
                sub_t = target if mode == "step" else prev + (target - prev) * (s + 1) / dec
                tt = robot.data.joint_pos_target.torch.clone()
                tt[0, ids] = sub_t
                robot.set_joint_position_target(tt)
                u.scene.write_data_to_sim()
                u.sim.step()
                u.scene.update(dt)
            prev = target
            q = robot.data.joint_pos.torch[0, ids].cpu().numpy()
            qd = robot.data.joint_vel.torch[0, ids].cpu().numpy()
            row = {"step": k, "t_s": float(d["t_s"].iloc[k])}
            sent = want[:6].tolist() + [float(np.mean(want[6:8]))]
            row.update({f"SENT_setpoint_j{i}": float(sent[i]) for i in range(7)})
            row.update({f"MEAS_next_q_{j}": float(q[i]) for i, j in enumerate(ARM + GRIP)})
            row.update({f"MEAS_next_qd_{j}": float(qd[i]) for i, j in enumerate(ARM + GRIP)})
            rows.append(row)
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[traj] sim {mode}: {len(rows)} steps -> {out}")


def compare(rig: str, sim_csv: str, fig: str) -> None:
    r, s = pd.read_csv(rig), pd.read_csv(sim_csv)
    n = min(len(r), len(s))
    print(f"[traj] rig {len(r)} steps, sim {len(s)} steps, comparing {n}")
    print(
        f"[traj] {'joint':6s} {'rms(q rig - q sim) rad':>24s} {'peak |qd| rig / sim':>22s} {'qd flips rig / sim':>20s} {'|q-set| rig / sim':>18s}"
    )
    for i, j in enumerate(ARM):
        qr, qs = r[f"MEAS_next_q_{j}"].values[:n], s[f"MEAS_next_q_{j}"].values[:n]
        sp = r[f"SENT_setpoint_j{i}"].values[:n]
        vr, vs = np.diff(qr) * HZ, np.diff(qs) * HZ
        fr = (np.sign(vr[1:]) * np.sign(vr[:-1]) < 0).mean()
        fs = (np.sign(vs[1:]) * np.sign(vs[:-1]) < 0).mean()
        print(
            f"[traj] j{i:<5d} {np.sqrt(((qr - qs) ** 2).mean()):24.4f} {np.abs(vr).max():10.2f} / {np.abs(vs).max():<9.2f}"
            f" {fr:8.2f} / {fs:<9.2f} {np.abs(qr - sp).mean():7.3f} / {np.abs(qs - sp).mean():<7.3f}"
        )
    if fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        f, ax = plt.subplots(6, 1, figsize=(12, 14), sharex=True)
        t = r["t_s"].values[:n]
        for i, j in enumerate(ARM):
            ax[i].plot(t, r[f"SENT_setpoint_j{i}"].values[:n], "k--", lw=0.8, label="setpoint")
            ax[i].plot(t, r[f"MEAS_next_q_{j}"].values[:n], lw=1, label="rig")
            ax[i].plot(t, s[f"MEAS_next_q_{j}"].values[:n], lw=1, label="sim")
            ax[i].set_ylabel(f"j{i} rad")
            ax[i].grid(alpha=0.3)
        ax[0].legend(fontsize=8)
        ax[-1].set_xlabel("s")
        f.suptitle("open-loop trajectory: rig vs sim, same setpoints", fontsize=11)
        f.tight_layout()
        f.savefig(fig, dpi=110)
        print(f"[traj] figure -> {fig}")


if __name__ == "__main__":
    if args_cli.cmd == "make":
        make(args_cli.out)
    elif args_cli.cmd == "sim":
        sim(args_cli.traj, args_cli.mode, args_cli.out, args_cli.task)
    else:
        compare(args_cli.rig, args_cli.sim, args_cli.fig)
