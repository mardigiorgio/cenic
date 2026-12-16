# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E501

"""One-command report on a rig trial CSV written by the deploy loop.

Loop timing, the policy's dither (direction flips of the raw action), the joints' ring
(velocity from the encoder positions: peaks and sign flips), tracking lag behind the
setpoint, the setpoint rate against the spec's caps, and, for a policy trial, an offline
replay of the exported policy on the logged observations with the velocity input zeroed,
which says whether any dither is a feedback loop through the velocity reading. Writes a
figure of every joint. No sim needed.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_rig_trial_report.py \\
      --csv trial_..._io.csv --export to_rig/reach_test --fig report.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--csv", type=str, required=True)
parser.add_argument("--export", type=str, default="", help="export dir of the policy that ran (for the replay)")
parser.add_argument("--fig", type=str, default="")
args = parser.parse_args()

ARM = [f"follower_left_joint_{i}" for i in range(6)]
d = pd.read_csv(args.csv)
t = d["t_s"].values
dt = np.diff(t)
hz = 1.0 / np.median(dt)
print(
    f"[trial] {os.path.basename(args.csv)}: {len(d)} steps, {t[-1]:.2f} s, period median {np.median(dt) * 1e3:.1f} ms, max {dt.max() * 1e3:.1f} ms, late (>40 ms) {(dt > 0.04).sum()}"
)
q = d[[f"MEAS_next_q_{j}" for j in ARM]].values
sent = d[[f"SENT_setpoint_j{i}" for i in range(6)]].values
v_fd = np.diff(q, axis=0) * hz
flips = (np.sign(v_fd[1:]) * np.sign(v_fd[:-1]) < 0).mean(0)
rate = np.abs(np.diff(sent, axis=0)) * hz
caps = None
if args.export and os.path.exists(os.path.join(args.export, "spec.json")):
    with open(os.path.join(args.export, "spec.json")) as f:
        caps = json.load(f).get("velocity_cap_per_joint_rad_s")
print("[trial] joint | peak |qd| from positions | qd sign flips | |q - setpoint| mean | max setpoint rate | cap")
for i in range(6):
    cap = f"{caps[i]:.2f}" if caps else "-"
    print(
        f"[trial]  j{i}   {np.abs(v_fd[:, i]).max():8.2f} rad/s          {flips[i]:5.2f}          {np.abs(q[:, i] - sent[:, i]).mean():7.4f} rad     {rate[:, i].max():6.2f} rad/s   {cap}"
    )
ring = [f"j{i}" for i in range(6) if flips[i] > 0.4 and np.abs(v_fd[:, i]).max() > 1.0]
print(f"[trial] ringing joints (flips > 0.4 and peak > 1 rad/s): {ring if ring else 'none'}")
is_policy = "OUT_raw_0" in d.columns and (d[[f"OUT_raw_{i}" for i in range(6)]].abs().values.sum() > 0)
if is_policy:
    raw = d[[f"OUT_raw_{i}" for i in range(6)]].values
    dr = np.diff(raw, axis=0)
    rf = (np.sign(dr[1:]) * np.sign(dr[:-1]) < 0).mean(0)
    print(
        f"[trial] policy raw action: mean |delta| per step {np.round(np.abs(dr).mean(0), 3).tolist()}, direction flips {np.round(rf, 2).tolist()} (sim: 0.06-0.20)"
    )
    if args.export and os.path.exists(os.path.join(args.export, "policy.pt")):
        sys.path.insert(0, args.export)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy"))
        from vision_student_runtime import VisionStudentRuntime

        with open(os.path.join(args.export, "spec.json")) as f:
            spec = json.load(f)
        names = spec["joints"]["names"]
        jp = d[[f"obs_jpos_{n}" for n in names]].values + np.array(spec["joints"]["default_pos"])
        jv = d[[f"obs_jvel_{n}" for n in names]].values

        def replay(zero_vel: bool):
            rt = VisionStudentRuntime(args.export)
            rt.reset()
            out = []
            for k in range(len(d)):
                v = np.zeros_like(jv[k]) if zero_vel else jv[k]
                out.append(rt.step({}, jp[k], v)["raw_action"][:6])
            return np.array(out)

        base, novel = replay(False), replay(True)
        print(
            f"[trial] replay of {os.path.basename(args.export)} on the logged obs: max |replay - logged| {np.abs(base - raw).max():.1e} (5e-6 = same policy)"
        )
        quiet = [round(float(x), 3) for x in np.abs(np.diff(novel, axis=0)).mean(0)]
        print(
            f"[trial] with the velocity input zeroed: mean |delta raw| {quiet}; a drop to ~0 means the dither is a loop through the velocity reading"
        )
else:
    print(
        "[trial] open-loop trajectory trial (no policy): compare with the sim via probe_openloop_trajectory.py sim/compare"
    )
if args.fig:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f, ax = plt.subplots(6, 2, figsize=(13, 13), sharex=True)
    for i in range(6):
        ax[i, 0].plot(t, sent[:, i], "k--", lw=0.8, label="setpoint")
        ax[i, 0].plot(t, q[:, i], lw=1, label="measured q")
        ax[i, 0].set_ylabel(f"j{i} rad")
        ax[i, 1].plot(t[1:], v_fd[:, i], lw=0.8, color="C3", label="qd from positions")
        if caps:
            ax[i, 1].axhline(caps[i], color="k", ls="--", lw=0.6)
            ax[i, 1].axhline(-caps[i], color="k", ls="--", lw=0.6)
        for a in ax[i]:
            a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].legend(fontsize=8)
    ax[-1, 0].set_xlabel("s")
    ax[-1, 1].set_xlabel("s")
    f.suptitle(os.path.basename(args.csv), fontsize=10)
    f.tight_layout()
    f.savefig(args.fig, dpi=110)
    print(f"[trial] figure -> {args.fig}")
