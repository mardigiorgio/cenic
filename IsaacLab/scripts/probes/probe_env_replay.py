# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay a recorded rig setpoint stream through a TRAINING environment, action terms and actuators as
configured, and log the arm's response in the system-identification block schema. Unlike the sim replay
probe this exercises the exact code path a policy trains against, so a match here means the training
world behaves like the arm on that stream.

The raw action for each control step is the one whose processed target equals the recorded setpoint
(the inverse of the action term's scale and offset). Randomization events are disabled and the DR
brackets should be collapsed with the S2R_* variables for an exact plant, e.g.
S2R_GOAL_TIME_PERIODS=3,3 S2R_ARM_KP=1,1 S2R_ARM_KD=1,1.

  python scripts/probes/probe_env_replay.py --stream <block.csv> --out <dir> [--task IsaacContrib-Reach-Trossen-Teacher-v0] physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stream", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive", choices=["icf", "icf-adaptive", "mujoco"])
parser.add_argument("--label", type=str, default="")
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

d = pd.read_csv(args_cli.stream)
if "sent_j0" in d.columns and "send_t" in d.columns:
    first = d.groupby("send_t", sort=True).first().reset_index()
    send_t = first["send_t"].to_numpy(dtype=np.float64)
    setpoints = first[[f"sent_j{i}" for i in range(NJ)]].to_numpy(dtype=np.float64)
else:
    setpoints = d[[f"SENT_setpoint_j{i}" for i in range(NJ)]].to_numpy(dtype=np.float64)
    send_t = d["t_s"].to_numpy(dtype=np.float64)
send_t = send_t - send_t[0]

env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
env_cfg.seed = 3
apply_solver_choice(env_cfg, args_cli.solver)
for name in list(vars(env_cfg.events).keys()):
    if not name.startswith("_") and getattr(env_cfg.events, name, None) is not None:
        setattr(env_cfg.events, name, None)
env_cfg.terminations = type(env_cfg.terminations)()  # the replay never ends early
for name in list(vars(env_cfg.terminations).keys()):
    if not name.startswith("_"):
        setattr(env_cfg.terminations, name, None)
env = gym.make(args_cli.task, cfg=env_cfg)
u = env.unwrapped
robot = u.scene["robot"]
ids = [robot.find_joints(j)[0][0] for j in ARM + GRIP]
dt = float(u.physics_dt)
period = float(u.step_dt)
arm_term = u.action_manager.get_term("arm_action")
grip_term = u.action_manager.get_term("gripper_action")


def invert(term, target: np.ndarray) -> np.ndarray:
    scale = (
        term._scale.cpu().numpy().reshape(-1)
        if isinstance(term._scale, torch.Tensor)
        else np.full(len(target), float(term._scale))
    )
    offset = (
        term._offset.cpu().numpy().reshape(-1)
        if isinstance(term._offset, torch.Tensor)
        else np.full(len(target), float(term._offset))
    )
    return (target - offset) / scale


rows = []
state = {"k": 0, "sub": 0}
orig_update = u.scene.update


def logged_update(dt=None, **kw):
    orig_update(dt)
    state["sub"] += 1
    q = robot.data.joint_pos.torch[0, ids].cpu().numpy()
    qd = robot.data.joint_vel.torch[0, ids].cpu().numpy()
    tau = robot.data.applied_torque.torch[0, ids].cpu().numpy()
    to7 = lambda a: np.concatenate([a[:6], [float(np.mean(a[6:8]))]])  # noqa: E731
    q, qd, tau = to7(q), to7(qd), to7(tau)
    k = state["k"]
    row = {
        "t": send_t[k] + state["sub"] * dt,
        "hdr_id": len(rows) + 1,
        "hdr_ts_us": int(round(1e6 * (send_t[k] + state["sub"] * dt))),
    }
    row.update({f"sent_j{i}": float(setpoints[k][i]) for i in range(NJ)})
    row["send_t"] = float(send_t[k])
    row.update({f"q_j{i}": float(q[i]) for i in range(NJ)})
    row.update({f"qd_j{i}": float(qd[i]) for i in range(NJ)})
    row.update({f"eff_j{i}": float(tau[i]) for i in range(NJ)})
    for pre in ("ext", "comp", "rotor_temp"):
        row.update({f"{pre}_j{i}": float("nan") for i in range(NJ)})
    rows.append(row)


u.scene.update = logged_update
env.reset()
# start at rest on the first setpoint, with the action terms' plans there too
qq = robot.data.joint_pos.torch.clone()
qq[0, ids] = torch.as_tensor(
    np.concatenate([setpoints[0][:6], [setpoints[0][6]] * 2]).astype(np.float32), device=u.device
)
robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
for term, sl in ((arm_term, slice(0, 6)), (grip_term, slice(6, 8))):
    for attr in ("_planned", "_target", "_target_prev", "_applied"):
        buf = getattr(term, attr, None)
        if buf is not None:
            buf[0] = qq[0, ids][sl]
rows.clear()
with torch.inference_mode():
    for k in range(len(setpoints)):
        state["k"], state["sub"] = k, 0
        raw_arm = invert(arm_term, setpoints[k][:6])
        raw_grip = invert(grip_term, np.array([setpoints[k][6], setpoints[k][6]]))
        act = torch.as_tensor(np.concatenate([raw_arm, raw_grip]).astype(np.float32), device=u.device).unsqueeze(0)
        env.step(act)

os.makedirs(args_cli.out, exist_ok=True)
stem = os.path.splitext(os.path.basename(args_cli.stream))[0]
name = f"env_{args_cli.task.split('-')[1].lower()}_{args_cli.solver}_{stem}"
pd.DataFrame(rows).to_csv(os.path.join(args_cli.out, name + ".csv"), index=False)
side = {
    "block": "replay",
    "plant": "env",
    "task": args_cli.task,
    "solver": args_cli.solver,
    "stream": os.path.abspath(args_cli.stream),
    "physics_dt": dt,
    "control_period": period,
    "arm_action": type(arm_term).__name__,
    "label": args_cli.label,
    "env": {k: v for k, v in os.environ.items() if k.startswith("S2R_")},
    "actuators": {
        g: {k: getattr(env_cfg.scene.robot.actuators[g], k, None) for k in ("stiffness", "damping", "effort_limit_sim")}
        for g in env_cfg.scene.robot.actuators
    },
    "disable_gravity": env_cfg.scene.robot.spawn.rigid_props.disable_gravity,
}
with open(os.path.join(args_cli.out, name + ".json"), "w") as f:
    json.dump(side, f, indent=1, default=str)
print(
    f"[env-replay] {len(rows)} samples -> {os.path.join(args_cli.out, name)}.csv  arm_action={type(arm_term).__name__} gravcomp={side['disable_gravity']}",
    flush=True,
)
env.close()
simulation_app.close()
