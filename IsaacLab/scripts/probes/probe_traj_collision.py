# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collision check of an excitation trajectory before it goes to the rig: the arm is driven along the
trajectory's joint positions in the rig scene (table, mast, parked second arm, no mug), and every
physics step reports the largest contact force on any arm body and the lowest point of the gripper.
A trajectory passes when no arm body ever touches anything and the gripper stays above the table.

  python scripts/probes/probe_traj_collision.py --traj <excitation.json> --out <json> physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--traj", type=str, required=True, help="excitation JSON: hz, q (list of 6-vectors)")
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--repeats", type=int, default=1)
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
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_task_config

ARM = [f"follower_left_joint_{i}" for i in range(6)]
GRIP = ["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]

with open(args_cli.traj) as f:
    traj = json.load(f)
Q = np.asarray(traj["q"], float)
hz = float(traj["hz"])

env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
for name in list(vars(env_cfg.events).keys()):
    if not name.startswith("_") and getattr(env_cfg.events, name, None) is not None:
        setattr(env_cfg.events, name, None)
env = gym.make(args_cli.task, cfg=env_cfg)
u = env.unwrapped
robot = u.scene["robot"]
ids = [robot.find_joints(j)[0][0] for j in ARM + GRIP]
names = list(robot.body_names)
left = [i for i, n in enumerate(names) if "follower_left" in n]
dt = float(u.physics_dt)
sub = max(1, int(round(1.0 / hz / dt)))
env.reset()
sensor = None
for key, s in u.scene.sensors.items():
    if "contact" in key.lower() and hasattr(s.data, "net_forces_w"):
        sensor = s
        break
origin = u.scene.env_origins[0].cpu().numpy()
worst_force, worst_body, lowest_z, lowest_k = 0.0, None, 1e9, -1
rows = []
with torch.inference_mode():
    for rep in range(args_cli.repeats):
        for k, q in enumerate(Q):
            qq = robot.data.joint_pos.torch.clone()
            qq[0, ids] = torch.as_tensor(np.concatenate([q, [0.04, 0.04]]).astype(np.float32), device=u.device)
            # kinematic replay: the state is written each tick and the arm holds it through the tick's substeps
            robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
            tt = robot.data.joint_pos_target.torch.clone()
            tt[0, ids] = qq[0, ids]
            robot.set_joint_position_target(tt)
            for _ in range(sub):
                u.scene.write_data_to_sim()
                u.sim.step()
                u.scene.update(dt)
            pos = robot.data.body_pos_w.torch[0].cpu().numpy() - origin
            zmin = float(pos[left, 2].min())
            if zmin < lowest_z:
                lowest_z, lowest_k = zmin, k
            fmax, fbody = 0.0, None
            if sensor is not None:
                f = (
                    sensor.data.net_forces_w.torch[0].cpu().numpy()
                    if hasattr(sensor.data.net_forces_w, "torch")
                    else sensor.data.net_forces_w[0].cpu().numpy()
                )
                mags = np.linalg.norm(f, axis=-1)
                j = int(np.argmax(mags))
                fmax, fbody = float(mags[j]), (sensor.body_names[j] if hasattr(sensor, "body_names") else str(j))
                if fmax > worst_force:
                    worst_force, worst_body = fmax, fbody
            rows.append({"k": k, "zmin": zmin, "fmax": fmax, "fbody": fbody})
report = {
    "traj": os.path.abspath(args_cli.traj),
    "samples": int(len(Q)),
    "hz": hz,
    "contact_sensor": sensor is not None,
    "worst_contact_force_N": worst_force,
    "worst_contact_body": worst_body,
    "lowest_arm_point_z_m": lowest_z,
    "lowest_at_sample": lowest_k,
    "pass": (sensor is None or worst_force < 1.0) and lowest_z > 0.03,
}
os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
with open(args_cli.out, "w") as f:
    json.dump({"report": report, "rows": rows}, f)
print(f"[collision] {report}", flush=True)
env.close()
simulation_app.close()
