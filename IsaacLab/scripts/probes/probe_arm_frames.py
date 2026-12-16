# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint frames of the simulated WidowX AI against the vendor's kinematic chain.

For a set of joint configurations the probe writes the arm's joint state into the sim, reads every
arm body's world position, and compares each joint frame's position with the same frame computed
from the chain the Arm Controller uses (joint origins and axes of StandardJoints::wxai_v0_20250509,
rotation about each axis by the joint angle), placed at the sim base link. Agreement to a millimetre
at every pose means the joint zeros, axes and link offsets agree; a per-joint deviation names the
joint whose convention differs.

  python scripts/probes/probe_arm_frames.py --out <json> physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--out", type=str, required=True)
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
# StandardJoints::wxai_v0_20250509: (axis xyz, origin xyz in the parent joint frame)
CHAIN = [
    ((0, 0, 1), (0.0, 0.0, 0.05725)),
    ((0, 1, 0), (0.02, 0.0, 0.04625)),
    ((0, -1, 0), (-0.264, 0.0, 0.0)),
    ((0, -1, 0), (0.245, 0.0, 0.06)),
    ((0, 0, -1), (0.06775, 0.0, 0.0455)),
    ((1, 0, 0), (0.02895, 0.0, -0.0455)),
]
FLANGE_TOOL = (0.156062, 0.0, 0.0)  # t_flange_tool of the follower end effector
POSES = {
    "zero": [0, 0, 0, 0, 0, 0],
    "home": [0, 1.5708, 1.5708, 0, 0, 0],
    "replay": [0, 1.621, 1.52, 0.10, 0, 0],
    "far": [0, 2.021, 1.521, 0.10, 0, 0],
    "mixed": [0.5, 1.2, 0.8, -0.4, 0.6, 1.0],
    "mixed2": [-0.8, 2.0, 1.9, 0.7, -0.9, -2.0],
}


def rot(axis, a):
    axis = np.asarray(axis, float)
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def chain_frames(q, base_p, base_R):
    """World position of each joint frame origin and of the tool point, from the vendor chain."""
    p, R = np.asarray(base_p, float), np.asarray(base_R, float)
    out = []
    for (axis, origin), a in zip(CHAIN, q):
        p = p + R @ np.asarray(origin, float)
        R = R @ rot(axis, a)
        out.append(p.copy())
    tool = p + R @ np.asarray(FLANGE_TOOL, float)
    return out, tool


def quat_to_R(w, x, y, z):
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
env_cfg.seed = 3
for name in list(vars(env_cfg.events).keys()):
    if not name.startswith("_") and getattr(env_cfg.events, name, None) is not None:
        setattr(env_cfg.events, name, None)
env = gym.make(args_cli.task, cfg=env_cfg)
u = env.unwrapped
robot = u.scene["robot"]
ids = [robot.find_joints(j)[0][0] for j in ARM]
names = list(robot.body_names)
left = [n for n in names if "follower_left" in n]
print("[frames] left-arm bodies:", left, flush=True)
env.reset()
origin = u.scene.env_origins[0].cpu().numpy()
report = {"bodies": left, "poses": {}}
with torch.inference_mode():
    for label, q in POSES.items():
        qq = robot.data.joint_pos.torch.clone()
        qq[0, ids] = torch.as_tensor(q, dtype=torch.float32, device=u.device)
        robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
        u.scene.write_data_to_sim()
        u.sim.step()
        u.scene.update(float(u.physics_dt))
        pos = robot.data.body_pos_w.torch[0].cpu().numpy() - origin
        quat = robot.data.body_quat_w.torch[0].cpu().numpy()
        base_i = names.index("follower_left_base_link")
        # everything in the base link's frame: the vendor chain starts there, and the sim's base
        # sits on the table with a yaw the chain knows nothing about
        # the USD's base body frame is rotated against the vendor base frame: its x is the vendor -y,
        # its y the vendor -z, its z the vendor x
        R_usd = quat_to_R(*quat[base_i]) @ np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        to_base = lambda p: R_usd.T @ (p - pos[base_i])  # noqa: E731
        chain, tool = chain_frames(q, np.zeros(3), np.eye(3))
        sim_links = [to_base(pos[names.index(f"follower_left_link_{i}")]) for i in range(1, 7)]
        dev = [float(np.linalg.norm(a - b)) for a, b in zip(sim_links, chain)]
        entry = {
            "q": q,
            "sim_link_origins_base": [v.round(5).tolist() for v in sim_links],
            "chain_joint_frames_base": [c.round(5).tolist() for c in chain],
            "deviation_m": dev,
            "chain_tool_base": tool.round(5).tolist(),
        }
        report["poses"][label] = entry
        print(f"[frames] {label}: q={q}  max joint-frame deviation {1e3 * max(dev):.2f} mm", flush=True)
        for j, (a, b, e) in enumerate(zip(sim_links, chain, dev)):
            print(
                f"    joint{j}: sim {a.round(4).tolist()}  chain {b.round(4).tolist()}  dev {1e3 * e:.2f} mm",
                flush=True,
            )
with open(args_cli.out, "w") as f:
    json.dump(report, f, indent=1)
env.close()
simulation_app.close()
