# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Dump the simulated WidowX AI's inertial and joint parameters as the physics model holds them:
per body mass, centre of mass in the body frame and inertia tensor about the COM, per joint
armature, friction, stiffness, damping and limits. Compared against the vendor's link table
(StandardLinks::wxai_v0_20250509) so a conversion that dropped or rotated anything shows up.

  python scripts/probes/probe_arm_inertials.py --out <json> physics=newton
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

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_task_config

VENDOR = {  # StandardLinks::wxai_v0_20250509: mass, inertia (9), com xyz, in the vendor link frame
    "follower_left_base_link": (
        0.45,
        [0.00040781, 1.1e-07, -4.44e-06, 1.1e-07, 0.00043949, -7.6e-07, -4.44e-06, -7.6e-07, 0.00020951],
        [-0.00014175, -5.228e-05, 0.03175177],
    ),
    "follower_left_link_1": (
        0.1493,
        [0.00018096, -1.87e-06, -1.404e-05, -1.87e-06, 8.172e-05, -1.27e-06, -1.404e-05, -1.27e-06, 0.00018791],
        [-0.00011075, 0.00171176, 0.02044592],
    ),
    "follower_left_link_2": (
        1.1856,
        [0.00105519, -3.28e-06, -2.754e-05, -3.28e-06, 0.01784952, -1.98e-06, -2.754e-05, -1.98e-06, 0.01844965],
        [-0.13121451, -0.00292583, 0.00021345],
    ),
    "follower_left_link_3": (
        0.6928,
        [0.00065456, 9.21e-05, -0.00052467, 9.21e-05, 0.00552297, 1.169e-05, -0.00052467, 1.169e-05, 0.00566525],
        [0.18083602, -0.0009409, 0.05554937],
    ),
    "follower_left_link_4": (
        0.477,
        [0.00056085, 7.19e-06, -0.00018922, 7.19e-06, 0.00068897, 7.54e-06, -0.00018922, 7.54e-06, 0.00043873],
        [0.05797842, 0.00027145, 0.05884447],
    ),
    "follower_left_link_5": (
        0.364,
        [0.00018761, -4.5e-07, 8.9e-07, -4.5e-07, 0.00031805, 3e-08, 8.9e-07, 3e-08, 0.00026536],
        [0.00412447, -1.138e-05, -0.04283184],
    ),
    "follower_left_link_6": (
        0.5839,
        [0.00086769, -5.4e-07, 1.1e-07, -5.4e-07, 0.00051326, 4e-08, 1.1e-07, 4e-08, 0.00114318],
        [0.04572768, -7.26e-06, 1.402e-05],
    ),
}

env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
for name in list(vars(env_cfg.events).keys()):
    if not name.startswith("_") and getattr(env_cfg.events, name, None) is not None:
        setattr(env_cfg.events, name, None)
env = gym.make(args_cli.task, cfg=env_cfg)
u = env.unwrapped
robot = u.scene["robot"]
env.reset()
names = list(robot.body_names)
d = robot.data


def grab(attr):
    v = getattr(d, attr, None)
    if v is None:
        return None
    try:
        return v.torch[0].cpu().numpy() if hasattr(v, "torch") else v[0].cpu().numpy()
    except Exception:  # noqa: BLE001
        return None


mass = grab("default_mass")
inertia = grab("default_inertia")
com = grab("body_com_pos_b") if grab("body_com_pos_b") is not None else grab("com_pos_b")
report = {
    "bodies": {},
    "joints": {},
    "attrs_seen": [
        a
        for a in (
            "default_mass",
            "default_inertia",
            "body_com_pos_b",
            "com_pos_b",
            "joint_armature",
            "joint_friction_coeff",
            "joint_friction",
            "joint_stiffness",
            "joint_damping",
            "joint_pos_limits",
            "joint_effort_limits",
            "joint_velocity_limits",
        )
        if getattr(d, a, None) is not None
    ],
}
print("[inertials] data attributes present:", report["attrs_seen"], flush=True)
for i, n in enumerate(names):
    if "follower_left" not in n:
        continue
    entry = {"mass": float(mass[i]) if mass is not None else None}
    if inertia is not None:
        entry["inertia"] = [float(x) for x in np.asarray(inertia[i]).reshape(-1)]
    if com is not None:
        entry["com_b"] = [float(x) for x in np.asarray(com[i]).reshape(-1)[:3]]
    if n in VENDOR:
        vm, vi, vc = VENDOR[n]
        entry["vendor"] = {"mass": vm, "inertia": vi, "com": vc}
        entry["mass_ratio"] = entry["mass"] / vm if entry["mass"] else None
        if inertia is not None:
            si = np.array(entry["inertia"]).reshape(3, 3)
            entry["inertia_eig_sim"] = sorted(float(x) for x in np.linalg.eigvalsh(si))
            entry["inertia_eig_vendor"] = sorted(float(x) for x in np.linalg.eigvalsh(np.array(vi).reshape(3, 3)))
        if com is not None:
            entry["com_norm_sim"] = float(np.linalg.norm(entry["com_b"]))
            entry["com_norm_vendor"] = float(np.linalg.norm(vc))
    report["bodies"][n] = entry
    print(
        f"[inertials] {n:28s} mass {entry['mass']:.4f}"
        + (f" (vendor {VENDOR[n][0]:.4f}, x{entry['mass_ratio']:.3f})" if n in VENDOR else "")
        + (
            f"  |com| {entry.get('com_norm_sim', 0):.4f} vs {entry.get('com_norm_vendor', 0):.4f}"
            if "com_norm_sim" in entry
            else ""
        )
        + (
            f"  eig {np.round(entry['inertia_eig_sim'], 6).tolist()} vs {np.round(entry['inertia_eig_vendor'], 6).tolist()}"
            if "inertia_eig_sim" in entry
            else ""
        ),
        flush=True,
    )
jn = list(robot.joint_names)
for attr in (
    "joint_armature",
    "joint_friction_coeff",
    "joint_friction",
    "joint_stiffness",
    "joint_damping",
    "joint_effort_limits",
    "joint_velocity_limits",
):
    v = grab(attr)
    if v is None:
        continue
    for j, n in enumerate(jn):
        if "follower_left" in n:
            report["joints"].setdefault(n, {})[attr] = [float(x) for x in np.asarray(v[j]).reshape(-1)]
for n, e in report["joints"].items():
    print(
        f"[inertials] joint {n:36s} "
        + "  ".join(f"{k.replace('joint_', '')}={np.round(v, 5).tolist()}" for k, v in e.items()),
        flush=True,
    )
os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
with open(args_cli.out, "w") as f:
    json.dump(report, f, indent=1)
env.close()
simulation_app.close()
