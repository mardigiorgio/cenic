# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Steady-state sag of the simulated WidowX AI arm under its own weight: hold a joint target at
several poses with no policy and no randomization, and report per joint the settled error
(measured minus target), the settled velocity and the applied joint effort. A gravity-compensated
plant reads zero error at every pose; a plain PD reads an error that grows with the gravity torque.
One cell per solver so the ICF and MuJoCo arms can be compared on the same poses.

  python scripts/probes/probe_sim_sag.py --solver icf --out to_rig/sysid/sim_sag_icf.json physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--solver", type=str, default="icf", choices=["icf", "icf-adaptive", "mujoco"])
parser.add_argument("--hold_s", type=float, default=3.0)
parser.add_argument("--disable_gravity", action="store_true", help="set disable_gravity on the arm's bodies")
parser.add_argument("--out", type=str, required=True)
parser.add_argument(
    "--poses_json", type=str, default="", help="JSON {name: {q: [6 arm angles], ...}} replacing the built-in poses"
)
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
from isaaclab_tasks.utils.physics_presets import apply_solver_choice

ARM = [f"follower_left_joint_{i}" for i in range(6)]
GRIP = ["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]
# arm targets (rad): the deploy home, a lifted mid pose, and an extended far pose; gripper open
POSES = {
    "rig_home": [0.0, 1.5708, 1.5708, 0.0, 0.0, 0.0],
    "rig_sleep": [0.0418, 0.0, 0.0017, -0.001, 0.0017, 0.0044],
    "home": [0.0, 0.79, 0.79, 0.0, 0.0, 0.0],
    "mid": [0.0, 1.20, 0.60, 0.30, 0.20, 0.0],
    "far": [0.0, 1.55, 0.25, 0.60, 0.0, 0.0],
}
GRIP_OPEN = 0.04
if args_cli.poses_json:
    with open(args_cli.poses_json) as f:
        POSES = {k: [float(x) for x in v["q"][:6]] for k, v in json.load(f).items()}

env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
env_cfg.seed = 3
apply_solver_choice(env_cfg, args_cli.solver)
for name in ("arm_gains", "gripper_gains", "randomize_arm_start"):
    if getattr(env_cfg.events, name, None) is not None:
        setattr(env_cfg.events, name, None)
if args_cli.disable_gravity:
    env_cfg.scene.robot.spawn.rigid_props.disable_gravity = True
env = gym.make(args_cli.task, cfg=env_cfg)
u = env.unwrapped
robot = u.scene["robot"]
ids = [robot.find_joints(j)[0][0] for j in ARM + GRIP]
dt = float(u.physics_dt)
env.reset()
result = {
    "task": args_cli.task,
    "solver": args_cli.solver,
    "disable_gravity": args_cli.disable_gravity,
    "physics_dt": dt,
    "poses": {},
}
with torch.inference_mode():
    for label, arm in POSES.items():
        target = torch.as_tensor(arm + [GRIP_OPEN, GRIP_OPEN], device=u.device, dtype=torch.float32)
        qq = robot.data.joint_pos.torch.clone()
        qq[0, ids] = target
        robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
        n = int(round(args_cli.hold_s / dt))
        trace = []
        for k in range(n):
            tt = robot.data.joint_pos_target.torch.clone()
            tt[0, ids] = target
            robot.set_joint_position_target(tt)
            u.scene.write_data_to_sim()
            u.sim.step()
            u.scene.update(dt)
            if k >= n - int(round(0.5 / dt)):
                trace.append(robot.data.joint_pos.torch[0, ids].cpu().numpy().copy())
        q = np.mean(np.stack(trace), axis=0)
        qd = robot.data.joint_vel.torch[0, ids].cpu().numpy()
        tau = robot.data.applied_torque.torch[0, ids].cpu().numpy() if hasattr(robot.data, "applied_torque") else None
        result["poses"][label] = {
            "target": [float(v) for v in target.cpu().numpy()],
            "settled_error_rad": [float(v) for v in (q - target.cpu().numpy())],
            "settled_vel_rad_s": [float(v) for v in qd],
            "applied_torque": None if tau is None else [float(v) for v in tau],
        }
        err = result["poses"][label]["settled_error_rad"]
        print(
            f"[sag] {label}: error j0..j5 = "
            + " ".join(f"{e:+.4f}" for e in err[:6])
            + f"  grip {err[6]:+.4f} {err[7]:+.4f}",
            flush=True,
        )
os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
with open(args_cli.out, "w") as f:
    json.dump(result, f, indent=1)
print(f"[sag] wrote {args_cli.out}", flush=True)
env.close()
simulation_app.close()
