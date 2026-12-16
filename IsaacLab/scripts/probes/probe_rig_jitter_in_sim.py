# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reproduce the rig's reach jitter inside the sim, and the deploy-loop fix.

The rig trial of 2026-09-11 showed joints snapping to each 30 Hz setpoint at 2 to 5 rad/s
and the policy's output flipping direction almost every step, driven by the velocity it
observed. In sim the joints never exceed the actuator's velocity cap and the PD is soft,
so the policy never met such velocities. This runs one exported reach policy (its
TorchScript and spec, through the deploy runtime) in the reach env under three actuator
and loop settings and reports the rig trial's signature numbers for each:

  sim        : the training actuator (velocity caps, vendor gains), the sim's joint velocity
  rig-like   : no velocity cap and a stiff position loop (the firmware), instantaneous velocity
  rig+fix    : rig-like actuator, but setpoints rate-limited to the caps and the velocity
               the policy sees is the position difference over the control period

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_rig_jitter_in_sim.py \\
      --export to_rig/irl/reach_v1_bundle physics=newton
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--export", type=str, required=True, help="export dir with policy.pt and spec.json")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--stiff", type=float, default=5.0, help="rig-like stiffness multiplier on the vendor gains")
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
from vision_student_runtime import RateLimit, VisionStudentRuntime  # noqa: E402

ARM_GROUPS = ("left_shoulder", "left_wrist_pitch", "left_wrist_distal")


def run(setting: str) -> dict:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 3
    apply_solver_choice(env_cfg, "icf")
    # a clean actuator: no gain DR, no action delay or lag, so the setting is the only variable
    env_cfg.events.arm_gains = None
    env_cfg.events.gripper_gains = None
    env_cfg.observations.policy.enable_corruption = False
    for name in ("arm_action", "gripper_action"):
        term = getattr(env_cfg.actions, name)
        term.min_delay = term.max_delay = 0
        term.lag_beta_range = (1.0, 1.0)
    if setting != "sim":
        for g in ARM_GROUPS:
            act = env_cfg.scene.robot.actuators[g]
            act.velocity_limit_sim = 50.0
            act.stiffness = act.stiffness * args_cli.stiff
            act.damping = act.damping * args_cli.stiff**0.5
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    rt = VisionStudentRuntime(args_cli.export, device="cpu")
    spec = rt.spec
    joint_ids = [robot.find_joints(n)[0][0] for n in spec["joints"]["names"]]
    period = 1.0 / float(spec["control_hz"])
    caps = spec.get("velocity_cap_per_joint_rad_s") or [None] * len(joint_ids)
    limiters = [RateLimit(caps, period) for _ in range(u.num_envs)]
    rts = [VisionStudentRuntime(args_cli.export, device="cpu") for _ in range(u.num_envs)]
    env.reset()
    q_prev = None
    raws, qds = [], []
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            q = robot.data.joint_pos.torch[:, joint_ids].cpu().numpy()
            qd = robot.data.joint_vel.torch[:, joint_ids].cpu().numpy()
            if setting == "rig+fix":
                qd = qd if q_prev is None else (q - q_prev) / period
            q_prev = q
            targets = []
            step_raw = []
            for i, r in enumerate(rts):
                out = r.step({}, q[i], qd[i])
                step_raw.append(out["raw_action"][:6])
                t = np.concatenate([out["arm_targets"], out["gripper_targets"]])
                if setting == "rig+fix":
                    t = limiters[i](t, q[i])
                targets.append(t)
            targets = np.array(targets)
            # hand the (possibly rate-limited) joint targets to the sim as the raw action that maps to them
            arm_raw = (targets[:, :6] - np.array(spec["actions"]["arm"]["offset"])) / np.array(
                spec["actions"]["arm"]["scale"]
            )
            grip_raw = (targets[:, 6:8] - np.array(spec["actions"]["gripper"]["offset"])) / np.array(
                spec["actions"]["gripper"]["scale"]
            )
            action = torch.as_tensor(np.concatenate([arm_raw, grip_raw], axis=1), dtype=torch.float32, device=u.device)
            env.step(action)
            raws.append(np.array(step_raw))
            qds.append(robot.data.joint_vel.torch[:, joint_ids[:6]].cpu().numpy())
        ee = u.scene["ee_frame"].data.target_pos_w[:, 0, :] - u.scene.env_origins
        d = torch.linalg.vector_norm(ee - torch.tensor([0.0, 0.0, 0.15], device=ee.device), dim=-1).cpu().numpy()
    env.close()
    raws = np.array(raws)  # (T, N, 6)
    qds = np.array(qds)
    d_raw = np.diff(raws, axis=0)
    flips_raw = (np.sign(d_raw[1:]) * np.sign(d_raw[:-1]) < 0).mean()
    flips_qd = (np.sign(qds[1:]) * np.sign(qds[:-1]) < 0).mean()
    return {
        "mean |qd| rad/s": float(np.abs(qds).mean()),
        "max |qd| rad/s": float(np.abs(qds).max()),
        "qd sign flips (frac of steps)": float(flips_qd),
        "mean |delta raw|": float(np.abs(d_raw).mean()),
        "delta raw sign flips (frac)": float(flips_raw),
        "fingertip to point at the end (m)": float(d.mean()),
    }


def main() -> int:
    print(
        "[jitter] rig trial 17:48:43 for reference: mean |qd| 0.79, max 5.09, qd sign flips 0.57, mean |delta raw| 0.08, delta raw flips 0.70"
    )
    for setting in ("sim", "rig-like", "rig+fix"):
        r = run(setting)
        print(f"[jitter] {setting:9s}: " + ", ".join(f"{k} {v:.2f}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
