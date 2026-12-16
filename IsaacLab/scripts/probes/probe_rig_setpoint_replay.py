# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Open-loop dynamics check against a rig trial log.

The rig's deploy loop logs the setpoint it sent each control step (SENT_setpoint_j*) and
the joint state measured after it (MEAS_next_q/qd). This feeds the sim's actuator the same
setpoint sequence, with no policy in the loop, and compares the sim's joint response with
the rig's, two ways: ``ramp`` (the training actuator: the target rate-clamped per physics
tick to the velocity cap) and ``step`` (no rate clamp: each setpoint lands as a step at
the start of its control period, the way the rig's firmware received them with goal_time
0). If the ``step`` response rings like the rig did, the sim's PD and inertias match the
hardware and the input shape alone explains the trial; if it does not, the hardware's
controller is stiffer or less damped than the sim's.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_rig_setpoint_replay.py \\
      --csv to_rig/irl/trial_2026-09-11_17-48-43_io.csv physics=newton
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--csv", type=str, required=True)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

ARM = [f"follower_left_joint_{i}" for i in range(6)]
GRIP = ["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]


def signature(q: np.ndarray, sent: np.ndarray) -> dict:
    """Per-joint ring numbers from a (T, 6) position trace against the (T, 6) setpoints."""
    v = np.diff(q, axis=0) * 30.0
    flips = (np.sign(v[1:]) * np.sign(v[:-1]) < 0).mean(0)
    return {
        "peak |qd| rad/s": np.abs(v).max(0),
        "qd sign flips": flips,
        "|q - setpoint| mean rad": np.abs(q - sent).mean(0),
    }


def run(mode: str, d: pd.DataFrame) -> np.ndarray:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 3
    apply_solver_choice(env_cfg, "icf")
    env_cfg.events.arm_gains = None
    env_cfg.events.gripper_gains = None
    env_cfg.events.randomize_arm_start = None
    for name in ("arm_action", "gripper_action"):
        term = getattr(env_cfg.actions, name)
        term.min_delay = term.max_delay = 0
        term.lag_beta_range = (1.0, 1.0)
    if mode == "step":
        for g in ("left_shoulder", "left_wrist_pitch", "left_wrist_distal"):
            env_cfg.scene.robot.actuators[g].velocity_limit_sim = 50.0
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    ids = [robot.find_joints(j)[0][0] for j in ARM + GRIP]
    arm_term, grip_term = u.action_manager.get_term("arm_action"), u.action_manager.get_term("gripper_action")

    def flat(x, n):
        return x.reshape(-1)[:n] if torch.is_tensor(x) else torch.full((n,), float(x), device=u.device)

    env.reset()
    # start from the rig's measured state at step 0 (the observation is relative to the default)
    q0 = d[[f"obs_jpos_{j}" for j in ARM + GRIP]].values[0].astype(np.float32)
    q0 = torch.as_tensor(q0, device=u.device) + robot.data.default_joint_pos.torch[0, ids]
    qq = robot.data.joint_pos.torch.clone()
    qq[0, ids] = q0
    robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
    sent = d[[f"SENT_setpoint_j{i}" for i in range(7)]].values.astype(np.float32)
    out = []
    with torch.inference_mode():
        for k in range(len(d)):
            s = torch.as_tensor(sent[k], device=u.device)
            raw_arm = (s[:6] - flat(arm_term._offset, 6)) / flat(arm_term._scale, 6)
            g = s[6].repeat(2)
            raw_grip = (g - flat(grip_term._offset, 2)) / flat(grip_term._scale, 2)
            env.step(torch.cat([raw_arm, raw_grip]).unsqueeze(0).float())
            out.append(robot.data.joint_pos.torch[0, ids[:6]].cpu().numpy())
    env.close()
    return np.array(out)


def main() -> int:
    d = pd.read_csv(args_cli.csv)
    sent = d[[f"SENT_setpoint_j{i}" for i in range(6)]].values
    rig = d[[f"MEAS_next_q_{j}" for j in ARM]].values
    rows = {"rig": signature(rig, sent)}
    for mode in ("ramp", "step"):
        q = run(mode, d)
        rows[f"sim {mode}"] = signature(q, sent)
        rows[f"sim {mode}"]["rms(q - rig) rad"] = np.sqrt(((q - rig) ** 2).mean(0))
    for name, sig in rows.items():
        print(f"[replay] {name}")
        for k, v in sig.items():
            print(f"[replay]    {k:26s} " + " ".join(f"{x:6.2f}" for x in v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
