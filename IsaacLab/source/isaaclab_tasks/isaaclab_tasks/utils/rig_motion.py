# SPDX-License-Identifier: BSD-3-Clause
"""Contract for a checkpoint trained with the six-axis command profile."""

from __future__ import annotations

import json
import math
from pathlib import Path


def motion_contract(cfg):
    """Read resolved values after CLI overrides. Velocity and acceleration are per arm joint."""
    arm = cfg.actions.arm_action
    dt = cfg.sim.dt * cfg.decimation
    if not math.isclose(dt, 1 / 30, rel_tol=1e-6):
        raise ValueError(f"Expected 30 Hz rig control, got dt={dt}")
    if not (getattr(arm, "cmd_brake", False) and 0 < arm.cmd_vel_cap <= 0.5
            and 0 < arm.cmd_acc_cap <= 1.0 and 0 < arm.cmd_lead <= 0.3):
        raise ValueError("Slow rig requires braking, speed <= 0.5, acceleration <= 1.0 and lead <= 0.3")
    if arm.cmd_zone_body or arm.relative_step or arm.plan_from_measured:
        raise ValueError("The rig profile requires absolute arm targets without a simulation-only speed zone")
    if not getattr(cfg.terminations, "command_fault", None):
        raise ValueError("Missing command fault termination")
    for action in (arm, cfg.actions.gripper_action):
        lo, hi = action.goal_time_periods
        if not 0 < lo <= 3 <= hi:
            raise ValueError("The controller's three-period plan must be in the training range")
    return {
        "version": "discrete_brake_v1",
        "period_s": dt,
        "vel_cap_rad_s": arm.cmd_vel_cap,
        "acc_cap_rad_s2": arm.cmd_acc_cap,
        "lead_rad": arm.cmd_lead,
        "goal_time_periods": 3,
        "arm_scale": arm.scale,
        "arm_clip": arm.clip,
        "binary_gripper": cfg.actions.gripper_action.binary,
    }


def check_training_motion(cfg, checkpoint):
    """A checkpoint trained with a different limiter cannot be fixed by slowing it at export."""
    path = Path(checkpoint).parent / "rig_motion.json"
    if not path.is_file():
        raise ValueError(f"No slow training profile at {path}. Use a teacher trained from scratch with the rig launcher.")
    if json.loads(path.read_text()) != json.loads(json.dumps(motion_contract(cfg))):
        raise ValueError(f"Command profile differs from the training run in {path}")


def record_training_motion(cfg, log_dir, parent_checkpoint=None):
    if parent_checkpoint is not None:
        check_training_motion(cfg, parent_checkpoint)
    path = Path(log_dir) / "rig_motion.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(motion_contract(cfg), indent=2, allow_nan=False) + "\n")
