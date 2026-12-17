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
    grip = cfg.actions.gripper_action
    if not (grip.clip and set(grip.clip) == {".*"} and tuple(grip.clip[".*"]) == (0.0, 0.044)
            and not grip.relative_step and not grip.plan_from_measured):
        raise ValueError("Expected the rig gripper's absolute targets and 0 to 44 mm carriage limits")
    if not grip.delay_velocity:
        raise ValueError("The gripper position and velocity must have the same delay")
    for action in (arm, grip):
        lo, hi = action.goal_time_periods
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= 3 <= hi):
            raise ValueError("The controller's three-period plan must be in the training range")
    return {
        "version": "discrete_brake_v1",
        "period_s": dt,
        "physics_dt": cfg.sim.dt,
        "decimation": cfg.decimation,
        "vel_cap_rad_s": arm.cmd_vel_cap,
        "acc_cap_rad_s2": arm.cmd_acc_cap,
        "lead_rad": arm.cmd_lead,
        "goal_time_periods": 3,
        "arm_scale": arm.scale,
        "arm_clip": arm.clip,
        "gripper_scale": grip.scale,
        "gripper_clip": grip.clip,
        # Omit the field on historical profiles, which used independent targets.
        **({"shared_gripper": True} if getattr(grip, "shared_gripper", False) else {}),
        "gripper_positions": [grip.binary_close, grip.binary_open] if grip.binary else None,
        "binary_gripper": grip.binary,
        "gripper_latch": [grip.binary_latch_close, grip.binary_latch] if grip.binary else None,
    }


def check_training_motion(cfg, checkpoint):
    """A checkpoint trained with a different limiter cannot be fixed by slowing it at export."""
    path = Path(checkpoint).parent / "rig_motion.json"
    if not getattr(cfg.actions.arm_action, "cmd_brake", False):
        if path.is_file():
            raise ValueError(f"Refusing to remove braking from a checkpoint trained with {path}")
        return
    if not path.is_file():
        raise ValueError(f"No slow training profile at {path}. Use a teacher trained from scratch with the rig launcher.")
    saved = json.loads(path.read_text())
    current = json.loads(json.dumps(motion_contract(cfg)))
    if saved.get("shared_gripper", False) != current.get("shared_gripper", False):
        setting = int(saved.get("shared_gripper", False))
        raise ValueError(f"Gripper mapping differs from {path}. For a slow lift use S2R_LIFT_SHARED_GRIPPER={setting}.")
    if saved != current:
        raise ValueError(f"Command profile differs from the training run in {path}")


def record_training_motion(cfg, log_dir, parent_checkpoint=None):
    if parent_checkpoint is not None:
        check_training_motion(cfg, parent_checkpoint)
    path = Path(log_dir) / "rig_motion.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(motion_contract(cfg), indent=2, allow_nan=False) + "\n")
