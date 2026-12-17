# SPDX-License-Identifier: BSD-3-Clause
"""The six arm setpoints before the controller's built-in 1/N filter.

Matches FirmwareJointPositionAction._limit_command with cmd_brake enabled and
no spatial speed zone. No robot driver or simulation dependencies. Use once
per control period after applying the policy's joint target clip. Start at
rest and retain the same instance through handover. The gripper is separate.
"""

from __future__ import annotations

import math

import numpy as np


class CommandProfileFault(RuntimeError):
    """An invalid reading or infeasible step. Do not send a command or continue the rollout."""


def _vector(value, name: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        v = np.asarray(value, dtype=np.float32)
    if v.shape != (6,) or not np.isfinite(v).all():
        raise ValueError(f"Expected six finite values for {name}")
    return v


class RigCommandProfile:
    """Bound setpoint speed and acceleration using consecutive commands.

    lower and upper are the robot's hard limits in the policy's arm joint
    order. Goals may have a tighter software clip. The first step starts at
    measured q, even if that pose is outside the software clip.
    """

    def __init__(self, period_s, vel_cap_rad_s, acc_cap_rad_s2, lead_rad, lower, upper):
        dt, speed, accel, lead = map(float, (period_s, vel_cap_rad_s, acc_cap_rad_s2, lead_rad))
        if not all(math.isfinite(x) and x > 0.0 for x in (dt, speed, accel, lead)):
            raise ValueError("Expected positive finite period, speed, acceleration and lead")
        self._lower = _vector(lower, "hard lower bounds").copy()
        self._upper = _vector(upper, "hard upper bounds").copy()
        if not (self._lower < self._upper).all():
            raise ValueError("Each lower bound must be below its upper bound")
        vmax, dv = speed * dt, accel * dt**2
        if min(vmax, dv) <= 1e-6 or max(vmax, dv, lead) > np.finfo(np.float32).max:
            raise ValueError("Arm limits exceed the float32 profile's range")
        self._lead = np.float32(lead)
        if self._lead <= 0.0:
            raise ValueError("Lead is too small to represent")
        # Same roundoff reserves as the batched simulation, in radians per tick.
        self._vmax = np.float32(vmax)
        self._accel = np.float32(dv)
        self._speed = np.float32(vmax - 2.5e-7)
        self._dv = np.float32(dv - 2.5e-7)
        self._brake = np.float32(dv - 7.5e-7)
        self._half_brake = np.float32(0.5 * (dv - 7.5e-7))
        self._command = None
        self._move = np.zeros(6, dtype=np.float32)
        self._fault = False

    def _read(self, value, name):
        try:
            return _vector(value, name)
        except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
            self._fault = True
            raise CommandProfileFault(f"Invalid arm {name}") from exc

    def _position(self, measured):
        q = self._read(measured, "measurement")
        if ((q < self._lower - self._accel) | (q > self._upper + self._accel)).any():
            self._fault = True
            raise CommandProfileFault("Measured arm outside hard stops by more than one startup increment")
        return q

    def reset(self, measured):
        """Reinitialize only when stationary. Explicit reset is required after a fault."""
        self._command = self._position(measured).copy()
        self._move.fill(0.0)
        self._fault = False

    def step(self, goal, measured) -> np.ndarray:
        """Return a fresh six-vector, or latch a fault without issuing a setpoint."""
        if self._fault:
            raise CommandProfileFault("Profile fault latched")
        q = self._position(measured)
        target = self._read(goal, "goal")
        prev = q if self._command is None else self._command
        # Brake toward the lead boundary before a stalled joint hits the clamp.
        lo = np.maximum(self._lower, q - self._lead)
        hi = np.minimum(self._upper, q + self._lead)
        left = np.clip(target, lo, hi) - prev
        # n discrete moves starting at m cover n*m - n*(n-1)*brake/2.
        n = np.maximum(1.0, np.ceil((np.sqrt(1.0 + 8.0 * np.abs(left) / self._brake) - 1.0) * 0.5))
        reach = np.minimum(np.abs(left) / n + (n - 1.0) * self._half_brake, self._vmax)
        desired = np.clip(left, -reach, reach)
        move = self._move + np.clip(desired - self._move, -self._dv, self._dv)
        cmd = np.clip(prev + np.clip(move, -self._speed, self._speed), lo, hi)
        actual = cmd - prev
        bad = (
            ~np.isfinite(actual)
            | (lo > hi)
            | (np.abs(actual) > self._vmax)
            | (np.abs(actual - self._move) > self._accel)
        )
        if bad.any():
            self._fault = True
            raise CommandProfileFault("No valid profile step within joint, lead and rate bounds")
        self._move = actual
        self._command = cmd
        return cmd.copy()
