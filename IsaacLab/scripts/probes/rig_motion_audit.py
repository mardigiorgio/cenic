# SPDX-License-Identifier: BSD-3-Clause
"""Measure one rollout's command stream before firmware interpolation and automatic resets."""

import math

import torch


class MotionAudit:
    """For offline probes only. Call observe after each step with the pre-step alive mask."""

    def __init__(self, env):
        self.arm = arm = env.action_manager.get_term("arm_action")
        self.enabled = getattr(arm.cfg, "cmd_brake", False)
        if not self.enabled:
            return
        self.dt = float(env.step_dt)
        self._limit = arm._limit_command
        self._apply = arm.apply_actions
        self._above_speed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._qd = None
        self._sample = None
        self._prev = self._move = None
        self._peak = torch.zeros(6, device=env.device)
        self._checked = False
        self._steps = 0

        def capture(goal):
            cmd = self._limit(goal)
            q = arm._asset.data.joint_pos.torch[:, arm._joint_ids]
            self._qd = arm._asset.data.joint_vel.torch[:, arm._joint_ids].abs()
            self._sample = (cmd.clone(), q.clone(), arm._cmd_fault.clone())
            return cmd

        def sample_velocity():
            # Read at each available physics apply, including between policy ticks
            # when the backend exposes the substeps.
            qd = arm._asset.data.joint_vel.torch[:, arm._joint_ids]
            self._qd = torch.maximum(self._qd, qd.abs())
            self._apply()

        arm._limit_command = capture
        arm.apply_actions = sample_velocity

    @torch.no_grad()
    def observe(self, alive, targets=None):
        if not self.enabled:
            return
        if self._sample is None:
            raise RuntimeError("The arm limiter was skipped")
        cmd, q, fault = self._sample
        qd = self._qd
        self._above_speed |= alive.bool() & (qd > self.arm.cfg.cmd_vel_cap).any(dim=1)
        self._sample = None
        if self._prev is None:
            self._prev, self._move = q, torch.zeros_like(q)
        delta = cmd - self._prev
        diff = torch.zeros_like(cmd)
        if targets is not None:
            other = torch.as_tensor(targets, dtype=cmd.dtype, device=cmd.device)
            if other.shape != cmd.shape:
                raise ValueError("Expected one six-joint runtime command per world")
            diff = cmd - other
            self._checked = True
        values = torch.stack((
            delta.abs() / self.dt,
            (delta - self._move).abs() / self.dt**2,
            (cmd - q).abs(),
            qd.abs(),
            diff.abs(),
            fault[:, None].expand_as(cmd).float(),
        ))
        peak = values.masked_fill(~alive.bool().view(1, -1, 1), 0.0).amax(dim=(1, 2))
        self._peak = torch.maximum(peak, self._peak)
        self._prev, self._move = cmd, delta
        self._steps += 1

    def report(self):
        if not self.enabled:
            return {"profile": "legacy"}
        self.arm._limit_command = self._limit
        self.arm.apply_actions = self._apply
        cfg = self.arm.cfg
        speed, accel, lead, measured, error, fault = self._peak.tolist()
        result = {
            "steps": self._steps,
            "max_command_rad_s": speed,
            "max_command_rad_s2": accel,
            "max_lead_rad": lead,
            "max_sampled_joint_rad_s": measured,
            "worlds_with_joint_speed_over_command_cap": int(self._above_speed.sum()),
            "max_runtime_error_rad": error if self._checked else None,
            "command_fault": bool(fault),
        }
        if (not self._steps or fault or not all(map(math.isfinite, (speed, accel, lead, measured, error)))
                or speed > cfg.cmd_vel_cap + 1e-6 or accel > cfg.cmd_acc_cap + 1e-6
                or lead > cfg.cmd_lead + 1e-6 or error > 2e-5):
            raise RuntimeError(f"Arm command check failed {result}")
        return result
