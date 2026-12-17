# SPDX-License-Identifier: BSD-3-Clause
"""Mug pickup for the slow, continuous-gripper plant task."""

import os
from typing import NamedTuple

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from . import mdp
from .trossen_mug_lift_env_cfg import MUG_RIM_HEIGHT

MOUTH_INNER_RADIUS = 0.035
LIFT_HEIGHT = 0.040


def enabled():
    return os.environ.get("S2R_RIG_PROFILE") == "slow" and os.environ.get("S2R_LIFT_RIM_GRASP", "1") == "1"


class GripState(NamedTuple):
    distance: torch.Tensor
    alignment: torch.Tensor
    straddling: torch.Tensor
    outside: torch.Tensor
    both_inside: torch.Tensor
    clamped: torch.Tensor
    rise: torch.Tensor

    @property
    def lifted(self):
        return self.clamped & (self.rise > LIFT_HEIGHT)


def pad_positions(env):
    """Grip face centres in the mug frame, in metres. The finger link origins are at the palm."""
    robot, mug = env.scene["robot"], env.scene["object"].data
    if not hasattr(env, "_mug_pad_frames"):
        ids = [robot.find_bodies(name)[0][0] for name in mdp._PAD_BODIES]
        # Centre of each inner contact face of the stationary_ai.usd finger meshes.
        offsets = torch.tensor([[0.06105, -0.02297, -0.0014], [0.06105, 0.02297, -0.0014]], device=env.device)
        env._mug_pad_frames = ids, offsets
    ids, offsets = env._mug_pad_frames
    pos = robot.data.body_pos_w.torch[:, ids]
    faces = pos + quat_apply(robot.data.body_quat_w.torch[:, ids], offsets.expand_as(pos))
    return quat_apply_inverse(mug.root_quat_w.torch[:, None].expand(-1, 2, -1), faces - mug.root_pos_w.torch[:, None])


def grip_geometry(pads):
    """Measure a one-wall pinch and a grasp across opposite sides in the moving mug frame."""
    # The Inomata lip has an inner radius near 35 mm and an outer radius near 39 mm.
    # The wall tapers below the rim. Aim the midpoint at it, 20 mm below the lip.
    radii = torch.linalg.vector_norm(pads[..., :2], dim=-1)
    middle = pads.mean(dim=1)
    radial = torch.linalg.vector_norm(middle[:, :2], dim=1)
    height = middle[:, 2] - (MUG_RIM_HEIGHT - 0.020)
    distance = torch.sqrt((radial - 0.036).square() + height.square())
    jaw = pads[:, 0] - pads[:, 1]
    alignment = (middle[:, :2] * jaw[:, :2]).sum(dim=1).abs()
    wall_alignment = alignment / (radial * torch.linalg.vector_norm(jaw, dim=1)).clamp_min(1e-8)
    # A jaw across the diameter must approach the centre with room for both outer
    # walls. Closing the jaws together inside the mouth should never improve its score.
    opposed = (pads[:, 0, :2] * pads[:, 1, :2]).sum(dim=1) < -0.7 * radii.prod(dim=1)
    exterior_distance = torch.sqrt(radial.square() + height.square() + (radii - 0.040).square().mean(dim=1))
    horizontal = torch.linalg.vector_norm(jaw[:, :2], dim=1) / torch.linalg.vector_norm(jaw, dim=1).clamp_min(1e-8)
    alignment = torch.where(exterior_distance < distance, horizontal, wall_alignment)
    distance = torch.minimum(distance, exterior_distance)
    depth = MUG_RIM_HEIGHT - pads[..., 2]
    both_inside = ((radii < MOUTH_INNER_RADIUS) & (depth > 0)).all(dim=1)
    seated = (depth.amin(dim=1) > 0.004) & (pads[..., 2].amin(dim=1) > 0.0)
    outside = seated & opposed & (radii.amin(dim=1) > 0.0365) & (radii.amax(dim=1) < 0.05)
    straddling = (
        (radii.amin(dim=1) < 0.0355)
        & (radii.amax(dim=1) > 0.0365)
        & seated
        & (wall_alignment > 0.55)
        & (radial > 0.020)
    )
    return distance, alignment, straddling, outside, both_inside


def grip_state(env):
    distance, alignment, straddling, outside, both_inside = grip_geometry(pad_positions(env))
    command = env.command_manager.get_term("object_pose")
    pressure = mdp.opposed_grasp(env, "pad_object_contact", *command.cfg.hold_force_range)
    clamped = (straddling | outside) & mdp.clamp_grasp(env, threshold=0.01) & pressure
    mug = env.scene["object"].data
    rise = mug.root_pos_w.torch[:, 2] - (mug.default_root_state.torch[:, 2] + env.scene.env_origins[:, 2])
    return GripState(distance, alignment, straddling, outside, both_inside, clamped, rise)


class mug_pickup(ManagerTermBase):
    """Reward incremental reach, straddle, grasp and carry with a sustained final delivery."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._best = torch.full((env.num_envs, 2), -1.0, device=env.device)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._stable = torch.zeros_like(self._count, dtype=torch.bool)
        self._ever = torch.zeros(env.num_envs, 7, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._best[ids] = -1
        self._ever[ids] = False
        self._count[ids] = 0
        self._stable[ids] = False

    def __call__(self, env):
        state = grip_state(env)
        command = env.command_manager.get_term("object_pose")
        distance, tilt = command._compute_error()
        valid = ~env.reset_terminated
        delivered = command._compute_success(distance, tilt) & state.lifted & valid
        self._count[:] = torch.where(delivered, self._count + 1, 0)
        self._stable[:] = self._count >= mdp.SUCCESS_HOLD_STEPS

        # Keep the approach informative from home (~35 cm above the mug). Give extra
        # credit near the wall for orienting the jaws across it. No income for parking.
        reach = 15.0 * (1 - state.distance / 0.45).clamp(0, 1)
        reach += 8.0 * (1 - torch.tanh(state.distance / 0.05)) * state.alignment
        # Give a genuine clamp credit for each new millimetre before it clears
        # the lift threshold. Dropping and re-grasping cannot earn it twice.
        clearance = (state.rise / LIFT_HEIGHT).clamp(0, 1) * state.clamped
        carry = 60.0 * (1 - distance / 0.35).clamp(0, 1) * clearance
        scores = mdp._finite(torch.stack((reach.masked_fill(state.both_inside, 0), carry), dim=1))
        started = self._best[:, 0] >= 0
        improved = torch.where(started[:, None], (scores - self._best).clamp_min(0), 0.0)
        self._best[:] = torch.maximum(self._best, scores)

        milestones = torch.stack(
            (
                state.distance < 0.05,
                state.straddling | state.outside,
                state.both_inside,
                state.clamped,
                state.lifted,
                state.clamped & state.straddling,
                state.clamped & state.outside,
            ),
            dim=1,
        )
        new = milestones & ~self._ever & started[:, None]
        self._ever |= milestones
        near, seated, inside, grasped, lifted, wall, outside = self._ever.unbind(dim=1)
        command.record_delivery(
            self._stable,
            success_rate_physical=self._stable,
            lift_near_rim=near,
            lift_seated=seated,
            lift_both_inside=inside,
            lift_grasped=grasped,
            lift_wall_grasp=wall,
            lift_outside_grasp=outside,
            lift_raised=lifted,
        )
        bonus = 5.0 * new[:, 1] + 10.0 * new[:, 3] + 10.0 * new[:, 4]
        progress = (improved.sum(dim=1) + bonus) / env.step_dt
        return torch.where(valid, progress + 24.0 * self._stable - 3.0 * state.both_inside, 0.0)
