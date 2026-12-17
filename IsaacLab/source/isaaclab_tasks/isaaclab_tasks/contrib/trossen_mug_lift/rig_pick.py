# SPDX-License-Identifier: BSD-3-Clause
"""Mug pickup for the slow, continuous-gripper plant task."""

import os
from typing import NamedTuple

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from . import mdp
from .trossen_mug_lift_env_cfg import MUG_RIM_HEIGHT, MUG_RIM_RADIUS

MOUTH_INNER_RADIUS = 0.035
LIFT_HEIGHT = 0.040
# A grip across the body spans roughly 75 mm. The wall is only a few mm thick.
WIDE_GRASP_SPAN = 0.060
GRASP_BONUS = 10.0
# Half-diagonal of the 17.1 by 19.6 mm gripping face in stationary_ai.usd.
PAD_REACH = 0.0131


def enabled():
    return os.environ.get("S2R_RIG_PROFILE") == "slow" and os.environ.get("S2R_LIFT_RIM_GRASP", "1") == "1"


def shared_gripper():
    """Older slow checkpoints used independent simulated carriages."""
    return enabled() and os.environ.get("S2R_LIFT_SHARED_GRIPPER", "1") == "1"


class GripState(NamedTuple):
    distance: torch.Tensor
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
    """Distance to the mug envelope, pad depth and grip types in the mug frame."""
    middle = pads.mean(dim=1)
    radial = torch.linalg.vector_norm(middle[:, :2], dim=1)
    # Inside the mug's footprint, reaching the lip is enough. Neither going
    # deeper nor choosing a particular opening or side earns more reach.
    horizontal = (radial - MUG_RIM_RADIUS).clamp_min(0)
    vertical = (middle[:, 2] - MUG_RIM_HEIGHT).clamp_min(0) + (-middle[:, 2]).clamp_min(0)
    distance = torch.hypot(horizontal, vertical)
    radii = torch.linalg.vector_norm(pads[..., :2], dim=-1)
    depth = MUG_RIM_HEIGHT - pads[..., 2]
    both_inside = ((radii < MOUTH_INNER_RADIUS) & (depth > 0)).all(dim=1)
    seated = (depth.amin(dim=1) > 0.004) & (pads[..., 2].amin(dim=1) > 0.0)
    # Check the measured span across the cup. A large opening during the
    # approach is free. Only a loaded clamp can incur the wide-grasp cost.
    jaw = pads[:, 0] - pads[:, 1]
    opposite = (pads[:, 0, :2] * pads[:, 1, :2]).sum(dim=1) < 0
    outside = seated & opposite & (torch.linalg.vector_norm(jaw[:, :2], dim=1) >= WIDE_GRASP_SPAN)
    # A one-wall pinch is a diagnostic label only.
    alignment = (middle[:, :2] * jaw[:, :2]).sum(dim=1).abs()
    wall_alignment = alignment / (radial * torch.linalg.vector_norm(jaw, dim=1)).clamp_min(1e-8)
    straddling = (
        (radii.amin(dim=1) < 0.0355)
        & (radii.amax(dim=1) > 0.0365)
        & seated
        & (wall_alignment > 0.55)
        & (radial > 0.020)
    )
    return distance, seated, straddling, outside, both_inside


def loaded_pads(env, pads):
    """Both fingers must carry the load near their gripping faces."""
    data = env.scene.sensors["pad_object_contact"].data
    # Newton supplies a contact centroid per finger and mug collision shape.
    # Unloaded shapes have no position. Combine the others by normal force.
    weights = torch.linalg.vector_norm(data.force_matrix_w.torch, dim=-1, keepdim=True)
    points = torch.where(weights > 0, data.contact_pos_w.torch, 0.0)
    centres = (points * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1e-8)
    mug = env.scene["object"].data
    faces = mug.root_pos_w.torch[:, None] + quat_apply(mug.root_quat_w.torch[:, None].expand(-1, 2, -1), pads)
    # The contact sensor may enumerate the two bodies in either order.
    direct = torch.linalg.vector_norm(centres - faces, dim=-1)
    reverse = torch.linalg.vector_norm(centres - faces.flip(1), dim=-1)
    return (direct <= PAD_REACH).all(dim=1) | (reverse <= PAD_REACH).all(dim=1)


def grip_state(env, pads=None):
    if pads is None:
        pads = pad_positions(env)
    distance, seated, straddling, outside, both_inside = grip_geometry(pads)
    command = env.command_manager.get_term("object_pose")
    pressure = mdp.opposed_grasp(env, "pad_object_contact", *command.cfg.hold_force_range)
    clamped = seated & ~both_inside & mdp.clamp_grasp(env, threshold=0.01) & pressure & loaded_pads(env, pads)
    mug = env.scene["object"].data
    rise = mug.root_pos_w.torch[:, 2] - (mug.default_root_state.torch[:, 2] + env.scene.env_origins[:, 2])
    return GripState(distance, straddling, outside, both_inside, clamped, rise)


class mug_pickup(ManagerTermBase):
    """Reward net approach, grip and carry with a sustained final delivery."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._best_carry = torch.full((env.num_envs,), -1.0, device=env.device)
        self._last_distance = torch.zeros_like(self._best_carry)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._stable = torch.zeros_like(self._count, dtype=torch.bool)
        self._ever = torch.zeros(env.num_envs, 7, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._best_carry[ids] = -1
        self._last_distance[ids] = 0
        self._ever[ids] = False
        self._count[ids] = 0
        self._stable[ids] = False

    def __call__(self, env, wide_grasp_cost: float = GRASP_BONUS):
        state = grip_state(env)
        command = env.command_manager.get_term("object_pose")
        distance, tilt = command._compute_error()
        valid = ~env.reset_terminated
        delivered = command._compute_success(distance, tilt) & state.lifted & valid
        self._count[:] = torch.where(delivered, self._count + 1, 0)
        self._stable[:] = self._count >= mdp.SUCCESS_HOLD_STEPS

        # An empty retreat gives back the progress earned on the way in.
        # Once the mug is gripped, moving it away should never cost reach.
        started = self._best_carry >= 0
        current = mdp._finite(state.distance).clamp_max(0.45)
        change = self._last_distance - current
        change = torch.where(state.both_inside, change.clamp_max(0), change)
        reach = 60.0 * torch.where(started & ~self._ever[:, 3], change, 0.0)
        self._last_distance[:] = current

        # Partial lifts count once. Dropping and re-grasping cannot pay twice.
        clearance = (state.rise / LIFT_HEIGHT).clamp(0, 1) * state.clamped
        carry = mdp._finite(60.0 * (1 - distance / 0.35).clamp(0, 1) * clearance)
        improved = torch.where(started, (carry - self._best_carry).clamp_min(0), 0.0)
        self._best_carry[:] = torch.maximum(self._best_carry, carry)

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
        bonus = GRASP_BONUS * new[:, 3] + 10.0 * new[:, 4]
        # Charge the first side-to-side clamp once. Let PPO keep earning
        # lift and delivery credit without an incentive to drop the mug.
        wide_cost = wide_grasp_cost * new[:, 6]
        progress = (reach + improved + bonus - wide_cost) / env.step_dt
        return torch.where(valid, progress + 24.0 * self._stable - 3.0 * state.both_inside, 0.0)
