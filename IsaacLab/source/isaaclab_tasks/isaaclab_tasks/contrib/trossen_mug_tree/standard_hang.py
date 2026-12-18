# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms of the rig-standard mug hang (RIG_STANDARD.md).

The slow teacher learns from home. Pickup and approach depend on the pads in the mug frame and the
live branch tip in the handle frame. A fresh entry unlocks release and a sustained return home.
The original profile is described below.

Isaac Lab lift's reach, grasp and lift terms (``standard_rewards``) carry the mug up; they stop paying once the
handle is threaded on the branch, so holding a threaded mug earns nothing more. The approach to the branch and the
threading are a potential (Ng, Harada and Russell 1999), the ManiSkill peg-insertion pattern of a pre-insert kernel
plus an insert stage: the handle loop's distance to the branch axis, paid face-on, and the threading itself. Once
threaded the potential no longer needs the grasp, so opening the gripper loses none of it. The task's income is the
hung state of robosuite ToolHang and RLBench place_cups: threaded, released, at rest, resting on the tree, tree
upright; held for ``hold_steps`` it counts as a success. The success does not end the episode, so the earlier the
mug hangs the more it earns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul

from ..trossen_mug_lift import rig_pick
from ..trossen_mug_lift import standard_rewards as std
from ..trossen_mug_lift.mdp import _finite, _pad_force_mags, mug_rim_ee_distance
from ..trossen_mug_lift.trossen_mug_lift_env_cfg import MUG_RIM_HEIGHT, MUG_RIM_RADIUS
from .mdp import (
    _HANDLE_X,
    _HANDLE_Z,
    _LOOP_CENTER_B,
    _geometry_like,
    branch_frame,
    branch_through_handle,
    handle_crossing,
    tree_limit_flags,
    tree_moved,
    tree_tilt,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# The stretch of the branch axis [m from the branch's base frame] on which a handle crossing counts as threaded.
_S_RANGE = (-0.005, 0.105)


def _threaded(env: ManagerBasedRLEnv, branch_base_env, branch_axis_env, s_range=_S_RANGE) -> torch.Tensor:
    return branch_through_handle(env, branch_base_env, branch_axis_env, s_range).float()


def hang_reach(
    env, std_m: float, rim_height: float, rim_radius: float, branch_base_env, branch_axis_env, s_range=_S_RANGE
):
    """The lift's reach to the grasp circle, until the handle is threaded."""
    reach = mug_rim_ee_distance(env, std_m, rim_height, rim_radius)
    return reach * (1.0 - _threaded(env, branch_base_env, branch_axis_env, s_range))


def hang_held(env, sensor_name: str, threshold: float, gate: str, branch_base_env, branch_axis_env, s_range=_S_RANGE):
    """The lift's grasp term, until the handle is threaded."""
    held = std.object_held(env, sensor_name, threshold, gate)
    return held * (1.0 - _threaded(env, branch_base_env, branch_axis_env, s_range))


def hang_lifted_held(
    env,
    minimal_height: float,
    sensor_name: str,
    threshold: float,
    gate: str,
    branch_base_env,
    branch_axis_env,
    s_range=_S_RANGE,
):
    """The lift's lifted-and-held term, until the handle is threaded."""
    lifted = std.object_lifted_held(env, minimal_height, sensor_name, threshold, gate)
    return lifted * (1.0 - _threaded(env, branch_base_env, branch_axis_env, s_range))


def hang_goal_distance(
    env,
    std_m: float,
    minimal_height: float,
    command_name: str,
    sensor_name: str,
    threshold: float,
    gate: str,
    branch_base_env,
    branch_axis_env,
    s_range=_S_RANGE,
):
    """The lift's goal tracking toward the hung pose (the tree-relative command), while lifted and held and until the
    handle is threaded: the carry to the branch, which the face-on potential alone does not direct."""
    tracking = std.object_goal_distance(env, std_m, minimal_height, command_name, sensor_name, threshold, gate)
    return tracking * (1.0 - _threaded(env, branch_base_env, branch_axis_env, s_range))


def pre_insert_keypoint_distance(
    env,
    target_pose_env: tuple[float, ...],
    keypoints: tuple[tuple[float, float, float], ...],
    tree_cfg: SceneEntityCfg = SceneEntityCfg("tree"),
) -> torch.Tensor:
    """Mean distance between the mug's body-frame ``keypoints`` and the same keypoints at ``target_pose_env``
    (x, y, z, qx, qy, qz, qw), a mug pose given for the tree's authored placement and carried with the live tree."""
    obj = env.scene["object"]
    tree = env.scene[tree_cfg.name]
    origins = env.scene.env_origins
    n = origins.shape[0]
    tgt = _geometry_like(target_pose_env, origins).unsqueeze(0).expand(n, 7)
    d_p, d_q = tree.data.default_root_state.torch[:, :3], tree.data.default_root_state.torch[:, 3:7]
    t_p, t_q = tree.data.root_pos_w.torch - origins, tree.data.root_quat_w.torch
    rel_p = quat_apply_inverse(d_q, tgt[:, :3] - d_p)
    rel_q = quat_mul(quat_inv(d_q), tgt[:, 3:7])
    goal_p = t_p + quat_apply(t_q, rel_p)
    goal_q = quat_mul(t_q, rel_q)
    k = _geometry_like(keypoints, origins)
    m = k.shape[0]
    kk = k.unsqueeze(0).expand(n, m, 3).reshape(-1, 3)
    now_p = obj.data.root_pos_w.torch - origins
    now = now_p.repeat_interleave(m, 0) + quat_apply(obj.data.root_quat_w.torch.repeat_interleave(m, 0), kk)
    goal = goal_p.repeat_interleave(m, 0) + quat_apply(goal_q.repeat_interleave(m, 0), kk)
    return torch.linalg.vector_norm(now - goal, dim=-1).reshape(n, m).mean(dim=1)


def hang_pre_insert_distance(
    env,
    std_m: float,
    target_pose_env: tuple[float, ...],
    keypoints: tuple[tuple[float, float, float], ...],
    minimal_height: float,
    sensor_name: str,
    threshold: float,
    gate: str,
    branch_base_env,
    branch_axis_env,
    s_range=_S_RANGE,
    tree_cfg: SceneEntityCfg = SceneEntityCfg("tree"),
):
    """The carry to the branch, on keypoints (Factory, Narang et al. 2022) and to a pre-insertion pose (the ManiSkill
    peg pattern): 1 - tanh(d / std) of ``pre_insert_keypoint_distance`` to a held mug pose with the handle loop on
    the branch axis just off its tip. Paid while the mug is lifted and held and until the handle is threaded. The
    mug's hung pose is no carry target: the rim pinch cannot hold the mug in that orientation at the tree, so
    tracking its position parks the mug beside the branch in an orientation that cannot thread."""
    distance = pre_insert_keypoint_distance(env, target_pose_env, keypoints, tree_cfg)
    paid = std.object_lifted_held(env, minimal_height, sensor_name, threshold, gate)
    paid = paid * (1.0 - _threaded(env, branch_base_env, branch_axis_env, s_range))
    return _finite(paid * (1.0 - torch.tanh(distance / std_m)))


def carry_insert_value(
    env,
    std_coarse: float,
    std_fine: float,
    target_pose_env: tuple[float, ...],
    keypoints: tuple[tuple[float, float, float], ...],
    s_start: float,
    s_end: float,
    lateral_tol: float,
    face_on_min: float,
    branch_base_env,
    branch_axis_env,
    approach: float = 0.015,
    tree_cfg: SceneEntityCfg = SceneEntityCfg("tree"),
    branch_radius: float = 0.0,
    tip: float | None = None,
) -> torch.Tensor:
    """The carry to the branch and the threading as two stages, from the mug's and the tree's poses alone.

    Stage 1, the carry: keypoint kernels (Factory, Narang et al. 2022) to the pre-insertion pose, 0.75 of a coarse and
    0.25 of a fine 1 - tanh(d / std), in [0, 1]. Stage 2, the insertion (the staged dense reward of ManiSkill's peg
    insertion: the number of stages done plus the current stage's share): 1 plus the share of the way covered along
    the branch axis from ``approach`` before the pre-insertion station ``s_start`` to the held depth ``s_end``, times
    how well the handle loop is lined up with the branch. A positive ``branch_radius`` scores clearance along
    the opening's two axes using the projected cylinder. Zero retains the original flat ``lateral_tol``
    and maximum of the two stages for existing policies."""
    distance = pre_insert_keypoint_distance(env, target_pose_env, keypoints, tree_cfg)
    carry = 0.75 * (1.0 - torch.tanh(distance / std_coarse)) + 0.25 * (1.0 - torch.tanh(distance / std_fine))
    obj = env.scene["object"]
    p = obj.data.root_pos_w.torch - env.scene.env_origins
    q = obj.data.root_quat_w.torch
    loop = p + quat_apply(q, _geometry_like(_LOOP_CENTER_B, p).expand_as(p))
    b0, ax = branch_frame(env, branch_base_env, branch_axis_env, p)
    along = ((loop - b0) * ax).sum(dim=-1)
    if branch_radius > 0.0:
        # Express the projected cylinder at the handle plane in mug coordinates.
        # This scores the line of approach before the tip reaches the opening.
        d = quat_apply_inverse(q, ax)
        r = quat_apply_inverse(q, b0 - p)
        dy = d[:, 1:2]
        safe_dy = torch.where(dy.abs() > 1e-6, dy, torch.ones_like(dy))
        crossing = r - d * (r[:, 1:2] / safe_dy)
        if tip is not None:
            # The projected clearance below is only a few mm wide. Guide the *opening* to the tip
            # over the last several cm, including approaches that miss the pre-insert pose.
            tip_error = r + tip * d - _geometry_like(_LOOP_CENTER_B, p)
            near_tip = torch.exp(-torch.linalg.vector_norm(tip_error, dim=1) / 0.05)
            carry = 0.5 * (carry + near_tip * dy[:, 0].abs())
        projected = branch_radius * torch.sqrt(1.0 + (d[:, ::2] / safe_dy).square())
        opening = _geometry_like((_HANDLE_X, _HANDLE_Z), p)
        centre = opening.mean(dim=1)
        half = 0.5 * (opening[:, 1] - opening[:, 0])
        room = half - projected
        # One unit is the available centre travel to first contact on that axis.
        # Reward centring throughout the opening, with a steep falloff beyond contact.
        offset = (crossing[:, ::2] - centre) / room.clamp_min(1e-6)
        error = offset.square().sum(dim=1).clamp_max(20.0)
        aperture = (room / (half - branch_radius).clamp_min(1e-6)).clamp(0.0, 1.0).prod(dim=1)
        fit = aperture * torch.exp(-0.5 * error * (1.0 + error))
        # Blend into the insertion reward instead of dropping the carry signal on a miss.
        entry = s_start + approach
        depth = ((entry - along) / (entry - s_end)).clamp(0.0, 1.0)
        width = max(approach, 1e-6)
        window = ((entry - along) / width).clamp(0.0, 1.0) * ((along - s_end + approach) / width).clamp(0.0, 1.0)
        angle = (1.0 + (dy[:, 0].abs() - face_on_min) / (1.0 - face_on_min)).clamp(0.0, 1.0)
        if tip is not None:
            # The handle can rest on a branch after threading. At that point the tip has cleared
            # the opening and demanding perfect cylinder centring again rewards backing out.
            station = -r[:, 1] / safe_dy[:, 0]
            relative = (crossing[:, ::2] - centre) / half
            through = (station < tip) & (station > _S_RANGE[0]) & (relative.abs() < 1).all(dim=1)
            seated = (1.0 - 0.06 * relative.square().sum(dim=1)).clamp_min(0.0)
            fit = torch.where(through, seated, fit)
            window = torch.where(through, 1.0, window)
        weight = window * angle
        return torch.lerp(carry, 1.0 + depth, fit * weight.square() * (3.0 - 2.0 * weight))

    lateral = torch.linalg.vector_norm(loop - (b0 + along.unsqueeze(-1) * ax), dim=-1)
    normal = quat_apply(q, _geometry_like((0.0, 1.0, 0.0), p).expand_as(p))
    face_on = (normal * ax).sum(dim=-1).abs()
    entry = s_start + approach
    on_the_way = ((along < entry) & (along > s_end - approach)).float()
    lined_up = (2.0 - lateral / lateral_tol).clamp(0.0, 1.0) * (
        1.0 + (face_on - face_on_min) / (1.0 - face_on_min)
    ).clamp(0.0, 1.0)
    depth = ((entry - along) / (entry - s_end)).clamp(0.0, 1.0)
    return torch.maximum(carry, on_the_way * lined_up * (1.0 + depth))


def hang_carry_insert(
    env,
    std_coarse: float,
    std_fine: float,
    target_pose_env: tuple[float, ...],
    keypoints: tuple[tuple[float, float, float], ...],
    s_start: float,
    s_end: float,
    lateral_tol: float,
    face_on_min: float,
    minimal_height: float,
    sensor_name: str,
    threshold: float,
    gate: str,
    branch_base_env,
    branch_axis_env,
    approach: float = 0.015,
    tree_cfg: SceneEntityCfg = SceneEntityCfg("tree"),
    branch_radius: float = 0.0,
    tip: float | None = None,
):
    """:func:`carry_insert_value`, paid while the mug is lifted and held."""
    value = carry_insert_value(
        env,
        std_coarse,
        std_fine,
        target_pose_env,
        keypoints,
        s_start,
        s_end,
        lateral_tol,
        face_on_min,
        branch_base_env,
        branch_axis_env,
        approach,
        tree_cfg,
        branch_radius=branch_radius,
        tip=tip,
    )
    paid = std.object_lifted_held(env, minimal_height, sensor_name, threshold, gate)
    return _finite(paid * value)


def rim_alignment(env, rim_height: float, rim_radius: float) -> torch.Tensor:
    """Bring the pad faces to opposite sides of any point on the mug wall.

    A closed hand over the rim, both fingers in the cup and a tangential approach can all
    put the TCP on its target circle. Use the actual pad positions to resolve these cases.
    """
    pads = rig_pick.pad_positions(env)
    middle = pads.mean(dim=1)
    radial = torch.linalg.vector_norm(middle[:, :2], dim=1)
    jaw = pads[:, 0] - pads[:, 1]
    length = torch.linalg.vector_norm(jaw, dim=1)
    alignment = (middle[:, :2] * jaw[:, :2]).sum(dim=1).abs() / (radial * length).clamp_min(1e-8)
    radii = torch.linalg.vector_norm(pads[:, :, :2], dim=2)
    # A finger must clear the lip on each side. The clamp itself is scored separately.
    inside = (radii.amin(dim=1) - rig_pick.MOUTH_INNER_RADIUS).clamp_min(0)
    outside = (rim_radius - radii.amax(dim=1)).clamp_min(0)
    above = (pads[:, :, 2].amax(dim=1) - rim_height + 0.010).clamp_min(0)
    below = (rim_height - 0.055 - pads[:, :, 2].amin(dim=1)).clamp_min(0)
    wall = (rim_radius + rig_pick.MOUTH_INNER_RADIUS) / 2
    distance = torch.hypot(radial - wall, above + below)
    straddle = alignment.clamp_max(1) * torch.exp(-(inside + outside) / 0.008)
    return torch.exp(-distance / 0.04) * (0.5 + 0.5 * straddle)


def mug_clearance(env) -> torch.Tensor:
    """Height of the lowest point of the cup cylinder above its spawn plane, in metres.

    The mug origin is the centre of its base. When the mug tips, subtract the downward
    extent of the circular cross section and use the lower of the base and rim centres.
    """
    mug = env.scene["object"].data
    rise = mug.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - mug.default_root_state.torch[:, 2]
    q = mug.root_quat_w.torch  # xyzw
    upright = (1.0 - 2.0 * q[:, :2].square().sum(dim=1)).clamp(-1.0, 1.0)
    radial_drop = MUG_RIM_RADIUS * (1.0 - upright.square()).clamp_min(0.0).sqrt()
    return rise + MUG_RIM_HEIGHT * upright.clamp_max(0.0) - radial_drop


def clamped_lift(env, target_rise, sensor_name, threshold=0.01, gate="clamp"):
    """Credit each millimetre of clearance up to the carry height while the pads oppose each other."""
    held = std.object_held(env, sensor_name, threshold, gate)
    return held * (mug_clearance(env) / target_rise).clamp(0.0, 1.0)


def handle_observation(env, branch_base_env, branch_axis_env, s_range):
    """Live pose features for aligning the opening, independent of where the two objects were placed."""
    obj = env.scene["object"].data
    p = obj.root_pos_w.torch - env.scene.env_origins
    q = obj.root_quat_w.torch
    base, axis = branch_frame(env, branch_base_env, branch_axis_env, p)
    tip = quat_apply_inverse(q, base + s_range[1] * axis - p)
    direction = quat_apply_inverse(q, axis)
    delta = tip - _geometry_like(_LOOP_CENTER_B, tip)
    # Signed errors at the handle plane multiplied by the normal component.
    # No division by a nearly zero component when the handle is edge-on.
    offset = delta[:, ::2] * direction[:, 1:2] - delta[:, 1:2] * direction[:, ::2]
    scale = _geometry_like((0.012, 0.030), tip)
    return torch.cat((delta.clamp(-0.5, 0.5), direction, torch.tanh(delta / 0.04), torch.tanh(offset / scale)), dim=1)


def command_observation(env):
    """What the rig sent and how fast it is moving, relative to the measured arm."""
    arm = env.action_manager.get_term("arm_action")
    q = env.scene["robot"].data.joint_pos.torch[:, arm._joint_ids]
    lead = (arm._cmd - q) / arm.cfg.cmd_lead
    velocity = arm._cmd_move / (env.step_dt * arm.cfg.cmd_vel_cap)
    state = torch.cat((lead, velocity), dim=1).clamp(-1.0, 1.0)
    # At reset the controller only sets its fresh flag. The next command starts from rest.
    return torch.where(arm._cmd_fresh[:, None], 0.0, state)


def tip_alignment(tip, direction, branch_radius: float) -> torch.Tensor:
    """Approach score in [0, 1] from the branch tip and unit axis in the mug frame.

    The wide kernel brings the loop to the free end. The narrow kernel rewards lining up
    the opening before crossing. Project the cylinder onto the loop plane so an oblique
    branch has less clearance. No particular wrist pose or roll about the branch is required.
    """
    delta = tip - _geometry_like(_LOOP_CENTER_B, tip)
    distance = torch.linalg.vector_norm(delta, dim=1)
    normal = direction[:, 1].abs().clamp_max(1)
    slope = direction[:, ::2] / torch.where(normal > 1e-5, direction[:, 1], 1.0)[:, None]
    opening = _geometry_like((_HANDLE_X, _HANDLE_Z), tip)
    half = 0.5 * (opening[:, 1] - opening[:, 0])
    room = half - branch_radius * torch.sqrt(1.0 + slope.square())
    offset = tip[:, ::2] - tip[:, 1:2] * slope - opening.mean(dim=1)
    error = (offset / room.clamp_min(1e-6)).square().sum(dim=1)
    fit = torch.exp(-0.5 * error) * (room > 0).all(dim=1)
    # Turn the opening face-on throughout the carry. Aiming at the closest point on
    # the shaft can strand the loop on the wrong side of the tip. Give progressively
    # less credit for passing behind the free end without threading the handle.
    axial = -(delta * direction).sum(dim=1)
    exposed = torch.exp(axial.clamp_max(0.0) / 0.025)
    coarse = torch.exp(-distance / 0.24) * (0.25 + 0.25 * normal)
    # The narrow side permits only about 5 mm of error. Give a clear gradient
    # several centimetres out, before contact with the rim can block insertion.
    # Along-axis progress matters most when the cylinder fits in the opening.
    width = _geometry_like((0.022, 0.045), tip)
    miss = torch.linalg.vector_norm(offset / width, dim=1)
    aligned = torch.exp(-miss - axial.abs() / 0.12) * normal
    fine = torch.exp(-distance / 0.065) * normal * fit
    return coarse + exposed * (0.30 * aligned + 0.20 * fine)


class best_progress(ManagerTermBase):
    """Pay only increases above the episode's previous best, in units per episode.

    Initialize with the first observation so a saved pose earns no immediate pickup reward.
    Holding still, dipping below the best and re-grasping cannot earn the same progress again.
    """

    _measures = {
        "reach": rim_alignment,
        "reach_coarse": hang_reach,
        "grasp": std.object_held,
        "lifted": clamped_lift,
    }

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._best = torch.zeros(env.num_envs, device=env.device)
        self._first = torch.ones_like(self._best, dtype=torch.bool)
        self.current = torch.zeros_like(self._best)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._first[ids] = True
        self._best[ids] = 0.0
        self.current[ids] = 0.0

    def __call__(self, env, measure: str, parameters: dict):
        value = _finite(self._measures[measure](env, **parameters))
        # The lift runs before carry and entry. Both need the current clamp and clearance,
        # even when the reward for reaching that height has already been paid.
        self.current.copy_(value)
        gain = (value - self._best).clamp_min(0.0)
        self._best[:] = torch.maximum(self._best, value)
        reward = torch.where(self._first | env.reset_terminated, 0.0, gain)
        self._first.fill_(False)
        return reward / env.step_dt


class discovery_tree_motion(std.free_body_path):
    """Charge every push with diminishing marginal cost, up to a fixed amount per episode.

    For cumulative path L and initial slope k the charge is C * (1 - exp(-k * L / C)).
    The teacher can recover from a lean or slide without resetting the episode.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._remaining = torch.ones(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._remaining[slice(None) if env_ids is None else env_ids] = 1.0

    def __call__(self, env, asset_name: str, max_cost: float, angular_weight: float = 0.1):
        path = super().__call__(env, asset_name, angular_weight) * env.step_dt
        scale = max_cost / abs(self.cfg.weight)
        used = self._remaining * -torch.expm1(-path / scale)
        self._remaining -= used
        return used * (scale / env.step_dt)


class thread_discovery(ManagerTermBase):
    """Retain entry and depth credit only while the handle stays on the branch.

    Remember the tip from just outside the handle. Both that point and the live tip must pass the
    plane so moving the tree onto a stationary mug cannot earn entry or additional depth.
    A few steps of grace allow a gripper contact to break during the attempt.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._tip = torch.zeros(env.num_envs, 3, device=env.device)
        self.live_tip = torch.zeros_like(self._tip)
        self.direction = torch.zeros_like(self._tip)
        self._recent = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._armed = torch.zeros_like(self._recent, dtype=torch.bool)
        self._depth = torch.zeros(env.num_envs, device=env.device)
        self.depth_m = torch.zeros_like(self._depth)
        self.support = torch.zeros_like(self._depth)
        self._paid = torch.zeros_like(self._depth)
        # Reuse the original placement-relative test as a measurement, outside the termination manager.
        self._limit = tree_moved(cfg, env) if getattr(cfg, "params", {}).get("tree_limits") else None
        self.inserted = torch.zeros_like(self._armed)
        self.engaged = torch.zeros_like(self._armed)  # unbroken thread since a valid entry
        # Retain these samples across auto-reset for the policy probe.
        self.tree_outside = torch.zeros_like(self._armed)
        self.tree_leaned = torch.zeros_like(self._armed)
        self.tree_slid = torch.zeros_like(self._armed)
        self.entered_now = torch.zeros_like(self._armed)
        self.threaded_now = torch.zeros_like(self._armed)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._recent[ids] = 0
        self._armed[ids] = False
        self._depth[ids] = 0.0
        self.depth_m[ids] = 0.0
        self.support[ids] = 0.0
        self._paid[ids] = 0.0
        if self._limit is not None:
            self._limit.reset(ids)
        self.inserted[ids] = False
        self.engaged[ids] = False

    def __call__(
        self,
        env,
        branch_base_env,
        branch_axis_env,
        s_range,
        entry_reward: float,
        depth_reward: float,
        depth_m: float,
        tree_limits: dict | None = None,
        shift_from_placement: bool = True,
        entry_ramp_m: float = 0.0,
    ):
        tm = env.termination_manager
        if tree_limits is not None:
            origin = self._limit._p0 if shift_from_placement else None
            leaned, slid = tree_limit_flags(env, **tree_limits, placement_xy=origin)
            self.tree_leaned.copy_(leaned)
            self.tree_slid.copy_(slid)
            self.tree_outside[:] = leaned | slid
        elif "tree_toppled" in tm.active_terms:
            self.tree_outside[:] = tm.get_term("tree_toppled")
        threaded, station, direction, tip = handle_crossing(env, branch_base_env, branch_axis_env, s_range)
        self.live_tip.copy_(tip)
        self.direction.copy_(direction)
        self.threaded_now[:] = threaded
        held = env.reward_manager.get_term_cfg("lifted").func.current >= 1.0
        self._recent[:] = torch.where(held, 4, (self._recent - 1).clamp_min(0))
        # Require the mug to approach from the free end. Reject grazing intersections.
        dy = direction[:, 1]
        outside = held & (dy.abs() > 0.45) & (station > s_range[1] + 0.001)
        # After withdrawing, require another approach from outside before a new hang can count.
        self._armed[:] = (outside | (self._armed & (~self.engaged | threaded))) & (self._recent > 0)
        self._tip[:] = torch.where(outside[:, None], tip, self._tip)
        obj = env.scene["object"].data
        old_tip_y = quat_apply_inverse(obj.root_quat_w.torch, self._tip - obj.root_pos_w.torch)[:, 1]
        depth = torch.minimum(s_range[1] - station, old_tip_y / torch.where(dy.abs() > 0.45, dy, 1.0))
        valid = self._armed & threaded & (dy.abs() > 0.45) & (depth > 0.0)
        # Keep failed attempts in the probe's statistics, even on the terminal sample.
        failed = env.reset_terminated
        attempt = valid & ~self.inserted & (~failed | self.tree_outside)
        for name in ("robot_abnormal", "physics_diverged", "command_fault"):
            if name in tm.active_terms:
                attempt &= ~tm.get_term(name)
        self.entered_now[:] = attempt
        valid &= ~failed
        self.engaged[:] = (self.engaged | valid) & threaded & ~failed
        # The attempt metric stays latched even if withdrawal costs all insertion credit.
        self.inserted |= valid
        fraction = torch.where(valid, (depth / depth_m).clamp(0.0, 1.0), 0.0)
        self._depth[:] = torch.where(self.engaged, torch.maximum(self._depth, fraction), 0.0)
        self.depth_m[:] = torch.minimum(self._depth * depth_m, (s_range[1] - station).clamp_min(0.0))
        # A sub-millimetre graze used to alternate +30 and -30 as the handle
        # bounced across the plane. Ramp that credit over real penetration.
        self.support[:] = (self._depth * (depth_m / entry_ramp_m)).clamp_max(1.0) if entry_ramp_m else self.engaged
        current = entry_reward * self.support + depth_reward * self._depth
        # An entry during a bump can still earn credit when the tree recovers.
        # Withdrawal still cancels credit, even if the tree remains displaced.
        current = torch.where(self.tree_outside, torch.minimum(current, self._paid), current)
        delta = current - self._paid
        self._paid.copy_(current)
        return delta / env.step_dt


def _loop_centre(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The centre of the mug's handle loop in the env frame."""
    obj = env.scene["object"]
    p = obj.data.root_pos_w.torch - env.scene.env_origins
    offset = _geometry_like(_LOOP_CENTER_B, p).expand_as(p)
    return p + quat_apply(obj.data.root_quat_w.torch, offset)


class retained_carry(ManagerTermBase):
    """Score the change in supported progress and charge for excess handle travel.

    The approach follows the live tip. A direct move toward it is free. A closed
    loop gives up its approach gains and costs the length of the loop. A valid
    threading takes over support from the fingers so opening the hand is free.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._credit = torch.zeros(env.num_envs, device=env.device)
        self._first = torch.ones_like(self._credit, dtype=torch.bool)
        self._carrying = torch.zeros_like(self._first)
        self._loop = torch.zeros(env.num_envs, 3, device=env.device)
        self._closest = torch.full_like(self._credit, torch.inf)
        self._path = torch.zeros_like(self._credit)
        self._retreated = torch.zeros_like(self._first)
        self._dropped = torch.zeros_like(self._first)
        self._finished = torch.zeros(env.num_envs, 6, device=env.device)
        self.alignment = torch.zeros_like(self._credit)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # Last finished episode per world. Drop, retreat, distance and path are conditional on lifting.
        lifted = torch.isfinite(self._closest[ids])
        self._finished[ids] = torch.stack(
            (
                ~self._first[ids],
                lifted,
                self._dropped[ids],
                self._retreated[ids],
                self._path[ids],
                torch.where(lifted, self._closest[ids], 0.0),
            ),
            dim=1,
        )
        seen, lifts, drops, retreats, travel, closest = self._finished.sum(dim=0).tolist()
        log = self._env.extras.setdefault("log", {})
        log["Metrics/lift_rate"] = lifts / max(seen, 1)
        log["Metrics/drop_after_lift"] = drops / max(lifts, 1)
        log["Metrics/retreat_10cm_after_lift"] = retreats / max(lifts, 1)
        log["Metrics/handle_travel_m"] = travel / max(lifts, 1)
        log["Metrics/closest_tip_m"] = closest / max(lifts, 1)
        self.alignment[ids] = 0.0
        self._first[ids] = True
        self._carrying[ids] = False
        self._credit[ids] = 0.0
        self._closest[ids] = torch.inf
        self._path[ids] = 0.0
        self._retreated[ids] = False
        self._dropped[ids] = False

    def __call__(self, env, branch_radius: float, lift_reward: float, alignment_reward: float, detour_cost: float):
        entry = env.reward_manager.get_term_cfg("progress").func
        lift = env.reward_manager.get_term_cfg("lifted").func.current
        mug = env.scene["object"].data
        tip = quat_apply_inverse(mug.root_quat_w.torch, entry.live_tip - mug.root_pos_w.torch)
        alignment = _finite(tip_alignment(tip, entry.direction, branch_radius))
        self.alignment.copy_(alignment)
        credit = lift * (lift_reward + alignment_reward * alignment)
        # Bridge brief force-sensor gaps without scoring any movement in free flight.
        grace = self._carrying & (lift == 0) & (entry._recent > 0) & ~env.reset_time_outs
        credit = torch.where(grace, self._credit, credit)
        # A grazing intersection gives only partial support. Releasing a
        # threaded mug cannot reduce its score while the branch still supports it.
        supported = torch.lerp(credit, torch.full_like(credit, lift_reward + alignment_reward), entry.support)
        credit = torch.where(entry.engaged, torch.maximum(supported, self._credit), credit)
        # Pushing the tree over cannot improve the carry score. A brief excursion
        # alone does not wipe out the previously earned approach credit.
        credit = torch.where(entry.tree_outside, torch.minimum(credit, self._credit), credit)
        credit = torch.where(env.reset_terminated, 0.0, credit)
        gain = torch.where(self._first, 0.0, credit - self._credit)

        loop = _loop_centre(env)
        end = entry.live_tip - env.scene.env_origins
        distance = torch.linalg.vector_norm(loop - end, dim=1)
        # Measure both distances against the same live endpoint. Tree motion is
        # already charged separately. Never count an episode reset as travel.
        carrying = (lift > 0) & ~entry.engaged & ~env.reset_terminated
        moving = self._carrying & carrying
        travel = torch.linalg.vector_norm(loop - self._loop, dim=1)
        closer = torch.linalg.vector_norm(self._loop - end, dim=1) - distance
        detour = torch.where(moving, (travel - closer).clamp_min(0.0), 0.0)
        self._loop[:] = torch.where(grace[:, None], self._loop, loop)
        self._carrying[:] = carrying | (grace & ~entry.engaged)
        self._credit.copy_(credit)
        self._first.fill_(False)

        self._closest[:] = torch.where(carrying & (lift >= 1), torch.minimum(self._closest, distance), self._closest)
        lifted = torch.isfinite(self._closest)
        # Faults clear engagement even when the mug is still hanging. Only
        # classify loss of support on a live sample, as in the policy probe.
        self._dropped |= lifted & ~entry.engaged & ~grace & (lift == 0) & ~env.reset_terminated
        self._retreated |= carrying & (distance > self._closest + 0.10)
        self._path += torch.where(moving & lifted, travel, 0.0)
        return _finite(gain - detour_cost * detour) / env.step_dt


class insertion_progress(ManagerTermBase):
    """Reward a better fit, a deeper clean entry and releasing a supported mug once per episode.

    A rejected attempt still teaches how to line up. The separate retained terms
    continue to charge for withdrawing, losing support and pushing the tree.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._best = torch.zeros(env.num_envs, 3, device=env.device)
        self._finished = torch.zeros_like(self._best)
        self._release_remaining = torch.ones(env.num_envs, device=env.device)
        self._seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._started = torch.zeros_like(self._seen)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._finished[ids] = self._best[ids]
        self._best[ids] = 0.0
        self._release_remaining[ids] = 1.0
        self._seen[ids] = self._started[ids]
        self._started[ids] = False
        count = self._seen.sum().clamp_min(1)
        _, depth, release = self._finished.unbind(dim=1)
        log = self._env.extras.setdefault("log", {})
        log["Metrics/deep_entry"] = float((depth >= 1.0).sum() / count)
        log["Metrics/released_on_branch"] = float((release >= 1.0).sum() / count)

    def __call__(
        self,
        env,
        sensor_name: str,
        threshold: float,
        depth_m: float,
        weights: tuple[float, float, float],
        opening_reward: float = 0.0,
    ):
        entry = env.reward_manager.get_term_cfg("progress").func
        carry = env.reward_manager.get_term_cfg("carry_insert").func
        lifted = env.reward_manager.get_term_cfg("lifted").func.current >= 1
        # Credit only new alignment near the tip and new depth from the mug's
        # own motion. An already seated handle need not move back out to align.
        aligned = ((carry.alignment - 0.40) / 0.60).clamp(0.0, 1.0)
        fit = torch.maximum(aligned * lifted, entry.support)
        seated = (entry.depth_m / depth_m).clamp_max(1.0)

        # The gripper has a wide neutral band. Inside it, give a little feedback
        # for approaching the opening threshold, only with the handle seated.
        # Most of the points require the latch to open and both pads to let go.
        grip = env.action_manager.get_term("gripper_action")
        released = (_pad_force_mags(env, sensor_name) < threshold).all(dim=1)
        if grip.cfg.binary:
            opening = max(grip.cfg.binary_latch, 1e-6)
            intent = (0.5 + 0.5 * grip.raw_actions.mean(dim=1) / opening).clamp(0.0, 1.0)
            opened = ~grip._closed[:, 0]
            release = torch.where(opened, 0.5 + 0.5 * released, 0.25 * intent)
        else:
            release = released.float()
        values = torch.stack((fit, seated, seated * release), dim=1)
        valid = ~entry.tree_outside & ~env.reset_terminated
        gain = torch.where(valid[:, None], (values - self._best).clamp_min(0.0), 0.0)
        self._best += gain
        self._started.fill_(True)
        reward = (gain * _geometry_like(weights, gain)).sum(dim=1)
        if opening_reward and grip.cfg.binary:
            # The first noisy maximum can mask every subsequent improvement in the mean.
            # Score each request while fully seated, with a finite allowance per episode.
            # Spending depends on seating alone, so repeated small requests cannot extend it.
            ready = valid & entry.engaged & (seated >= 1.0)
            cleared = opened & released
            share = torch.where(cleared, 1.0, env.step_dt / 0.6)
            spent = torch.where(ready, self._release_remaining * share, 0.0)
            self._release_remaining -= spent
            # Leave a gap between a near-threshold request, an opened latch and free pads.
            # The policy still supplies every action and can release at any time.
            request = grip.raw_actions.mean(dim=1) / opening
            signal = torch.where(opened, 0.8 + 0.2 * released, 0.65 * torch.sigmoid(4 * request - 1))
            reward += opening_reward * spent * signal
        return reward / env.step_dt


def approach_overspeed(
    point_prev: torch.Tensor,
    point_now: torch.Tensor,
    branch_base: torch.Tensor,
    branch_axis: torch.Tensor,
    s_range: tuple[float, float],
    floor: float,
    time_to_branch: float,
    step_dt: float,
    cap: float = 2.0,
) -> torch.Tensor:
    """Speed of a point over one control step above what its distance to a branch allows [m/s].

    The speed is the distance between the point's two positions over ``step_dt``. The allowed speed is ``floor`` plus
    the point's distance to the branch axis segment (``s_range`` along ``branch_axis`` from ``branch_base``) at the end
    of the step over ``time_to_branch``: a point that keeps to it never closes on the branch faster than it could
    cover the remaining distance in ``time_to_branch``, so it arrives at ``floor``; far from the branch the allowance
    exceeds any speed of the arm. The excess is counted up to ``cap``."""
    speed = torch.linalg.vector_norm(point_now - point_prev, dim=-1) / step_dt
    along = ((point_now - branch_base) * branch_axis).sum(dim=-1).clamp(s_range[0], s_range[1])
    distance = torch.linalg.vector_norm(point_now - (branch_base + along.unsqueeze(-1) * branch_axis), dim=-1)
    return (speed - (floor + distance / time_to_branch)).clamp(min=0.0, max=cap)


class loop_approach_overspeed(ManagerTermBase):
    """:func:`approach_overspeed` of the handle loop's centre while the mug is held and for ``release_window_s`` after
    the hand lets go. Summed over an episode by the reward manager it is the distance the loop travelled faster than
    its distance to the branch allowed, so with a negative weight a mug carried onto the branch at the speed of the
    carry is charged for the stretch it did not slow down on, and a carry elsewhere, however fast, is not. The window
    after the release charges a mug let go at speed like one carried on at that speed, so letting go early saves
    nothing; a mug set down on the branch and then let go is at rest in it. Read from the loop's positions, like
    :class:`~isaaclab_tasks.contrib.trossen_mug_lift.standard_rewards.free_body_path`. The first step of an episode
    is not charged: it starts from the pose the reset wrote. Without ``sensor_name`` the term is not gated on the
    grasp."""

    _NEVER_HELD = 1 << 20

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._p = _loop_centre(env).clone()
        self._steps_since_held = torch.full((env.num_envs,), self._NEVER_HELD, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._p[env_ids] = _loop_centre(self._env)[env_ids]
        self._steps_since_held[env_ids] = self._NEVER_HELD

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        floor: float,
        time_to_branch: float,
        branch_base_env,
        branch_axis_env,
        s_range=_S_RANGE,
        sensor_name: str | None = None,
        threshold: float = 0.01,
        gate: str = "clamp",
        release_window_s: float = 0.0,
        cap: float = 2.0,
    ) -> torch.Tensor:
        loop = _loop_centre(env)
        b0, ax = branch_frame(env, branch_base_env, branch_axis_env, loop)
        over = approach_overspeed(self._p, loop, b0, ax, s_range, floor, time_to_branch, env.step_dt, cap)
        self._p[:] = loop
        over = over * (env.episode_length_buf > 1).float()
        if sensor_name is not None:
            held = std.object_held(env, sensor_name, threshold, gate) > 0.5
            self._steps_since_held = torch.where(held, 0, self._steps_since_held + 1).clamp(max=self._NEVER_HELD)
            # whole control steps, so the window does not hinge on a float product at its edge
            over = over * (self._steps_since_held <= round(release_window_s / env.step_dt)).float()
        return _finite(over)


def hang_released_on_branch(
    env, sensor_name: str, threshold: float, gate: str, branch_base_env, branch_axis_env, s_range=_S_RANGE
) -> torch.Tensor:
    """1 while the branch threads the handle and the pads do not clamp the mug: the mug has been let go onto the
    branch. It covers the steps between opening the hand and the hang itself, when a pad may still rest on the mug
    or the mug still swings and neither the held terms nor :class:`hung_released` pay."""
    held = std.object_held(env, sensor_name, threshold, gate)
    return _finite(_threaded(env, branch_base_env, branch_axis_env, s_range) * (1.0 - held))


def _loop_kernel(env, std_m: float, branch_base_env, branch_axis_env, s_range=_S_RANGE) -> torch.Tensor:
    """1 - tanh(d / std) of the handle-loop centre to the branch axis segment, times how face-on the loop meets the
    branch (|branch axis . loop normal|): a loop beside the branch earns nothing."""
    obj = env.scene["object"]
    p = obj.data.root_pos_w.torch - env.scene.env_origins
    q = obj.data.root_quat_w.torch
    loop = p + quat_apply(q, _geometry_like(_LOOP_CENTER_B, p).expand_as(p))
    b0, ax = branch_frame(env, branch_base_env, branch_axis_env, p)
    t = ((loop - b0) * ax).sum(dim=-1).clamp(s_range[0], s_range[1])
    d = torch.linalg.vector_norm(loop - (b0 + t.unsqueeze(-1) * ax), dim=-1)
    normal = quat_apply(q, _geometry_like((0.0, 1.0, 0.0), p).expand_as(p))
    face_on = (normal * ax).sum(dim=-1).abs()
    return (1.0 - torch.tanh(d / std_m)) * face_on


class hang_progress_potential(ManagerTermBase):
    """Potential-based shaping of the approach to the branch and the threading: Phi = w_pre * loop kernel (while the
    mug is held or threaded) + w_thread * threaded, and each step pays gamma * Phi - Phi_prev, divided by the step
    time so the weights are return per unit of potential. With ``boundary_safe``, the first step initializes the
    potential without payment and a failed episode ends at zero potential."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._phi_prev = torch.zeros(env.num_envs, device=env.device)
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._phi_prev[env_ids] = 0.0
        self._fresh[env_ids] = True

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std_m: float,
        w_pre: float,
        w_thread: float,
        gamma: float,
        sensor_name: str,
        threshold: float,
        gate: str,
        branch_base_env,
        branch_axis_env,
        s_range=_S_RANGE,
        boundary_safe: bool = False,
    ) -> torch.Tensor:
        threaded = _threaded(env, branch_base_env, branch_axis_env, s_range)
        held = std.object_held(env, sensor_name, threshold, gate)
        engaged = torch.maximum(held, threaded)
        phi = _finite(
            w_pre * engaged * _loop_kernel(env, std_m, branch_base_env, branch_axis_env, s_range) + w_thread * threaded
        )
        if boundary_safe:
            # Match outcome guidance. Do not pay for a recorded start or for the
            # potential left on a true failure. Time limits still bootstrap.
            phi = torch.where(env.reset_terminated, 0.0, phi)
            shaped = torch.where(self._fresh, 0.0, gamma * phi - self._phi_prev) / env.step_dt
            self._fresh[:] = False
        else:
            shaped = (gamma * phi - self._phi_prev) / env.step_dt
        self._phi_prev[:] = phi
        return shaped


class hung_released(ManagerTermBase):
    """1 while the mug hangs: the branch threads the handle, no pad touches the mug, the mug is at rest and rests on
    the tree, and the tree stands upright. Held for ``hold_steps`` consecutive steps it latches a success, logged per
    finished episode as Metrics/hang_success. The current step is available as ``_holds``.
    ``_stable`` requires the full hold window now. With ``home_cfg``, ``_home_stable`` also requires
    the arm to have remained home throughout that same window. With ``require_entry`` the income
    requires a fresh insertion and a full hold. Metrics use the final hold separately for each start source."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._count = torch.zeros(env.num_envs, device=env.device)
        self._succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._stable = torch.zeros_like(self._succeeded)
        self._home_stable = torch.zeros_like(self._succeeded)
        self._home_count = torch.zeros_like(self._count)
        self.home_distance = torch.zeros_like(self._count)
        self._holds = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        if cfg.params.get("require_entry"):
            # Reset events replace _held_started before reward terms reset. Capture the source and
            # outcomes on the reward step, then keep one finished episode per world for reporting.
            self._episode = torch.zeros(env.num_envs, 10, dtype=torch.bool, device=env.device)
            self.finished = torch.zeros_like(self._episode)
            self._split_limits = False

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        log = self._env.extras.setdefault("log", {})
        if self.cfg.params.get("require_entry"):
            self.finished[env_ids] = self._episode[env_ids]
            self._episode[env_ids] = False
            seen, practice = self.finished[:, :2].unbind(dim=1)
            groups = torch.stack((seen & ~practice, seen & practice)).float()
            rates = (groups @ self.finished[:, 2:].float()) / groups.sum(dim=1, keepdim=True).clamp_min(1)
            names = (
                "thread_attempt",
                "thread_then_topple",  # historical combined flag for existing dashboards
                "hang_success",
                "hung_and_home",
                "tree_limit_exceeded",
                "tree_recovered",
                "tilt_limit_after_entry",
                "slide_limit_after_entry",
            )
            for prefix, values in zip(("", "practice_"), rates.tolist(), strict=True):
                for name, value in zip(names, values, strict=True):
                    if name in ("tilt_limit_after_entry", "slide_limit_after_entry") and not self._split_limits:
                        continue
                    log[f"Metrics/{prefix}{name}"] = value
        else:
            log["Metrics/hang_success"] = float(self._succeeded[env_ids].float().mean())
        self._count[env_ids] = 0.0
        self._succeeded[env_ids] = False
        self._stable[env_ids] = False
        self._home_stable[env_ids] = False
        self._home_count[env_ids] = 0.0
        self.home_distance[env_ids] = 0.0
        self._holds[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_name: str,
        tree_sensor_name: str,
        threshold: float,
        max_speed: float,
        max_tree_tilt: float,
        hold_steps: int,
        branch_base_env,
        branch_axis_env,
        s_range=_S_RANGE,
        home_cfg: SceneEntityCfg | None = None,
        home_tol: float = 0.2,
        require_entry: bool = False,
    ) -> torch.Tensor:
        obj = env.scene["object"]
        released = (_pad_force_mags(env, sensor_name) < threshold).all(dim=1)
        calm = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1) < max_speed
        on_tree = (_pad_force_mags(env, tree_sensor_name) > threshold).any(dim=1)
        upright = tree_tilt(env) < max_tree_tilt
        if require_entry:
            progress = env.reward_manager.get_term_cfg("progress").func
            threaded = progress.engaged & ~progress.tree_outside
        else:
            threaded = branch_through_handle(env, branch_base_env, branch_axis_env, s_range)
        hung = threaded & released & calm & on_tree & upright
        self._count = torch.where(hung, self._count + 1.0, torch.zeros_like(self._count))
        self._succeeded |= self._count >= hold_steps
        # Count a success for the curriculum only if the most recent full hold window
        # survives through the episode's last step. Keep the original latch for one-off payments.
        self._stable = (self._count >= hold_steps) & ~env.reset_terminated
        if home_cfg is not None:
            robot = env.scene[home_cfg.name]
            pos = robot.data.joint_pos.torch[:, home_cfg.joint_ids]
            home = robot.data.default_joint_pos.torch[:, home_cfg.joint_ids]
            self.home_distance[:] = torch.linalg.vector_norm(pos - home, dim=-1)
            at_home = self.home_distance < home_tol
            self._home_count = torch.where(hung & at_home, self._home_count + 1.0, 0.0)
            self._home_stable = self._stable & (self._home_count >= hold_steps)
        if require_entry:
            self._episode[:, 0] = True
            self._episode[:, 1] = getattr(env, "_held_started", False)
            attempted = progress.inserted | progress.entered_now
            self._episode[:, 2] = attempted
            self._episode[:, 3] |= attempted & progress.tree_outside
            self._episode[:, 4] = self._stable
            self._episode[:, 5] = self._home_stable
            self._episode[:, 6] |= progress.tree_outside
            self._episode[:, 7] = self._episode[:, 6] & ~progress.tree_outside & ~env.reset_terminated
            self._split_limits = progress._limit is not None
            if self._split_limits:
                self._episode[:, 8] |= attempted & progress.tree_leaned
                self._episode[:, 9] |= attempted & progress.tree_slid
        # In discovery mode both hang and home income start after a full continuous hold.
        self._holds = self._stable if require_entry else hung
        return self._holds.float()


def home_request(env, success_term: str, action_name: str, std: float) -> torch.Tensor:
    """Score the requested arm pose while the mug hangs stably, before braking and actuator lag.

    Many requests produce the same limited move. Give PPO feedback on this step's
    target in joint coordinates, using the actual action scale and reset offset.
    This never writes a command or changes the measured home test.
    """
    stable = env.reward_manager.get_term_cfg(success_term).func._stable
    arm = env.action_manager.get_term(action_name)
    target = arm.raw_actions * arm._scale + arm._offset
    home = arm._asset.data.default_joint_pos.torch[:, arm._joint_ids]
    error_sq = ((target - home) / std).square().sum(dim=1)
    return torch.where(stable & ~env.reset_terminated, _finite(1.0 / (1.0 + error_sq)), 0.0)


class home_progress(ManagerTermBase):
    """Credit new measured reductions in distance after the first stable hang.

    Establish a baseline on that first sample, with no large jump for the
    transition itself. Losing and regaining support cannot reset the best.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._best = torch.full((env.num_envs,), torch.inf, device=env.device)

    def reset(self, env_ids=None):
        self._best[slice(None) if env_ids is None else env_ids] = torch.inf

    def __call__(self, env, success_term: str, d_max: float):
        hang = env.reward_manager.get_term_cfg(success_term).func
        valid = hang._stable & ~env.reset_terminated
        distance = hang.home_distance.clamp_max(d_max)
        gain = torch.where(valid & torch.isfinite(self._best), (self._best - distance).clamp_min(0.0), 0.0)
        self._best[:] = torch.where(valid, torch.minimum(distance, self._best), self._best)
        return gain / (env.step_dt * d_max)


class settle_progress(ManagerTermBase):
    """Give feedback on the first supported release, before waiting a full second.

    Pay for the longest uninterrupted hang so far. Losing contact and rebuilding
    the same streak earns nothing. The second window also requires the arm at home.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._best = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        self._best[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, success_term: str):
        cfg = env.reward_manager.get_term_cfg(success_term)
        counts = torch.stack((cfg.func._count, cfg.func._home_count), dim=1)
        fraction = (counts / cfg.params["hold_steps"]).clamp_max(1.0)
        gain = (fraction - self._best).clamp_min(0.0)
        self._best += gain
        return torch.where(env.reset_terminated, 0.0, gain.sum(dim=1)) / env.step_dt


def reset_held_start(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    pose: dict[str, float],
    fraction: float,
    trajectory: list,
    record_as: str = "_held_started",
    clear_flags: tuple[str, ...] = ("_bank_started",),
    tree_cfg: SceneEntityCfg = SceneEntityCfg("tree"),
    skip_env_ids: tuple[int, ...] = (),
):
    """The hang's near-goal starts (``standard_rewards.reset_held_start``): the recorded states hold for the tree's
    authored pose, so the tree of a selected env goes back to it after its placement randomization."""
    if fraction == 0.0:
        # No trajectory sampling or writes to the robot, mug or tree on policy-only resets.
        if not hasattr(env, record_as):
            setattr(env, record_as, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
        getattr(env, record_as)[env_ids] = False
        return
    std.reset_held_start(
        env,
        env_ids,
        pose,
        fraction,
        trajectory,
        record_as,
        clear_flags,
        restore_assets=(tree_cfg.name,),
        skip_env_ids=skip_env_ids,
    )
