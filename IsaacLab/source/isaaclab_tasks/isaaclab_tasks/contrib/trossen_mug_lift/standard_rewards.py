# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward and termination terms shared by the rig-standard tasks (mug lift, mug on tree, board from rack).

The structure is Isaac Lab's Franka lift (Mittal et al., Orbit, 2023): a tanh reach kernel, a binary lifted term,
goal tracking paid only once the object is lifted (a coarse and a fine kernel), and action-rate and joint-velocity
penalties ramped in by a curriculum. Two additions for this rig and these objects: the goal terms also require an
opposed grasp, so a batted or flung object earns nothing; and the free bodies a task must not disturb (the tree, the
rack) are charged for the path they are pushed along, and end the episode when toppled or shoved from where the
episode placed them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import string_to_callable
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse, quat_inv, quat_mul

from .mdp import SUCCESS_HOLD_STEPS, _finite, _grasp_gate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _spawn_z(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg) -> torch.Tensor:
    """World height of the object's root at its authored spawn."""
    obj = env.scene[object_cfg.name]
    return obj.data.default_root_state.torch[:, 2] + env.scene.env_origins[:, 2]


def object_lifted(
    env: ManagerBasedRLEnv, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """1 while the object's root is at least ``minimal_height`` above its spawn height."""
    obj = env.scene[object_cfg.name]
    return (obj.data.root_pos_w.torch[:, 2] - _spawn_z(env, object_cfg) > minimal_height).float()


def object_held(env: ManagerBasedRLEnv, sensor_name: str, threshold: float = 0.01, gate: str = "clamp") -> torch.Tensor:
    """An opposed grasp scores one. The board's optional quality gate grades that grasp by pad depth."""
    if gate == "grasp_quality":
        # The board's grasp term runs before the pull and carry terms.
        return env.reward_manager.get_term_cfg("grasp").func.quality
    return _grasp_gate(env, sensor_name, threshold, gate).float()


class best_progress(ManagerTermBase):
    """Pay for improvements in a bounded, memoryless measure, in units per episode."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._measure = string_to_callable(cfg.params["source"])
        self._best = torch.full((env.num_envs,), -torch.inf, device=env.device)

    def reset(self, env_ids=None):
        self._best[slice(None) if env_ids is None else env_ids] = -torch.inf

    def __call__(self, env, source: str, parameters: dict):
        value = _finite(self._measure(env, **parameters))
        gain = (value - self._best).clamp_min(0.0)
        pay = torch.isfinite(self._best) & ~env.reset_terminated
        self._best[:] = torch.maximum(self._best, value)
        return torch.where(pay, gain, 0.0) / env.step_dt


def pay_improvements(term, weight: float):
    """Wrap a function term with scalar or tuple parameters. Keep its name in the training logs."""
    term.params = {"source": f"{term.func.__module__}:{term.func.__name__}", "parameters": term.params}
    term.func = best_progress
    term.weight = weight


class held_at_goal(ManagerTermBase):
    """Preserve the grasp reward and track an uninterrupted final hold for the board curriculum."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._count = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self._stable = torch.zeros_like(self._count, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._count[ids] = 0
        self._stable[ids] = False

    def __call__(self, env: ManagerBasedRLEnv, sensor_name: str, threshold: float = 0.01, gate: str = "clamp"):
        held = object_held(env, sensor_name, threshold, gate)
        command = env.command_manager.get_term("object_pose")
        inside = command._compute_success(*command._compute_error())
        self._track(inside & held.bool() & ~env.reset_terminated)
        return held

    def _track(self, valid):
        self._count[:] = torch.where(valid, self._count + 1, 0)
        self._stable[:] = self._count >= SUCCESS_HOLD_STEPS


def object_lifted_held(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    sensor_name: str,
    threshold: float = 0.01,
    gate: str = "clamp",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """1 while the object is lifted and held in an opposed grasp: Isaac Lab lift's lifting term behind the grasp
    gate, so tipping or flicking the object up earns nothing."""
    return object_lifted(env, minimal_height, object_cfg) * object_held(env, sensor_name, threshold, gate)


def object_rise_held(
    env: ManagerBasedRLEnv,
    target_rise: float,
    sensor_name: str,
    threshold: float = 0.01,
    gate: str = "clamp",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Fraction of ``target_rise`` the object has been raised above its spawn while held, clipped to [0, 1]: a dense
    lift-height term that pays from the first millimetre, where the binary lifted term pays nothing until its
    threshold."""
    obj = env.scene[object_cfg.name]
    rise = (obj.data.root_pos_w.torch[:, 2] - _spawn_z(env, object_cfg)) / target_rise
    return _finite(rise.clamp(0.0, 1.0) * object_held(env, sensor_name, threshold, gate))


def object_rise_band_held(
    env: ManagerBasedRLEnv,
    rise_lo: float,
    rise_hi: float,
    sensor_name: str,
    threshold: float = 0.01,
    gate: str = "clamp",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """The pull to a height band, while held: the share of ``rise_lo`` covered by the object's rise above its spawn,
    full inside [rise_lo, rise_hi], and falling off above it at the same rate per metre of ``rise_hi``, to zero at
    twice ``rise_hi``. A rise term that only saturates leaves "higher" free, and the policy parks the object above
    where the task wants it."""
    obj = env.scene[object_cfg.name]
    rise = obj.data.root_pos_w.torch[:, 2] - _spawn_z(env, object_cfg)
    value = (rise / rise_lo).clamp(0.0, 1.0) - ((rise - rise_hi) / rise_hi).clamp(0.0, 1.0)
    return _finite(value.clamp(min=0.0) * object_held(env, sensor_name, threshold, gate))


def object_level_held(
    env: ManagerBasedRLEnv,
    max_tilt: float,
    minimal_height: float,
    sensor_name: str,
    threshold: float = 0.01,
    gate: str = "clamp",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """How level the object is carried: 1 - tilt / max_tilt clamped to [0, 1], with tilt the angle of the object's up
    axis from the vertical, paid while it is lifted and held. An object that pivots in the grasp follows the
    gripper's pitch; this term asks for the pitch that leaves it hanging as it stood."""
    tilt = _tilt(env, object_cfg.name)
    paid = object_lifted_held(env, minimal_height, sensor_name, threshold, gate, object_cfg)
    return _finite(paid * (1.0 - tilt / max_tilt).clamp(0.0, 1.0))


def object_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    sensor_name: str | None = None,
    threshold: float = 0.01,
    gate: str = "clamp",
    object_point_b: tuple[float, float, float] | None = None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    linear: bool = False,
) -> torch.Tensor:
    """Goal tracking of the root or of ``object_point_b`` while lifted and, with a sensor, held.

    Use a tanh kernel by default. The linear option gives equal credit per metre up to ``std``.
    """
    obj = env.scene[object_cfg.name]
    robot = env.scene[robot_cfg.name]
    command = env.command_manager.get_command(command_name)
    goal_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
    point_w = obj.data.root_pos_w.torch
    if object_point_b is not None:
        quat = obj.data.root_quat_w.torch
        point_w = point_w + quat_apply(
            quat, torch.tensor(object_point_b, device=quat.device, dtype=quat.dtype).expand(quat.shape[0], 3)
        )
    distance = torch.linalg.vector_norm(goal_w - point_w, dim=-1)
    paid = object_lifted(env, minimal_height, object_cfg)
    if sensor_name is not None:
        paid = paid * object_held(env, sensor_name, threshold, gate)
    if linear:
        return _finite(paid * (1.0 - distance / std).clamp_min(0.0))
    return _finite(paid * (1.0 - torch.tanh(distance / std)))


def _keypoint_goal_distance(
    env: ManagerBasedRLEnv,
    keypoints: tuple[tuple[float, float, float], ...],
    command_name: str,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Mean distance between the object's body-frame ``keypoints`` and the same keypoints at the goal: the commanded
    position with the object's spawn orientation."""
    obj = env.scene[object_cfg.name]
    robot = env.scene[robot_cfg.name]
    command = env.command_manager.get_command(command_name)
    goal_p, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
    goal_q = obj.data.default_root_state.torch[:, 3:7]
    k = torch.tensor(keypoints, device=goal_p.device, dtype=goal_p.dtype)
    n, m = goal_p.shape[0], k.shape[0]
    kk = k.unsqueeze(0).expand(n, m, 3).reshape(-1, 3)
    now = obj.data.root_pos_w.torch.repeat_interleave(m, 0) + quat_apply(
        obj.data.root_quat_w.torch.repeat_interleave(m, 0), kk
    )
    goal = goal_p.repeat_interleave(m, 0) + quat_apply(goal_q.repeat_interleave(m, 0), kk)
    return torch.linalg.vector_norm(now - goal, dim=-1).reshape(n, m).mean(dim=1)


def object_keypoint_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    keypoints: tuple[tuple[float, float, float], ...],
    minimal_height: float | None,
    command_name: str,
    sensor_name: str | None = None,
    threshold: float = 0.01,
    gate: str = "clamp",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Goal tracking on keypoints (Factory, Narang et al. 2022; IndustReal, Tang et al. 2023): 1 - tanh(d / std) of
    the mean distance between the object's body-frame ``keypoints`` and the same keypoints at the goal, the commanded
    position with the object's spawn orientation. A position-only kernel scores an object pivoted in the grip as
    arrived when its root is; the keypoints do not. Paid while held (with a sensor) and, with a ``minimal_height``,
    lifted; without one it pays from the seated object on, as Factory's keypoint kernels do."""
    distance = _keypoint_goal_distance(env, keypoints, command_name, object_cfg, robot_cfg)
    paid = torch.ones_like(distance) if minimal_height is None else object_lifted(env, minimal_height, object_cfg)
    if sensor_name is not None:
        paid = paid * object_held(env, sensor_name, threshold, gate)
    return _finite(paid * (1.0 - torch.tanh(distance / std)))


def object_keypoint_progress_held(
    env: ManagerBasedRLEnv,
    start_distance: float,
    keypoints: tuple[tuple[float, float, float], ...],
    command_name: str,
    sensor_name: str,
    threshold: float = 0.01,
    gate: str = "clamp",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The share of the way to the goal covered, on keypoints, while held: 1 - d / start_distance clamped to [0, 1],
    with d the mean keypoint distance to the goal pose and ``start_distance`` its value at the spawn. Linear in the
    distance, so every centimetre toward the goal pays the same from the first one; a rotation about the grip moves the
    keypoints away from the goal's and pays nothing, where a root-height term pays for it."""
    distance = _keypoint_goal_distance(env, keypoints, command_name, object_cfg, robot_cfg)
    held = object_held(env, sensor_name, threshold, gate)
    return _finite(held * (1.0 - distance / start_distance).clamp(0.0, 1.0))


def _tilt(env: ManagerBasedRLEnv, asset_name: str) -> torch.Tensor:
    """Angle of the body's z axis from world up [rad]."""
    q = env.scene[asset_name].data.root_quat_w.torch
    up = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=q.device, dtype=q.dtype).expand(q.shape[0], 3))
    return torch.acos(up[:, 2].clamp(-1.0, 1.0))


def _turn_angle(q_a: torch.Tensor, q_b: torch.Tensor) -> torch.Tensor:
    """Angle [rad] of the rotation between two unit quaternions, from their difference: ``|q_a - q_b| = 2 sin(angle /
    4)`` with the signs aligned. Exact for the small turns of one control step, where the arccosine of the dot product
    loses the angle to rounding; independent of the component order."""
    sign = torch.where((q_a * q_b).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    return 4.0 * torch.asin((torch.linalg.vector_norm(q_a - sign * q_b, dim=-1) / 2.0).clamp(max=1.0))


class free_body_path(ManagerTermBase):
    """Rate at which a free body the task must leave alone is moved: the distance its origin travelled over the last
    control step plus ``angular_weight`` of the angle it turned [m, rad], per second. Summed over an episode by the
    reward manager it is the length of the path the body was pushed along, so with a negative weight it charges every
    push when it happens and gives nothing back for leaving the body displaced. Read from the body's poses, not its
    velocity: a body that rattles in its contacts without going anywhere is not charged for the rattle's speed. (A
    potential on the displacement with the agent's own discount telescopes to nothing and deters no push.)"""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset = env.scene[cfg.params["asset_name"]]
        self._p = asset.data.root_pos_w.torch.clone()
        self._q = asset.data.root_quat_w.torch.clone()

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        asset = self._env.scene[self.cfg.params["asset_name"]]
        self._p[env_ids] = asset.data.root_pos_w.torch[env_ids]
        self._q[env_ids] = asset.data.root_quat_w.torch[env_ids]

    def __call__(self, env: ManagerBasedRLEnv, asset_name: str, angular_weight: float = 0.1) -> torch.Tensor:
        asset = env.scene[asset_name]
        p, q = asset.data.root_pos_w.torch, asset.data.root_quat_w.torch
        moved = torch.linalg.vector_norm(p - self._p, dim=-1) + angular_weight * _turn_angle(q, self._q)
        self._p[:] = p
        self._q[:] = q
        return _finite(moved) / env.step_dt


class held_object_slip(ManagerTermBase):
    """Rate at which the object moves in the hand while the grasp holds it: the angle it turned in the frame of the
    holding link over the last control step plus the distance its origin travelled there over ``length_scale``
    [rad, m], per second, on the steps the opposed grasp holds at both ends. Summed over an episode by the reward
    manager it is the length of the path the object slipped along in the grasp, so with a negative weight it charges
    a grasp used as a pivot (the object levered round in the pads against whatever it is pressed on) by the angle
    levered, and leaves a carry, however fast, uncharged. The force such a pivot takes does not depend on the weight
    of what it is levered against, so the charge is the same on a body too heavy to be moved by it. Read from poses,
    like :class:`free_body_path`."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._p = torch.zeros(env.num_envs, 3, device=env.device)
        self._q = torch.zeros(env.num_envs, 4, device=env.device)
        self._was_held = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._was_held[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_name: str,
        threshold: float,
        gate: str,
        body_cfg: SceneEntityCfg,
        length_scale: float,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        obj = env.scene[object_cfg.name]
        robot = env.scene[body_cfg.name]
        body = body_cfg.body_ids[0]
        b_p, b_q = robot.data.body_pos_w.torch[:, body], robot.data.body_quat_w.torch[:, body]
        p = quat_apply_inverse(b_q, obj.data.root_pos_w.torch - b_p)
        q = quat_mul(quat_inv(b_q), obj.data.root_quat_w.torch)
        held = object_held(env, sensor_name, threshold, gate) > 0.5
        slipped = _turn_angle(q, self._q) + torch.linalg.vector_norm(p - self._p, dim=-1) / length_scale
        rate = torch.where(held & self._was_held, _finite(slipped), torch.zeros_like(slipped)) / env.step_dt
        self._p[:] = p
        self._q[:] = q
        self._was_held[:] = held
        return rate


class free_body_moved(ManagerTermBase):
    """Termination: the free body tipped past ``max_tilt`` [rad] or slid ``max_shift`` [m] from where this episode
    placed it. A limit on what the arm did to the body, the same for every spot a placement randomization draws
    (``free_body_toppled`` measures the slide from the authored spot)."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._asset_name = cfg.params["asset_name"]
        self._p0 = env.scene[self._asset_name].data.root_pos_w.torch[:, :2].clone()

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._p0[env_ids] = self._env.scene[self._asset_name].data.root_pos_w.torch[env_ids, :2]

    def __call__(self, env: ManagerBasedRLEnv, asset_name: str, max_tilt: float, max_shift: float) -> torch.Tensor:
        shift = torch.linalg.vector_norm(env.scene[asset_name].data.root_pos_w.torch[:, :2] - self._p0, dim=-1)
        return (_tilt(env, asset_name) > max_tilt) | (shift > max_shift)


def reset_rigid_placement(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    anchor: str,
    riders: tuple[str, ...],
    shift_m: float,
    yaw_rad: float,
    skip_started: tuple[str, ...] = (),
):
    """Placement error of a free body and of the bodies standing in it (a rack and the board in its slot): the anchor
    goes to its authored pose moved by up to ``shift_m`` along each table axis and turned by up to ``yaw_rad`` about
    the vertical, drawn per env, and every rider takes the same rigid move about the anchor's authored origin, so the
    riders keep their seat. Runs after the start events; the envs whose start record in ``skip_started`` is set (a
    recorded mid-task state, which holds for the authored placement only) are left where those events put them."""
    keep = torch.ones_like(env_ids, dtype=torch.bool)
    for name in skip_started:
        flags = getattr(env, name, None)
        if flags is not None:
            keep &= ~flags[env_ids]
    ids = env_ids[keep]
    if ids.numel() == 0:
        return
    dev = env.device
    dxy = (torch.rand(ids.shape[0], 2, device=dev) * 2.0 - 1.0) * shift_m
    turn = (torch.rand(ids.shape[0], device=dev) * 2.0 - 1.0) * yaw_rad
    zero = torch.zeros_like(turn)
    q_turn = torch.stack([zero, zero, torch.sin(turn / 2.0), torch.cos(turn / 2.0)], dim=1)
    body = env.scene[anchor]
    a_p = body.data.default_root_state.torch[ids, :3].clone()
    a_q = body.data.default_root_state.torch[ids, 3:7]
    new_a = a_p.clone()
    new_a[:, :2] += dxy
    still = torch.zeros(ids.shape[0], 6, device=dev)
    origins = env.scene.env_origins[ids]
    body.write_root_pose_to_sim_index(
        root_pose=torch.cat([new_a + origins, quat_mul(q_turn, a_q)], dim=-1), env_ids=ids
    )
    body.write_root_velocity_to_sim_index(root_velocity=still, env_ids=ids)
    for name in riders:
        rider = env.scene[name]
        r_p = rider.data.default_root_state.torch[ids, :3]
        r_q = rider.data.default_root_state.torch[ids, 3:7]
        new_r = new_a + quat_apply(q_turn, r_p - a_p)
        rider.write_root_pose_to_sim_index(
            root_pose=torch.cat([new_r + origins, quat_mul(q_turn, r_q)], dim=-1), env_ids=ids
        )
        rider.write_root_velocity_to_sim_index(root_velocity=still, env_ids=ids)


class success_bonus(ManagerTermBase):
    """A one-off payment on the step the reward term ``success_term`` latches its success (``_succeeded``): the weight
    is the return it adds (the term pays 1 / step time on that step, which the reward manager multiplies back in).
    The income a success earns per second makes an early success worth more than a late one; this bonus is the same
    whenever the success comes, so raising it against that income weighs succeeding at all over succeeding sooner.
    The term must come after ``success_term`` in the reward config, whose latch it reads the same step."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._paid[env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv, success_term: str) -> torch.Tensor:
        latched = env.reward_manager.get_term_cfg(success_term).func._succeeded
        newly = latched & ~self._paid
        self._paid |= latched
        return newly.float() / env.step_dt


def arm_action_anchor(env: ManagerBasedRLEnv, action_name: str = "arm_action") -> torch.Tensor:
    """Observation: the joint targets a zero arm action commands this episode, relative to the default pose, in action
    units. The start events anchor the arm's targets at each episode's start pose, so that a zero action holds it;
    seen by the policy, the anchor makes an action mean the same joint target from every start, and a skill learned
    from one start state carries to the episodes that arrive there from another. From home starts it is zero."""
    term = env.action_manager.get_term(action_name)
    offset = getattr(term, "_offset", None)
    if not torch.is_tensor(offset):
        return torch.zeros(env.num_envs, term.action_dim, device=env.device)
    default = env.scene[term.cfg.asset_name].data.default_joint_pos.torch[:, term._joint_ids]
    return (offset - default) / term._scale


def reset_held_start(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    pose: dict[str, float],
    fraction: float,
    trajectory: list,
    record_as: str = "_held_started",
    clear_flags: tuple[str, ...] = ("_bank_started",),
    restore_assets: tuple[str, ...] = (),
    skip_env_ids: tuple[int, ...] = (),
):
    """Near-goal starts of the reverse curriculum (Florensa et al. 2017): ``fraction`` of the reset envs start from a
    recorded held state (arm, carriages, object) sampled from ``trajectory``, which ``success_gated_start_levels``
    narrows to the levels the policy has mastered. Runs after every other reset event. The states hold for the
    authored placement of the free bodies in ``restore_assets``, so those of a selected env go back to it, and the
    selected envs leave the start records in ``clear_flags`` so the pre-grasp curriculum counts only its own starts.
    ``pose`` names the joints, in the order of the pre-grasp bank's pose. The envs in ``skip_env_ids`` never take a
    recorded start."""
    from .mdp import reset_arm_reverse_curriculum

    if skip_env_ids:
        # these envs always keep the start the other events gave them (the env a development clip records shows the
        # task from its real start); their record reads "not a recorded start"
        keep = torch.ones_like(env_ids, dtype=torch.bool)
        for e in skip_env_ids:
            keep &= env_ids != e
        flags = getattr(env, record_as, None)
        if flags is not None:
            flags[list(skip_env_ids)] = False
        env_ids = env_ids[keep]
        if env_ids.numel() == 0:
            return
    reset_arm_reverse_curriculum(
        env,
        env_ids,
        pose=pose,
        bank_fraction=fraction,
        noise=0.0,
        trajectory=trajectory,
        write_home=False,
        record_as=record_as,
    )
    sel = getattr(env, record_as)[env_ids]
    if not sel.any():
        return
    ids = env_ids[sel]
    for name in clear_flags:
        flags = getattr(env, name, None)
        if flags is not None:
            flags[ids] = False
    for name in restore_assets:
        asset = env.scene[name]
        root = asset.data.default_root_state.torch[ids, :7].clone()
        root[:, :3] += env.scene.env_origins[ids]
        asset.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
        asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(ids.shape[0], 6, device=env.device), env_ids=ids
        )


def action_beyond_clip(env: ManagerBasedRLEnv, action_name: str = "arm_action") -> torch.Tensor:
    """How far the policy's joint targets lie outside the action term's clip range, squared and summed over the joints
    [rad^2]. Past the clip a target changes nothing in the simulation, so no other term can move the policy's mean
    back from there; this one does, and it is zero for every target the arm can be sent to."""
    term = env.action_manager.get_term(action_name)
    clip = getattr(term, "_clip", None)
    if not torch.is_tensor(clip):
        return torch.zeros(env.num_envs, device=env.device)
    target = term.raw_actions * term._scale + term._offset
    excess = target - torch.clamp(target, min=clip[:, :, 0], max=clip[:, :, 1])
    return torch.sum(torch.square(excess), dim=1)


def arm_near_clip(env: ManagerBasedRLEnv, action_name: str = "arm_action", margin: float = 0.15) -> torch.Tensor:
    """How far the arm's joints have entered the last ``margin`` [rad] before either end of the action term's clip
    range: per joint the share of the margin used up, squared, summed over the joints. Zero while every joint keeps
    ``margin`` of travel on both sides. A joint held at the end of its range has no travel left to correct with, so a
    motion that depends on it fails as soon as the scene asks for a little more; with this term the policy keeps that
    travel wherever the task leaves a choice."""
    term = env.action_manager.get_term(action_name)
    clip = getattr(term, "_clip", None)
    if not torch.is_tensor(clip):
        return torch.zeros(env.num_envs, device=env.device)
    q = term._asset.data.joint_pos.torch[:, term._joint_ids]
    room = torch.minimum(q - clip[:, :, 0], clip[:, :, 1] - q)
    return torch.sum(torch.square(torch.clamp(1.0 - room / margin, min=0.0, max=2.0)), dim=1)


class arm_home_after_success(ManagerTermBase):
    """The arm's return to its home pose once the task is done: ``1 - tanh(d / std)`` of the joint-space distance ``d``
    [rad] from the authored home, paid only while the reward term ``success_term`` has latched its success
    (``_succeeded``) and its condition still holds (``_holds``). Before the success it is zero, so going home never
    competes with the task; after it, the term stops the moment the retreat disturbs what was achieved. The term must
    come after ``success_term`` in the reward config, whose flags it reads the same step. With ``log_as`` set, each
    finished episode logs Metrics/<log_as>: it ended with the success still holding and the arm within ``home_tol``
    of home; and Metrics/<log_as>_distance: the arm's distance from home [rad] at the end of the finished episodes whose
    success still held (the exploration noise keeps a commanded-home arm outside a tight ``home_tol``; the distance
    shows the approach all the same)."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._home = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._d = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        log_as = self.cfg.params.get("log_as")
        if log_as:
            log = self._env.extras.setdefault("log", {})
            log[f"Metrics/{log_as}"] = float(self._home[env_ids].float().mean())
            done = self._done[env_ids]
            if bool(done.any()):
                log[f"Metrics/{log_as}_distance"] = float(self._d[env_ids][done].mean())
        self._home[env_ids] = False
        self._done[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std: float,
        success_term: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        home_tol: float = 0.1,
        log_as: str | None = None,
    ) -> torch.Tensor:
        term = env.reward_manager.get_term_cfg(success_term).func
        asset = env.scene[asset_cfg.name]
        d = torch.linalg.vector_norm(
            asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids],
            dim=-1,
        )
        done = term._succeeded & term._holds
        self._home = done & (d < home_tol)
        self._done = done
        self._d = d
        return done.float() * (1.0 - torch.tanh(d / std))


class arm_home_potential(ManagerTermBase):
    """Potential-based shaping of the arm's return home once the task is done: Phi = w * (1 - d / d_max), with ``d``
    the joint-space distance from the authored home [rad] capped at ``d_max``, from the step the reward term
    ``success_term`` latches its success (``_succeeded``) to the end of the episode, and zero before it. Each step pays
    gamma * Phi - Phi_prev, divided by the step time so ``w`` is return per unit of potential. A rate-limited arm
    changes its distance from home, and with it the home kernels of ``arm_home_after_success``, very little within
    the few steps an exploration move lasts; this term pays each step for the distance that step covered. Telescoping,
    it leaves the optimal policy unchanged (Ng et al. 1999). The term must come after ``success_term`` in the reward
    config, whose latch it reads the same step."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._phi_prev = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._phi_prev[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        w: float,
        d_max: float,
        gamma: float,
        success_term: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        require_stable: bool = False,
    ) -> torch.Tensor:
        term = env.reward_manager.get_term_cfg(success_term).func
        asset = env.scene[asset_cfg.name]
        d = torch.linalg.vector_norm(
            asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids],
            dim=-1,
        )
        valid = term._stable if require_stable else term._succeeded
        phi = w * valid.float() * (1.0 - torch.clamp(d, max=d_max) / d_max)
        if require_stable:
            phi = torch.where(valid, _finite(phi), 0.0)
        shaped = (gamma * phi - self._phi_prev) / env.step_dt
        self._phi_prev[:] = phi
        return shaped


def _episode_success(env: ManagerBasedRLEnv, env_ids, source: str) -> torch.Tensor:
    """Success of the finished episodes ``env_ids``, read before they are reset: the pose command's latch
    (``command:<name>``), a class-based reward term's ``_succeeded`` latch (``reward:<name>``) or another of its
    per-env flags (``reward:<name>.<attribute>``), or a termination term that marks success
    (``termination:<name>``)."""
    kind, name = source.split(":", 1)
    if kind == "command":
        return env.command_manager.get_term(name)._succeeded[env_ids]
    if kind == "reward":
        name, _, flag = name.partition(".")
        return getattr(env.reward_manager.get_term_cfg(name).func, flag or "_succeeded")[env_ids]
    return env.termination_manager.get_term(name)[env_ids]


class success_gated_reverse_curriculum(ManagerTermBase):
    """Reverse curriculum paced by success: Florensa et al. 2017 (start states move away from the goal only as the
    policy succeeds from them) with the success-based update of IndustReal (Tang et al. 2023): over each window of
    ``update_every`` env steps, the success rate of the finished episodes that started from the bank decides whether
    the bank's ``alpha_min`` (0 = home, 1 = the pre-grasp) moves ``harder`` toward home (rate above ``high``) or
    ``easier`` back toward the pre-grasp (rate below ``low``). The bank event must record its starts
    (``record_as="_bank_started"``)."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._alpha_min = 1.0
        self._succ = 0.0
        self._count = 0.0
        self._last_update = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        event_name: str,
        success_source: str,
        high: float = 0.8,
        low: float = 0.1,
        harder: float = 0.05,
        easier: float = 0.03,
        update_every: int = 240,
        min_episodes: int = 256,
    ) -> torch.Tensor:
        banked = getattr(env, "_bank_started", None)
        if env_ids is not None and len(env_ids) > 0 and banked is not None:
            mask = banked[env_ids]
            if mask.any():
                done = _episode_success(env, env_ids, success_source)
                self._succ += float(done[mask].float().sum())
                self._count += float(mask.sum())
        step = int(env.common_step_counter)
        if step - self._last_update >= update_every and self._count >= min_episodes:
            rate = self._succ / self._count
            if rate > high:
                self._alpha_min = max(0.0, self._alpha_min - harder)
            elif rate < low:
                self._alpha_min = min(1.0, self._alpha_min + easier)
            self._succ = 0.0
            self._count = 0.0
            self._last_update = step
        env.event_manager.get_term_cfg(event_name).params["alpha_min"] = self._alpha_min
        return torch.tensor(self._alpha_min)


class success_gated_difficulty(ManagerTermBase):
    """Curriculum: a difficulty in [0, 1] paced by success, for the events that scale the task with it (the
    performance-gated ranges of automatic domain randomization, OpenAI et al. 2019, with the windowed success update
    of IndustReal, Tang et al. 2023). Over each window of ``update_every`` env steps, the success rate of the finished
    episodes decides whether the difficulty moves ``harder`` (rate above ``high``), ``easier`` (rate below ``low``)
    or stays. Episodes started by the event recording ``exclude_started`` (near-goal starts) do not count. The value
    is kept on the env as ``attr``; ``initial`` is where a resumed run takes the difficulty up again."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._difficulty = min(max(float(cfg.params.get("initial", 0.0)), 0.0), 1.0)
        self._succ = 0.0
        self._count = 0.0
        self._last_update = 0
        setattr(env, cfg.params["attr"], self._difficulty)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        attr: str,
        success_source: str,
        exclude_started: str | None = None,
        high: float = 0.6,
        low: float = 0.3,
        harder: float = 0.05,
        easier: float = 0.05,
        update_every: int = 480,
        min_episodes: int = 256,
        initial: float = 0.0,
    ) -> float:
        if env_ids is not None and len(env_ids) > 0:
            done = _episode_success(env, env_ids, success_source)
            flags = getattr(env, exclude_started, None) if exclude_started is not None else None
            if flags is not None:
                done = done[~flags[env_ids]]
            self._succ += float(done.float().sum())
            self._count += float(done.numel())
        step = int(env.common_step_counter)
        if step - self._last_update >= update_every and self._count >= min_episodes:
            rate = self._succ / self._count
            if rate > high:
                self._difficulty = min(1.0, self._difficulty + harder)
            elif rate < low:
                self._difficulty = max(0.0, self._difficulty - easier)
            self._succ = 0.0
            self._count = 0.0
            self._last_update = step
        setattr(env, attr, self._difficulty)
        return self._difficulty


class success_paced_stages(ManagerTermBase):
    """Curriculum: several difficulties in [0, 1] taken one after the other at the pace of success, the scheme of
    :class:`success_gated_difficulty` over a chain of stages. One progress value runs from 0 to the number of
    ``attrs``; stage ``i`` is that value less ``i`` held to [0, 1], kept on the env under ``attrs[i]``. A later stage
    therefore starts only once every earlier one is at 1, and when success falls the latest stage is taken back first.
    The progress moves once per window of ``update_every`` env steps as in :class:`success_gated_difficulty`, in
    whole steps of ``harder`` and ``easier``."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._attrs = tuple(cfg.params["attrs"])
        self._progress = min(max(float(cfg.params.get("initial", 0.0)), 0.0), float(len(self._attrs)))
        self._succ = 0.0
        self._count = 0.0
        self._last_update = 0
        self._write(env)

    def _write(self, env) -> None:
        for i, attr in enumerate(self._attrs):
            setattr(env, attr, min(max(self._progress - i, 0.0), 1.0))

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        attrs: tuple[str, ...],
        success_source: str,
        exclude_started: str | None = None,
        high: float = 0.6,
        low: float = 0.3,
        harder: float = 0.05,
        easier: float = 0.05,
        update_every: int = 480,
        min_episodes: int = 256,
        initial: float = 0.0,
    ) -> float:
        if env_ids is not None and len(env_ids) > 0:
            done = _episode_success(env, env_ids, success_source)
            flags = getattr(env, exclude_started, None) if exclude_started is not None else None
            if flags is not None:
                done = done[~flags[env_ids]]
            self._succ += float(done.float().sum())
            self._count += float(done.numel())
        step = int(env.common_step_counter)
        if step - self._last_update >= update_every and self._count >= min_episodes:
            rate = self._succ / self._count
            if rate > high:
                self._progress = min(float(len(self._attrs)), self._progress + harder)
            elif rate < low:
                self._progress = max(0.0, self._progress - easier)
            # sums of the step sizes are kept from drifting off the stage boundaries
            self._progress = round(self._progress, 9)
            self._succ = 0.0
            self._count = 0.0
            self._last_update = step
        self._write(env)
        return self._progress


def reward_weight_from_attr(env: ManagerBasedRLEnv, env_ids, term_name: str, attr: str, end_weight: float) -> float:
    """Curriculum: a reward term's weight as ``end_weight`` times the value in [0, 1] another curriculum keeps on the
    env under ``attr`` (a stage of :class:`success_paced_stages`); 0 until that curriculum has written it."""
    w = float(getattr(env, attr, 0.0)) * end_weight
    env.reward_manager.get_term_cfg(term_name).weight = w
    return w


class success_gated_start_levels(ManagerTermBase):
    """Reverse curriculum over a ladder of recorded start states near the goal (Florensa et al. 2017: start where the
    task is nearly done and move back as the policy succeeds), paced like ``success_gated_reverse_curriculum``. Each
    start carries a ``level`` (0 = closest to success); the start event (``reset_arm_reverse_curriculum`` in
    trajectory mode, ``record_as`` set to ``record_key``) samples only the starts at or below the current level, which
    rises by one when the success rate of the episodes it started exceeds ``high`` and falls by one below ``low``."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._starts = list(cfg.params["starts"])
        self._max_level = max(int(st["level"]) for st in self._starts)
        self._level = 0
        self._succ = 0.0
        self._count = 0.0
        self._last_update = 0
        self._subset = {}

    def _trajectory(self, level: int) -> list:
        if level not in self._subset:
            self._subset[level] = [st for st in self._starts if int(st["level"]) <= level]
        return self._subset[level]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        event_name: str,
        starts: list,
        success_source: str,
        record_key: str = "_held_started",
        high: float = 0.8,
        low: float = 0.1,
        update_every: int = 240,
        min_episodes: int = 128,
    ) -> torch.Tensor:
        started = getattr(env, record_key, None)
        if env_ids is not None and len(env_ids) > 0 and started is not None:
            mask = started[env_ids]
            if mask.any():
                done = _episode_success(env, env_ids, success_source)
                self._succ += float(done[mask].float().sum())
                self._count += float(mask.sum())
        step = int(env.common_step_counter)
        if step - self._last_update >= update_every and self._count >= min_episodes:
            rate = self._succ / self._count
            if rate > high:
                self._level = min(self._max_level, self._level + 1)
            elif rate < low:
                self._level = max(0, self._level - 1)
            self._succ = 0.0
            self._count = 0.0
            self._last_update = step
        env.event_manager.get_term_cfg(event_name).params["trajectory"] = self._trajectory(self._level)
        return torch.tensor(float(self._level))


class success_gated_reward_weight(ManagerTermBase):
    """Curriculum: hold a penalty's weight at ``start_weight`` until the running success rate of finished episodes
    reaches ``success_threshold`` (and, with ``not_before_step``, until that many env steps have run, so a penalty
    can be kept for a late stage of the run), then move it linearly to ``end_weight`` over ``ramp_steps`` env steps and
    keep it there. The success-based schedule of IndustReal (Tang et al. 2023) applied to Isaac Lab lift's
    motion-penalty switch: penalties on the sampled action shrink exploration, so they tighten only after the task is
    found.

    With ``stages``, pairs of (env step, weight), the weight moves on in turn instead: a stage starts once the stage
    before it has finished its ramp, its env step has come and the success rate is at the threshold, and takes the
    weight linearly from where it stands to the stage's own over ``ramp_steps``. ``end_weight`` and
    ``not_before_step`` are then not read. A penalty sized for a policy that already meets a lighter one is reached
    through the lighter one.

    Success is read before the finished episodes are reset: from the pose command's latched success (``command``)
    from a class-based reward term that latches one in ``_succeeded`` (``reward:<name>``), or from a termination term
    that marks success (``termination:<name>``)."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._rate = 0.0
        self._start_step: int | None = None
        self._stage = -1

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        term_name: str,
        start_weight: float,
        end_weight: float,
        success_threshold: float,
        ramp_steps: int,
        success_source: str = "command:object_pose",
        smoothing: float = 0.01,
        exclude_started: str | None = None,
        not_before_step: int = 0,
        stages: tuple[tuple[int, float], ...] | None = None,
    ) -> float:
        if env_ids is not None and len(env_ids) > 0:
            done = _episode_success(env, env_ids, success_source)
            # episodes started by the start event that records ``exclude_started`` (near-goal starts) do not count:
            # the penalties tighten only once the whole task succeeds
            flags = getattr(env, exclude_started, None) if exclude_started is not None else None
            if flags is not None:
                done = done[~flags[env_ids]]
            if done.numel() > 0:
                batch = float(done.float().mean())
                alpha = min(1.0, smoothing * done.numel() / 64.0)
                self._rate += alpha * (batch - self._rate)
        plan = tuple(stages) if stages else ((not_before_step, end_weight),)
        step = env.common_step_counter
        # the next stage waits for the running ramp to end, for its own step and for the success rate
        ramp_over = self._start_step is None or step - self._start_step >= ramp_steps
        upcoming = self._stage + 1
        if ramp_over and upcoming < len(plan) and self._rate >= success_threshold and step >= plan[upcoming][0]:
            self._stage, self._start_step = upcoming, step
        if self._stage < 0:
            w = start_weight
        else:
            begin = start_weight if self._stage == 0 else float(plan[self._stage - 1][1])
            t = min(max((step - self._start_step) / max(ramp_steps, 1), 0.0), 1.0)
            w = begin + t * (float(plan[self._stage][1]) - begin)
        env.reward_manager.get_term_cfg(term_name).weight = w
        return w


class start_filtered_success_rate(ManagerTermBase):
    """Logged, not a curriculum: the running success rate of the finished episodes that did not start from the event
    recording ``exclude_started``. With near-goal starts in the mix the overall success rate counts episodes that
    began almost done; this one counts only the task from its real starts."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._rate = 0.0

    def __call__(
        self, env: ManagerBasedRLEnv, env_ids, success_source: str, exclude_started: str, smoothing: float = 0.01
    ) -> float:
        if env_ids is not None and len(env_ids) > 0:
            done = _episode_success(env, env_ids, success_source)
            flags = getattr(env, exclude_started, None)
            if flags is not None:
                done = done[~flags[env_ids]]
            if done.numel() > 0:
                alpha = min(1.0, smoothing * done.numel() / 64.0)
                self._rate += alpha * (float(done.float().mean()) - self._rate)
        return self._rate


def free_body_toppled(env: ManagerBasedRLEnv, asset_name: str, max_tilt: float, max_shift: float) -> torch.Tensor:
    """Termination: the free body tipped past ``max_tilt`` [rad] or slid ``max_shift`` [m] from its authored spot."""
    asset = env.scene[asset_name]
    p = asset.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    p0 = asset.data.default_root_state.torch[:, :2]
    shift = torch.linalg.vector_norm(p - p0, dim=-1)
    return (_tilt(env, asset_name) > max_tilt) | (shift > max_shift)
