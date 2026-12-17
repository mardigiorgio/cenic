# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Slide-task MDP terms for the Trossen mug slide.

Extracted verbatim from the mug-lift task's mdp module at the task split:
the slide's terms live with the slide, implemented against the stable
generic layer only (``isaaclab.envs.mdp`` plus the ``.torch`` views of the
warp-backed data buffers).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import *  # noqa: F401,F403
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _finite(t: torch.Tensor) -> torch.Tensor:
    """Zero non-finite entries.

    Rewards are computed BEFORE terminations in the manager step, so the step
    in which a world diverges would hand PPO a non-finite reward even though
    the speed/non-finite termination resets that world in the same step. A
    diverging world therefore contributes a finite zero for its single dying
    step; the event itself stays measured via the termination counters.
    """
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


class arm_action_jerk_l2(ManagerTermBase):
    """NaN-safe penalty on the CHANGE of the arm action delta (jerk).

    Action-rate taxes any fast command; jerk taxes direction reversals and
    twitching specifically, leaving a smooth sustained push unpenalized. Arm
    dims only — the binary gripper flip is exploration, not jitter. Buffers
    reset per episode so the first two steps of an episode are never charged.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n = env.action_manager.get_term("arm_action").action_dim
        self._prev_delta = torch.zeros(env.num_envs, n, device=env.device)
        self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._prev_delta[env_ids] = 0.0
        self._steps[env_ids] = 0

    def __call__(self, env: ManagerBasedRLEnv, term_name: str = "arm_action") -> torch.Tensor:
        n = self._prev_delta.shape[1]
        delta = env.action_manager.action[:, :n] - env.action_manager.prev_action[:, :n]
        jerk = torch.sum(torch.square(delta - self._prev_delta), dim=1)
        # steps 0 and 1 have no meaningful delta history
        jerk = torch.where(self._steps >= 2, jerk, torch.zeros_like(jerk))
        self._prev_delta.copy_(delta)
        self._steps += 1
        return _finite(jerk)


def arm_action_rate_l2(env: ManagerBasedRLEnv, term_name: str = "arm_action") -> torch.Tensor:
    """NaN-safe action-rate penalty over the ARM action dims only.

    The binary gripper command is exempt: an open/close flip is exploration of
    grasp timing, not jitter, and taxing it teaches the policy not to try
    grasping. Relies on the action manager concatenating terms in declaration
    order with the arm term declared first.
    """
    n = env.action_manager.get_term(term_name).action_dim
    delta = env.action_manager.action[:, :n] - env.action_manager.prev_action[:, :n]
    return _finite(torch.sum(torch.square(delta), dim=1))


def _sensor_force_mag(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """Total filtered contact-force magnitude per env for a shape-filtered sensor.

    Order-invariant reduction over sensor bodies and filtered shapes (the
    resolved shape order is not stable across builds), NaN-safe like every
    reward input in this task.
    """
    forces = env.scene.sensors[sensor_name].data.force_matrix_w
    if forces is None:
        return torch.zeros(env.num_envs, device=env.device)
    net = forces.torch.sum(dim=2)
    mag = torch.linalg.vector_norm(net, dim=-1)
    return mag.reshape(env.num_envs, -1).sum(dim=-1).nan_to_num(0.0)


def body_contact(env: ManagerBasedRLEnv, sensor_name: str, threshold: float = 0.1) -> torch.Tensor:
    """1.0 while any arm link presses the mug's BODY (wall/base) pieces."""
    return _finite((_sensor_force_mag(env, sensor_name) > threshold).float())


def object_off_table(
    env: ManagerBasedRLEnv,
    x_bound: float,
    y_bound: float,
    z_bound: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate envs whose object left the workspace (env-local xy footprint or height).

    xy bounds catch objects knocked sideways onto the floor. The height bound
    catches near-vertical contact ejections, which keep the object inside the
    xy footprint for the whole flight and would otherwise coast until timeout
    while feeding the physics error norm ever-larger coordinates.
    """
    obj = env.scene[object_cfg.name]
    pos_local = obj.data.root_pos_w.torch[:, :3] - env.scene.env_origins[:, :3]
    return (pos_local[:, 0].abs() > x_bound) | (pos_local[:, 1].abs() > y_bound) | (pos_local[:, 2] > z_bound)


def robot_state_abnormal(
    env: ManagerBasedRLEnv,
    max_joint_vel: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate envs whose ROBOT state is non-finite or implausibly fast.

    The object-side speed valve cannot see an arm-side blowup: a constraint
    explosion through a grasped/hooked object drives the low-inertia wrist
    joints non-finite, and joint state feeds the policy observations directly.
    Same containment contract as :func:`object_speed_exceeds`, robot side.
    """
    asset = env.scene[asset_cfg.name]
    qpos = asset.data.joint_pos.torch
    qvel = asset.data.joint_vel.torch
    finite = torch.isfinite(qpos).all(dim=1) & torch.isfinite(qvel).all(dim=1)
    return (qvel.abs().amax(dim=1) > max_joint_vel) | ~finite


def physics_diverged(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate envs whose world latched the adaptive solver's divergence flag.

    A latched world (NaN/divergent state, or an inner solve still failing at
    the dt floor under SAP containment) held its last committed FINITE state
    while its clock skipped to the boundary: the solver refused to commit a
    step it could not converge. Every state-space valve above therefore sees a
    plausible frozen scene and stays silent, while actions no longer influence
    the state -- the episode is broken by construction. The manager preserves
    the transient solver latch in a per-env mask that survives until read
    here; terminating hands the env to the reset machinery, which clears the
    mask for the reset envs. All-False when no adaptive Newton solver is
    active (nothing can latch).
    """
    try:
        from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
    except ImportError:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    mask = NewtonMJWarpManager.get_diverged_env_mask()
    if mask is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return mask[: env.num_envs] != 0


def _ee_with_object(env: ManagerBasedRLEnv, ee_max: float, object_cfg: SceneEntityCfg) -> torch.Tensor:
    """Bool per env: the end effector is within ``ee_max`` of the object (``inf`` disables).

    The hold gate of the sim2real teacher (2026-09-08): goal income paid only while the
    arm stays WITH the mug. Without it the optimal slide is a flick -- bat the mug so it
    coasts to the spot, retreat, freeze -- because the arrival annuity never asked where
    the arm was; the measured campaign policy delivered at step 13 with the end effector
    0.49 m from the mug, then parked 1 m away.
    """
    stage = getattr(env, "_slide_fsm_stage", None)  # set by delivery_fsm: 0 push, 1 delivered
    in_push = torch.ones(env.num_envs, dtype=torch.bool, device=env.device) if stage is None else stage == 0
    if ee_max == float("inf"):
        return in_push
    obj = env.scene[object_cfg.name]
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0, :]
    d = torch.linalg.vector_norm(ee - obj.data.root_pos_w.torch, dim=-1)
    return in_push & torch.isfinite(d) & (d < ee_max)


def _object_calm(env: ManagerBasedRLEnv, max_speed: float, object_cfg: SceneEntityCfg) -> torch.Tensor:
    """Bool per env: the object moves at carry speed, not ballistically.

    ``inf`` disables the gate. A deliberate carry stays well under any sane
    bound; a flick crosses it by an order of magnitude, so gating income on
    this removes the fling channel's revenue without taxing transport.
    """
    if max_speed == float("inf"):
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    obj = env.scene[object_cfg.name]
    speed = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1)
    return torch.isfinite(speed) & (speed < max_speed)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    kernel: str = "tanh",
) -> torch.Tensor:
    """Reach shaping on |object - ee|, using the ee_frame sensor's first target.

    ``kernel="tanh"`` (default) is ``1 - tanh(d/std)``; ``kernel="gaussian"`` is
    ``exp(-(d/std)^2)``. The Gaussian is sharper near the target and decays far
    faster far from it -- at d = 3*std it pays 1.2e-4 against tanh's 5e-3, so a
    std sized for tanh starves a Gaussian of gradient at approach distances.
    """
    obj = env.scene[object_cfg.name]
    ee_frame = env.scene[ee_frame_cfg.name]
    ee_pos_w = ee_frame.data.target_pos_w.torch[..., 0, :]
    distance = torch.norm(obj.data.root_pos_w.torch - ee_pos_w, dim=1)
    if kernel == "gaussian":
        return _finite(torch.exp(-((distance / std) ** 2)))
    return _finite(1.0 - torch.tanh(distance / std))


def object_goal_distance_on_table(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    z_max: float = 0.06,
    min_up_cos: float = 0.87,
    max_speed: float = float("inf"),
    kernel: str = "tanh",
    ee_max: float = float("inf"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Slide-task transport shaping: pays while the mug approaches the
    commanded position UPRIGHT, ON the table, at push speed.

    The upright gate (default 30 degrees) and table-height gate make a tipped
    or airborne mug worthless — sliding A to B without tipping IS the task —
    and the speed gate closes the smack-it-across-the-table channel the same
    way the lift task's carry gate does. Planar (xy) distance only: the
    commanded z is not the mug's to control while it stays on the slab.

    ``kernel="gaussian"`` decays as exp(-(d/std)^2): the tanh tail paid a
    PARKED mug whenever the moving goal passed within a couple of kernel
    widths, and a policy maxed reward by parking mid-path; the gaussian pays
    only in the goal's immediate neighborhood, so continuous tracking is the
    only behavior that collects.
    """
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
    distance = torch.norm(des_pos_w[:, :2] - obj.data.root_pos_w.torch[:, :2], dim=1)
    quat = obj.data.root_quat_w.torch
    up_z = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
    z_local = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    gate = (
        (up_z > min_up_cos)
        & (z_local < z_max)
        & _object_calm(env, max_speed, object_cfg)
        & _ee_with_object(env, ee_max, object_cfg)
    )
    if kernel == "gaussian":
        pay = torch.exp(-((distance / std) ** 2))
    else:
        pay = 1.0 - torch.tanh(distance / std)
    return _finite(gate * pay)


def held_delivery(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Pays while the task-complete state HOLDS: the commanded goal has
    finished its glide and the mug sits inside the success gates (final
    position AND upright). The economy's dominant income by design ruling
    (2026-08-31): reward describes task completion — a whacked or canted
    delivery never enters this state, so nothing here rewards arriving
    early or leaning. Uses the SAME gates as the success metric, so reward
    and metric cannot dissociate on this term."""
    cmd = env.command_manager.get_term(command_name)
    position_error, tilt = cmd._compute_error()
    inside = (position_error < cmd.cfg.position_success_threshold) & (tilt < cmd.cfg.orientation_success_threshold)
    return _finite((inside & cmd.glide_complete()).float())


def on_goal_tracking(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Pays only DURING THE GLIDE, and only while the mug rides ON the
    walking goal (inside the position gate of the CURRENT command and
    upright): the same test tracked_fraction counts. Post-glide income is
    held_delivery's job, so a shove that skips the walk earns neither the
    metric nor this term."""
    cmd = env.command_manager.get_term(command_name)
    return _finite((cmd.on_goal() & ~cmd.glide_complete()).float())


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Object root position expressed in the robot root frame."""
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    object_pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, obj.data.root_pos_w.torch
    )
    return object_pos_b


# ---------------------------------------------------------------------------- slidev2: moving goal


# Restored 2026-09-05 (Marco: the slide runs on its 08-24 fixed-goal recipe).
class object_goal_progress_on_table(ManagerTermBase):
    """Slide-task ratchet: 1.0 per ``min_improvement`` [m] of NEW episode-best
    planar goal distance, credited only upright, on the table, at push speed.

    The absolute kernel pays a parked mug whenever goals land near spawn; the
    ratchet pays nothing until the mug actually gains ground, and ground given
    back cannot be re-earned. Bar re-seeds when the command resamples, and (Marco,
    2026-09-12) once the mug has rested ``reseed_after_steps`` steps: a push that
    stalled short or wide is over, and the next push from where the mug lies is a
    new attempt paid like the first. A parked mug still earns nothing: re-seeding
    sets the bar AT the mug, and only gaining ground from there pays. With ``per_metre`` the
    fixed-goal rig keeps the best distance across pauses and pays the actual gain in metres.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.best = torch.full((env.num_envs,), float("inf"), device=env.device)
        self._rest = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._prev_cmd: torch.Tensor | None = None

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.best[env_ids] = float("inf")
        self._rest[env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        min_improvement: float = 0.005,
        z_max: float = 0.06,
        min_up_cos: float = 0.87,
        max_speed: float = float("inf"),
        ee_max: float = float("inf"),
        reseed_after_steps: int = 15,
        rest_speed: float = 0.02,
        per_metre: bool = False,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        robot = env.scene[robot_cfg.name]
        obj = env.scene[object_cfg.name]
        command = env.command_manager.get_command(command_name)
        des_pos_w, _ = combine_frame_transforms(
            robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3]
        )
        error = torch.norm(des_pos_w[:, :2] - obj.data.root_pos_w.torch[:, :2], dim=1).nan_to_num(
            nan=float("inf"), posinf=float("inf"), neginf=float("inf")
        )
        quat = obj.data.root_quat_w.torch
        up_z = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
        z_local = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        gate = (
            (up_z > min_up_cos)
            & (z_local < z_max)
            & _object_calm(env, max_speed, object_cfg)
            & _ee_with_object(env, ee_max, object_cfg)
        )
        cmd = command[:, :3]
        if self._prev_cmd is None:
            self._prev_cmd = cmd.clone()
        else:
            self.best[(self._prev_cmd != cmd).any(dim=1)] = float("inf")
            self._prev_cmd.copy_(cmd)
        unseeded = torch.isinf(self.best)
        self.best[unseeded] = error[unseeded]
        if per_metre:
            # A fixed rig goal has one best distance for the whole episode. Resting or
            # backing away does not reopen a stretch of the push for more reward.
            improved = gate & (error < self.best) & ~env.reset_terminated
            gain = torch.where(improved, self.best - error, 0.0)
            self.best[:] = torch.where(improved, error, self.best)
            return _finite(gain / env.step_dt)
        at_rest = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch[:, :2], dim=1) < rest_speed
        self._rest = torch.where(at_rest, self._rest + 1, torch.zeros_like(self._rest))
        stalled = self._rest >= reseed_after_steps
        self.best[stalled] = error[stalled]
        self._rest[stalled] = 0
        improved = gate & (error < self.best - min_improvement)
        self.best[improved] = error[improved]
        return improved.float()


def arm_settled_at_goal(
    env: ManagerBasedRLEnv,
    std: float,
    vel_std: float,
    command_name: str,
    z_max: float = 0.06,
    min_up_cos: float = 0.87,
    max_speed: float = float("inf"),
    ee_max: float = float("inf"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    arm_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="follower_left_joint_[0-5]"),
) -> torch.Tensor:
    """Post-delivery rest: the arrival payment (same kernel and gates as
    :func:`object_goal_distance_on_table`) scaled by an arm-stillness kernel
    on the arm joint speeds. Every factor of the arrival gate must already be
    earned -- mug AT the commanded spot, upright, on the table, settled -- so
    stillness income cannot fund hovering short of delivery; it only turns
    the finished state's annuity into "collect it calmly"."""
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3])
    distance = torch.norm(des_pos_w[:, :2] - obj.data.root_pos_w.torch[:, :2], dim=1)
    quat = obj.data.root_quat_w.torch
    up_z = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
    z_local = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    gate = (
        (up_z > min_up_cos)
        & (z_local < z_max)
        & _object_calm(env, max_speed, object_cfg)
        & _ee_with_object(env, ee_max, object_cfg)
    )
    speed = torch.linalg.vector_norm(robot.data.joint_vel.torch[:, arm_cfg.joint_ids], dim=1)
    return _finite(gate * (1.0 - torch.tanh(distance / std)) * (1.0 - torch.tanh(speed / vel_std)))


def object_upright_on_table(
    env: ManagerBasedRLEnv,
    min_up_cos: float = 0.87,
    z_max: float = 0.06,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    penalize_loss: bool = False,
) -> torch.Tensor:
    """Reward an upright mug on the table. With penalize_loss, charge only for tipping or lifting it."""
    obj = env.scene[object_cfg.name]
    quat = obj.data.root_quat_w.torch
    up_z = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
    z_local = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    upright = ((up_z > min_up_cos) & (z_local < z_max)).float()
    return upright - 1.0 if penalize_loss else upright


class delivery_fsm(ManagerTermBase):
    """Two-stage delivery machine for the slide (Marco, 2026-09-08).

    Stage 0, push: the ordinary economy applies (goal income gated on the end effector
    staying with the mug). Once the mug has sat inside ``goal_tol`` of the goal, upright
    and calm, for ``hold_steps`` consecutive steps, the env latches stage 1.
    Stage 1, go home: the goal income switches off (``_ee_with_object`` reads the
    stage) and this term pays for the arm returning to its default joint pose, the
    rig's home (Marco, 2026-09-11: paying for distance from the mug in any direction
    taught the arm to rear straight up), plus a bonus once it is there and still, minus
    a penalty every step the mug is disturbed off the goal.

    With require_settled, losing the placement reopens the push stage. The first stable
    placement and each improvement on the way home pay once. Only a sustained, simultaneous
    placement and quiet arm at home count for success and continuing reward.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.stage = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.hold = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._home_hold = torch.zeros_like(self.hold)
        self._ever_placed = torch.zeros_like(self.hold, dtype=torch.bool)
        self._stable = torch.zeros_like(self._ever_placed)
        self._best_home = torch.zeros(env.num_envs, device=env.device)
        env._slide_fsm_stage = self.stage  # shared with the goal-income gate

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.stage[env_ids] = 0
        self.hold[env_ids] = 0
        self._home_hold[env_ids] = 0
        self._ever_placed[env_ids] = False
        self._stable[env_ids] = False
        self._best_home[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        goal_tol: float = 0.05,
        hold_steps: int = 15,
        min_up_cos: float = 0.6,
        z_max: float = 0.06,
        max_speed: float = 0.75,
        home_std: float = 0.5,
        home_tol: float = 0.15,
        home_w: float = 8.0,
        home_bonus_w: float = 4.0,
        disturb_w: float = -8.0,
        vel_std: float = 0.5,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        arm_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="follower_left_joint_[0-5]"),
        require_settled: bool = False,
        placement_bonus: float = 20.0,
        retreat_bonus: float = 20.0,
    ) -> torch.Tensor:
        robot = env.scene[robot_cfg.name]
        obj = env.scene[object_cfg.name]
        command = env.command_manager.get_command(command_name)
        des_pos_w, _ = combine_frame_transforms(
            robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3]
        )
        dist = torch.norm(des_pos_w[:, :2] - obj.data.root_pos_w.torch[:, :2], dim=1)
        if require_settled:
            dist = torch.linalg.vector_norm(des_pos_w - obj.data.root_pos_w.torch, dim=1)
        quat = obj.data.root_quat_w.torch
        up_z = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
        z_local = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        at_goal = (dist < goal_tol) & (up_z > min_up_cos) & (z_local < z_max) & _object_calm(env, max_speed, object_cfg)
        # stage 1: pay the return to the home joint pose (the default pose the episode
        # started from, before its start jitter), and a bonus for being there and still
        q = robot.data.joint_pos.torch[:, arm_cfg.joint_ids]
        q_home = robot.data.default_joint_pos.torch[:, arm_cfg.joint_ids]
        dq = torch.linalg.vector_norm(q - q_home, dim=1)
        speed = torch.linalg.vector_norm(robot.data.joint_vel.torch[:, arm_cfg.joint_ids], dim=1)
        at_home = (dq < home_tol) & (speed < vel_std)
        # Keep stage in place. The push rewards read it through env._slide_fsm_stage.
        if require_settled:
            valid = at_goal & ~env.reset_terminated
            self.hold[:] = torch.where(valid, self.hold + 1, 0)
            self._home_hold[:] = torch.where(valid & at_home, self._home_hold + 1, 0)
            placed = self.hold >= hold_steps
            self.stage[:] = placed.long()
            self._stable[:] = self._home_hold >= hold_steps
            first = placed & ~self._ever_placed
            self._ever_placed |= placed
            env.command_manager.get_term(command_name).record_delivery(
                self._stable, slide_placed=placed, slide_ever_placed=self._ever_placed
            )
            home_score = torch.where(placed, 1.0 - torch.tanh(dq / home_std), 0.0)
            gain = (_finite(home_score) - self._best_home).clamp_min(0.0)
            self._best_home += gain
            bonus = (placement_bonus * first + retreat_bonus * gain) / env.step_dt
            income = (home_w + home_bonus_w) * self._stable
            return bonus + income + disturb_w * (self._ever_placed & ~valid)

        push = self.stage == 0
        self.hold[:] = torch.where(push & at_goal, self.hold + 1, torch.zeros_like(self.hold))
        self.stage[:] = torch.where(push & (self.hold >= hold_steps), torch.ones_like(self.stage), self.stage)
        disturbed = dist > 1.5 * goal_tol
        reward = (
            home_w * (1.0 - torch.tanh(dq / home_std)) + home_bonus_w * at_home.float() + disturb_w * disturbed.float()
        )
        return _finite(torch.where(self.stage == 1, reward, torch.zeros_like(reward)))


class object_progress(ManagerTermBase):
    """Metres of approach of the fingertip midpoint to the mug per step, clipped to
    +-``clip``, paid only in the push stage (delivery_fsm stage 0) and not on the first
    step after a reset. The tanh reaching kernel is flat half a metre out; under the
    servo caps a from-scratch teacher never stumbles into its range, so this pays every
    centimetre of the approach from home (Marco, 2026-09-12, after the reach proved it)."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.full((env.num_envs,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._prev[env_ids] = float("nan")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        clip: float = 0.05,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        ee = env.scene["ee_frame"].data.target_pos_w[:, 0, :]
        d = torch.linalg.vector_norm(ee - env.scene[object_cfg.name].data.root_pos_w.torch, dim=-1)
        progress = torch.nan_to_num(self._prev - d, nan=0.0).clamp(-clip, clip)
        self._prev = d
        stage = getattr(env, "_slide_fsm_stage", None)
        if stage is not None:
            progress = torch.where(stage == 0, progress, torch.zeros_like(progress))
        return _finite(progress)


def ramp_reward_weight(
    env: ManagerBasedRLEnv,
    env_ids,
    term_name: str,
    start_weight: float,
    end_weight: float,
    start_step: int,
    end_step: int,
) -> float:
    """Curriculum: move a reward term's weight linearly from ``start_weight`` at
    ``start_step`` to ``end_weight`` at ``end_step`` (env steps, 24 per PPO iteration).

    Why (tree teacher, 2026-09-08): the 10x smoothing penalties tax the SAMPLED action,
    so PPO shrinks its exploration noise to dodge them; at 10x from the first iteration
    the hang's policy std had halved by iteration 400 and the grasp was never found.
    Discover under the campaign's weights, then tighten.
    """
    t = min(max((env.common_step_counter - start_step) / max(end_step - start_step, 1), 0.0), 1.0)
    w = start_weight + t * (end_weight - start_weight)
    env.reward_manager.get_term_cfg(term_name).weight = w
    return w


from isaaclab_tasks.contrib.trossen_mug_lift.mdp import ObjectPoseSuccessCommand  # noqa: E402


class MovingGoalCommand(ObjectPoseSuccessCommand):
    """Pose command that GLIDES from a start point to the sampled goal at a
    fixed speed, pacing the slide.

    The v1 fixed goal let the policy pick the push speed — an unphysical
    smack-and-coast solves it. Here the observed command starts on the mug
    and walks to the final target at ``goal_speed``; income through the
    command-tracking kernel exists only near the CURRENT goal, so the mug
    must follow the pace. A parked mug's income vanishes as the goal walks
    away — the moving goal itself closes v1's parked-mug exploit, so v2
    needs no progress ratchet.

    ``position_error``/``orientation_error`` metrics measure the OBJECT
    against the FINAL target with tilt-only orientation (the mug may spin
    about z while sliding). ``tracked_fraction`` and ``success_rate``
    measure against the CURRENT goal over ALL steps, so success reads
    "rode the goal the entire slide".
    """

    # Success = ON THE GOAL THE WHOLE SLIDE (Marco, 2026-09-01), counted
    # in the phase that can tell tracking from shoving: tracked_fraction's
    # denominator is the GLIDE only (goal still walking; the goal starts
    # ON the mug, so a perfect run reads 1.0 from step 0 and a shove that
    # parks at the end reads ~0.2, not ~0.8 as an all-steps denominator
    # gave). The settle phase is scored separately as held_fraction
    # (inside the final gates after the goal arrives). Success requires
    # BOTH >= the floor; the step floors keep truncated episodes from
    # scoring on a handful of lucky steps.
    TRACK_FRACTION_MIN = 0.95
    MIN_GLIDE_STEPS = 30
    # 3 s episode = ~45 glide + ~45 held steps; the floor is two thirds of
    # the nominal held window, as the old 90-of-134 floor was
    MIN_HELD_STEPS = 30

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._object = env.scene["object"]
        self._step_dt = env.step_dt
        self._final = torch.zeros(self.num_envs, 3, device=self.device)
        self._in_steps = torch.zeros(self.num_envs, device=self.device)
        self._steps = torch.zeros(self.num_envs, device=self.device)
        self._held_in = torch.zeros(self.num_envs, device=self.device)
        self._held_steps = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids=None):
        out = super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._in_steps[ids] = 0.0
        self._steps[ids] = 0.0
        self._held_in[ids] = 0.0
        self._held_steps[ids] = 0.0
        return out

    def current_goal_error(self):
        """Object error against the CURRENT (gliding) goal, plus tilt."""
        des_pos_w, _ = combine_frame_transforms(
            self.robot.data.root_pos_w.torch, self.robot.data.root_quat_w.torch, self.pose_command_b[:, :3]
        )
        position_error = torch.linalg.vector_norm(des_pos_w - self._object.data.root_pos_w.torch, dim=1)
        quat = self._object.data.root_quat_w.torch
        up = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
        tilt = torch.acos(up.clamp(-1.0, 1.0))
        return position_error, tilt

    def on_goal(self) -> torch.Tensor:
        """Inside the position gate of the CURRENT goal and upright — the
        one test income, tracked_fraction and success all count."""
        pos_err, tilt = self.current_goal_error()
        return (pos_err < self.cfg.position_success_threshold) & (tilt < self.cfg.orientation_success_threshold)

    def _update_metrics(self):
        position_error, orientation_error = self._compute_error()
        self.metrics["position_error"] = position_error
        self.metrics["orientation_error"] = orientation_error
        if self._track_success:
            on_goal = self.on_goal()
            gliding = ~self.glide_complete()
            self._in_steps += (on_goal & gliding).float()
            self._steps += gliding.float()
            glide_frac = self._in_steps / self._steps.clamp(min=1.0)
            self.metrics["tracked_fraction"] = glide_frac
            self._held_in += (on_goal & ~gliding).float()
            self._held_steps += (~gliding).float()
            held_frac = self._held_in / self._held_steps.clamp(min=1.0)
            self.metrics["held_fraction"] = held_frac
            # assignment, not a sticky OR: the episode-end value is the
            # verdict, logged by the reset machinery
            self._succeeded = (
                (glide_frac >= self.TRACK_FRACTION_MIN)
                & (self._steps >= self.MIN_GLIDE_STEPS)
                & (held_frac >= self.TRACK_FRACTION_MIN)
                & (self._held_steps >= self.MIN_HELD_STEPS)
            )

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self._final[env_ids] = self.pose_command_b[env_ids, :3].clone()
        start = torch.tensor(self.cfg.start_pos, device=self.device, dtype=self.pose_command_b.dtype)
        self.pose_command_b[env_ids, :3] = start

    def _update_command(self):
        super()._update_command()
        delta = self._final[:, :2] - self.pose_command_b[:, :2]
        dist = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
        step = torch.clamp(dist, max=self.cfg.goal_speed * self._step_dt)
        self.pose_command_b[:, :2] += delta / dist.clamp(min=1e-9) * step

    def glide_complete(self) -> torch.Tensor:
        """True per env once the commanded goal has reached the final goal."""
        delta = self._final[:, :2] - self.pose_command_b[:, :2]
        return torch.linalg.vector_norm(delta, dim=1) < 1e-6

    def _compute_error(self):
        # Refresh the world-frame command like the base does: the debug
        # marker reads pose_command_w, so this line is what makes the goal
        # visibly GLIDE in the viewer and the training clips.
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.robot.data.root_pos_w.torch,
            self.robot.data.root_quat_w.torch,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        # Error and success measure the FINAL target, not the gliding one.
        des_pos_w, _ = combine_frame_transforms(
            self.robot.data.root_pos_w.torch, self.robot.data.root_quat_w.torch, self._final
        )
        position_error = torch.linalg.vector_norm(des_pos_w - self._object.data.root_pos_w.torch, dim=1)
        quat = self._object.data.root_quat_w.torch
        up = 1.0 - 2.0 * (quat[:, 0] * quat[:, 0] + quat[:, 1] * quat[:, 1])
        tilt = torch.acos(up.clamp(-1.0, 1.0))
        return position_error, tilt


@configclass  # noqa: F405
class MovingPoseCommandCfg(UniformPoseCommandCfg):  # noqa: F405
    """Cfg for :class:`MovingGoalCommand`: the ranges sample the FINAL goal;
    the command itself starts at ``start_pos`` and walks there."""

    class_type: type = MovingGoalCommand
    start_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal_speed: float = 0.08


##
# Actuation latency + first-order lag, the G1 hardware DR
# (contrib/g1_29_dofs/mdp_dr.py): obs -> action -> servo target is not
# instantaneous on the rig (camera frame, inference, driver tick, onboard PD).
##


class DelayedJointPositionAction(JointPositionAction):
    """Joint-position action with a per-episode delay of ``min_delay``..``max_delay``
    control steps (uniform) and a per-episode first-order lag on the applied target.

    applied += beta * (delayed_target - applied), beta resampled per episode.
    The raw action stream (and therefore the last-action observation) is
    untouched: only the target reaching the PD controller is delayed and lagged.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, d = self.num_envs, self.action_dim
        dev = self.device
        # history[:, k] is the processed target from k control steps ago (k = 0: fresh)
        self._history = torch.zeros(n, cfg.max_delay + 1, d, device=dev)
        self._applied = torch.zeros(n, d, device=dev)
        self._delay = torch.zeros(n, dtype=torch.long, device=dev)
        self._beta = torch.ones(n, 1, device=dev)
        self._env_ids = torch.arange(n, device=dev)
        self._default_target = self._offset if isinstance(self._offset, torch.Tensor) else torch.zeros(n, d, device=dev)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self._history = torch.roll(self._history, shifts=1, dims=1)
        self._history[:, 0] = self._processed_actions
        if self.cfg.jitter_per_step:
            # a fresh delay every step, but never further back than the target applied last
            # step (now one slot older): a jittery pipeline repeats a target, it does not
            # un-send one. Beta is re-drawn every step too.
            fresh = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (self.num_envs,), device=self.device)
            self._delay = torch.minimum(fresh, self._delay + 1)
            lo, hi = self.cfg.lag_beta_range
            self._beta = torch.rand(self.num_envs, 1, device=self.device) * (hi - lo) + lo
        delayed = self._history[self._env_ids, self._delay]
        self._applied += self._beta * (delayed - self._applied)
        self._processed_actions[:] = self._applied

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
            n = self.num_envs
        else:
            n = len(env_ids)
        default = self._default_target[env_ids]
        self._history[env_ids] = default.unsqueeze(1)
        self._applied[env_ids] = default
        lo, hi = self.cfg.lag_beta_range
        self._beta[env_ids] = torch.rand(n, 1, device=self.device) * (hi - lo) + lo
        self._delay[env_ids] = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (n,), device=self.device)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):  # noqa: F405
    class_type: type = DelayedJointPositionAction
    min_delay: int = 0
    max_delay: int = 2
    """Per-episode action delay, uniform over min_delay..max_delay control steps (33 ms each)."""
    lag_beta_range: tuple[float, float] = (0.5, 1.0)
    """First-order lag coefficient range; 1.0 = no lag."""
    jitter_per_step: bool = False
    """Re-draw the delay (never reaching back past last step's target) and beta at every
    control step instead of once per episode."""


def command_profile_fault(env, action_name: str = "arm_action") -> torch.Tensor:
    """End a world whose arm could not issue a valid command."""
    term = env.action_manager.get_term(action_name)
    fault = getattr(term, "_cmd_fault", None)
    if fault is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    return fault


class FirmwareJointPositionAction(JointPositionAction):
    """Joint-position action shaped like the Trossen Arm Controller's move law.

    The controller receives one goal per control period with a goal_time of N periods and, in
    its linear branch, moves the planned position a fraction 1/N of the remaining distance to
    the goal each period. The PD target for a period is that period's end point, with the
    move's velocity as the velocity target. N is drawn per episode from ``goal_time_periods``.
    ``delay_substeps`` holds the previous period's target for that many physics substeps at the
    start of each period (the transport delay); it is dropped automatically when the physics
    backend steps the whole period at once, since then a substep is the period.
    """

    cfg: FirmwareJointPositionActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, d = self.num_envs, self.action_dim
        dev = self.device
        self._default_target = self._offset if isinstance(self._offset, torch.Tensor) else torch.zeros(n, d, device=dev)
        self._planned = torch.zeros(n, d, device=dev)
        self._target = torch.zeros(n, d, device=dev)
        self._target_prev = torch.zeros(n, d, device=dev)
        self._vel = torch.zeros(n, d, device=dev)
        self._vel_prev = torch.zeros_like(self._vel) if cfg.cmd_brake or cfg.delay_velocity else None
        self._beta = torch.full((n, 1), 1.0 / cfg.goal_time_periods[0], device=dev)
        self._period = float(env.step_dt)
        self._delay_substeps = (
            cfg.delay_substeps if cfg.delay_s is None else max(0, round(cfg.delay_s / float(env.physics_dt)))
        )
        # delay_range_s: each episode draws its own delay, in whole physics substeps
        self._delay_env = None
        if cfg.delay_range_s is not None:
            dt = float(env.physics_dt)
            self._delay_lo = max(0, round(cfg.delay_range_s[0] / dt))
            self._delay_hi = max(self._delay_lo, round(cfg.delay_range_s[1] / dt))
            self._delay_env = torch.full((n, 1), self._delay_lo, dtype=torch.long, device=dev)
        self._substep = 0
        self._applies_per_step = 0
        self._cmd = torch.zeros(n, d, device=dev)  # the rate-limited command, as the rig's deploy loop sends it
        self._q_last = torch.zeros(n, d, device=dev)  # the joints' positions at the last command
        self._cmd_move = torch.zeros(n, d, device=dev)  # the command's own move over the last period
        self._cmd_fault = torch.zeros(n, dtype=torch.bool, device=dev)
        if cfg.shared_gripper and (d != 2 or cfg.binary or cfg.relative_step or cfg.cmd_vel_cap):
            raise ValueError("A shared gripper requires two absolute continuous carriage targets")
        self._gripper_goal = None
        # Read-only feedback for the slow rig reward. The command law is unchanged.
        self._peak_speed = torch.zeros_like(self._vel) if cfg.cmd_brake else None
        if cfg.cmd_brake:
            limits = (self._period, cfg.cmd_vel_cap, cfg.cmd_acc_cap, cfg.cmd_lead)
            if not all(math.isfinite(x) and x > 0.0 for x in limits):
                raise ValueError("Braking requires finite positive period, speed, acceleration and lead")
            if min(cfg.cmd_vel_cap * self._period, cfg.cmd_acc_cap * self._period**2) <= 1e-6:
                raise ValueError("Arm command increments are too small for float32 braking")
            if cfg.plan_from_measured:
                raise ValueError("Braking requires the firmware plan to start from the previous plan")
            # The tighter action clip applies to goals. A reset outside that clip can move gently inward.
            self._cmd_hard = self._asset.data.joint_pos_limits.torch[:, self._joint_ids].clone()
            lower, upper = self._cmd_hard.unbind(-1)
            if not bool(torch.isfinite(self._cmd_hard).all() & (lower < upper).all()):
                raise ValueError("Arm braking requires finite, ordered joint bounds")
        self._rel_goal = (
            self._default_target.clone() if self._default_target.dim() == 2 else torch.zeros(n, d, device=dev)
        )
        self._cmd_fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self._closed = torch.zeros(n, 1, dtype=torch.bool, device=dev)  # the binary term's latched state
        self._zone_body = None
        if cfg.cmd_zone_body is not None:
            ids, names = self._asset.find_bodies(cfg.cmd_zone_body)
            near, far = cfg.cmd_zone_radii
            if len(ids) != 1 or not 0.0 <= near < far or not 0.0 < cfg.cmd_zone_scale <= 1.0:
                raise ValueError(f"cmd zone: bodies {names}, radii {cfg.cmd_zone_radii}, scale {cfg.cmd_zone_scale}")
            self._zone_body = ids[0]
            self._zone_point = torch.tensor(cfg.cmd_zone_point, dtype=torch.float32, device=dev)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        goal = self._processed_actions
        if self.cfg.shared_gripper:
            # The rig driver sends the mean of the two clipped carriage targets.
            # Match it before firmware interpolation. PPO still supplies both raw actions.
            self._gripper_goal = goal.mean(dim=1, keepdim=True)
            goal = self._gripper_goal.expand_as(goal)
        if self.cfg.binary:
            # one open/close decision for the whole term, latched: it closes when the mean action falls below
            # -binary_latch_close (-binary_latch if unset), opens when it rises above +binary_latch, and otherwise
            # keeps its state, so a mean near zero does not chatter with the policy's noise (binary_latch 0 is the
            # plain sign of the mean action)
            close = self.latch_decision(actions)
            self._closed[:] = close
            goal = torch.where(
                close, torch.full_like(goal, self.cfg.binary_close), torch.full_like(goal, self.cfg.binary_open)
            )
            self._processed_actions[:] = goal
        if self.cfg.relative_step > 0.0:
            # relative actions: the target moves from its previous value by at most relative_step per step
            goal = self._rel_goal + torch.clamp(actions, -1.0, 1.0) * self.cfg.relative_step
            # the integrated target stays within cmd_lead of the measured joints, so a blocked joint does not wind it up
            q = self._asset.data.joint_pos.torch[:, self._joint_ids]
            goal = torch.minimum(torch.maximum(goal, q - self.cfg.cmd_lead), q + self.cfg.cmd_lead)
            clip = getattr(self, "_clip", None)
            if clip is not None:
                goal = torch.clamp(goal, min=clip[:, :, 0], max=clip[:, :, 1])
            self._rel_goal[:] = goal
            self._processed_actions[:] = goal
        if self.cfg.cmd_vel_cap > 0.0:
            goal = self._limit_command(goal)
        self._target_prev[:] = self._target
        if self._vel_prev is not None:
            self._vel_prev[:] = self._vel
        if self.cfg.plan_from_measured:
            # re-plan each period from where the joints are, not from the previous plan
            self._planned[:] = self._asset.data.joint_pos.torch[:, self._joint_ids]
        move = (goal - self._planned) * self._beta
        self._planned += move
        self._target[:] = self._planned
        self._vel[:] = move / self._period
        self._processed_actions[:] = self._planned
        self._applies_per_step = self._substep
        self._substep = 0

    def latch_decision(self, actions: torch.Tensor, closed: torch.Tensor | None = None) -> torch.Tensor:
        """The state (closed: True) the binary term's latch takes on ``actions`` from ``closed``, by default its
        present state."""
        mean = actions.mean(dim=1, keepdim=True)
        close_at = self.cfg.binary_latch if self.cfg.binary_latch_close is None else self.cfg.binary_latch_close
        state = self._closed if closed is None else closed
        return torch.where(mean < -close_at, True, torch.where(mean > self.cfg.binary_latch, False, state))

    def _limit_command(self, goal: torch.Tensor) -> torch.Tensor:
        """Limit command increments to cmd_vel_cap * period and lead to cmd_lead.

        The legacy rule references measured motion. With cmd_brake, successive command
        increments differ by at most cmd_acc_cap * period**2, including startup from rest.
        Brake toward the lead-limited target and latch a fault on an infeasible step.
        The matching robot-side law is in scripts/deploy/rig_command_profile.py."""
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        fresh = self._cmd_fresh
        self._cmd[fresh] = q[fresh]
        self._q_last[fresh] = q[fresh]
        self._cmd_move[fresh] = 0.0
        self._cmd_fresh[:] = False
        step = self.cfg.cmd_vel_cap * self._period
        if self._zone_body is not None:
            # the cap shrinks with the zone body's distance to the zone's centre, so a command that comes in at full
            # speed arrives slowly; the distance is the body's own, which a deploy loop has from the joints it reads
            near, far = self.cfg.cmd_zone_radii
            pos = self._asset.data.body_pos_w.torch[:, self._zone_body] - self._env.scene.env_origins
            away = ((torch.linalg.norm(pos - self._zone_point, dim=1, keepdim=True) - near) / (far - near)).clamp(
                0.0, 1.0
            )
            step = step * (self.cfg.cmd_zone_scale + (1.0 - self.cfg.cmd_zone_scale) * away)
        if self.cfg.cmd_brake:
            hard_lo, hard_hi = self._cmd_hard.unbind(-1)
            lo = torch.maximum(hard_lo, q - self.cfg.cmd_lead)
            hi = torch.minimum(hard_hi, q + self.cfg.cmd_lead)
            left = torch.clamp(goal, lo, hi) - self._cmd
            # Reserve float32 roundoff in the transmitted step and the stopping distance.
            vmax = self.cfg.cmd_vel_cap * self._period
            accel = self.cfg.cmd_acc_cap * self._period**2
            dv, brake = accel - 2.5e-7, accel - 7.5e-7
            # n discrete moves starting at m cover n*m - n*(n-1)*brake/2.
            n = torch.ceil((torch.sqrt(1.0 + 8.0 * left.abs() / brake) - 1.0) * 0.5).clamp_min(1.0)
            reach = torch.clamp(left.abs() / n + (n - 1.0) * (0.5 * brake), max=step)
            desired = torch.clamp(left, -reach, reach)
            move = self._cmd_move + torch.clamp(desired - self._cmd_move, -dv, dv)
            move = torch.clamp(move, -vmax + 2.5e-7, vmax - 2.5e-7)
            cmd = torch.clamp(self._cmd + move, lo, hi)
            actual = cmd - self._cmd
            # Allow an encoder just outside the hard stop by at most one startup increment.
            # The command itself must stay inside both the hard stop and the lead envelope.
            bad = (
                ~torch.isfinite(self.raw_actions)
                | ~torch.isfinite(goal)
                | ~torch.isfinite(q)
                | ~torch.isfinite(actual)
                | (q < hard_lo - accel)
                | (q > hard_hi + accel)
                | (lo > hi)
                | (actual.abs() > vmax)
                | ((actual - self._cmd_move).abs() > accel)
            )
            self._cmd_fault |= bad.any(dim=1)
            # Hold only for the faulted world's last simulation step. The runtime refuses to send.
            hold = torch.clamp(torch.nan_to_num(self._cmd), hard_lo, hard_hi)
            cmd = torch.where(self._cmd_fault[:, None], hold, cmd)
            self._cmd_move[:] = torch.where(self._cmd_fault[:, None], 0.0, actual)
            self._q_last[:] = q
            self._cmd[:] = cmd
            return cmd
        qd = self._asset.data.joint_vel.torch[:, self._joint_ids]
        move = torch.clamp(goal - self._cmd, -step, step)
        # the joint's motion over the last period: its velocity reading at this instant times the period, or, with
        # cmd_acc_from_motion, the change of its position reading since the last command
        motion = (q - self._q_last) if self.cfg.cmd_acc_from_motion else qd * self._period
        self._q_last[:] = q
        if self.cfg.cmd_acc_cap > 0.0:
            prev = torch.clamp(motion, -step, step)
            dv = self.cfg.cmd_acc_cap * self._period * self._period
            move = prev + torch.clamp(move - prev, -dv, dv)
        cmd = self._cmd + move
        cmd = torch.minimum(torch.maximum(cmd, q - self.cfg.cmd_lead), q + self.cfg.cmd_lead)
        self._cmd[:] = cmd
        return cmd

    def apply_actions(self):
        if self._peak_speed is not None:
            speed = self._asset.data.joint_vel.torch[:, self._joint_ids].abs()
            if self._substep == 0:
                self._peak_speed.copy_(speed)
            else:
                torch.maximum(self._peak_speed, speed, out=self._peak_speed)
        delay_env = self._delay_env
        if self.cfg.delay_like is not None:
            delay_env = self._env.action_manager.get_term(self.cfg.delay_like)._delay_env
        if delay_env is not None and self._applies_per_step > 1:
            waiting = self._substep < delay_env
            target = torch.where(waiting, self._target_prev, self._target)
            velocity = torch.where(waiting, self._vel_prev, self._vel) if self._vel_prev is not None else self._vel
        else:
            delayed = (
                delay_env is None
                and self._delay_substeps > 0
                and self._applies_per_step > 1
                and self._substep < self._delay_substeps
            )
            target = self._target_prev if delayed else self._target
            velocity = self._vel_prev if delayed and self._vel_prev is not None else self._vel
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
        self._asset.set_joint_velocity_target(velocity, joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
            n = self.num_envs
        else:
            n = len(env_ids)
        default = self._default_target[env_ids]
        # the firmware's plan starts where the joints stand, as a drive holding its position does: started at the
        # term's offset, an episode whose start pose is away from the offset would begin with the drive target there,
        # a move the command limiter never sees
        start = self._asset.data.joint_pos.torch[env_ids][:, self._joint_ids]
        self._planned[env_ids] = start
        self._target[env_ids] = start
        self._target_prev[env_ids] = start
        self._vel[env_ids] = 0.0
        if self._vel_prev is not None:
            self._vel_prev[env_ids] = 0.0
        self._cmd_fresh[env_ids] = True
        self._cmd_fault[env_ids] = False
        if self._peak_speed is not None:
            self._peak_speed[env_ids] = 0
        self._rel_goal[env_ids] = default
        if self.cfg.binary:
            # the latch starts as the episode starts: closed if the joints stand nearer the closed goal than the open
            q = self._asset.data.joint_pos.torch[env_ids][:, self._joint_ids].mean(dim=1, keepdim=True)
            self._closed[env_ids] = q < 0.5 * (self.cfg.binary_open + self.cfg.binary_close)
        if self._delay_env is not None:
            self._delay_env[env_ids] = torch.randint(self._delay_lo, self._delay_hi + 1, (n, 1), device=self.device)
        lo, hi = self.cfg.goal_time_periods
        periods = torch.rand(n, 1, device=self.device) * (hi - lo) + lo
        self._beta[env_ids] = 1.0 / periods.clamp(min=1.0)


@configclass
class FirmwareJointPositionActionCfg(JointPositionActionCfg):  # noqa: F405
    class_type: type = FirmwareJointPositionAction
    goal_time_periods: tuple[float, float] = (3.0, 3.0)
    """Per-episode goal_time in control periods; the plan moves 1/N of the remaining error per period."""
    delay_velocity: bool = False
    """Delay the firmware velocity together with its matching position target."""
    delay_substeps: int = 1
    """Physics substeps at the start of each period during which the previous target still applies."""
    delay_s: float | None = None
    """The same delay in seconds. When set it replaces ``delay_substeps`` with the nearest whole number of physics
    substeps, so the delay does not change with the physics step."""
    delay_range_s: tuple[float, float] | None = None
    """Per-episode delay, uniform over the whole physics substeps between these two [s]; replaces ``delay_s`` and
    ``delay_substeps``."""
    delay_like: str | None = None
    """The action term whose per-episode delay this term shares (one command carries every joint's target)."""
    plan_from_measured: bool = False
    """Start each period's move from the measured joint positions instead of the previous period's plan."""
    cmd_vel_cap: float = 0.0
    """Deploy-loop command speed cap [rad/s] applied to the policy's targets; 0 disables the command shaping."""
    cmd_acc_cap: float = 0.0
    """Deploy-loop command acceleration cap [rad/s^2]; 0 disables it."""
    cmd_acc_from_motion: bool = False
    """The acceleration cap reads the joint's motion over the last period from its positions at the two commands
    instead of from its velocity at the instant of the command, which also carries the joint's motion within the
    period."""
    cmd_brake: bool = False
    """The shaped command slows down in time to end on the target, and the acceleration cap bounds the change of
    the command's own move instead of its difference from the joint's measured motion (needs ``cmd_acc_cap``)."""
    cmd_lead: float = 0.3
    """Largest lead of the shaped command over the measured position [rad]."""
    cmd_zone_body: str | None = None
    """A body of the asset whose distance to ``cmd_zone_point`` scales the command speed cap; None keeps it whole."""
    cmd_zone_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """The zone's centre in the env frame [m]."""
    cmd_zone_radii: tuple[float, float] = (0.0, 1.0)
    """The body's distance to the centre [m] up to which the cap is ``cmd_zone_scale`` x ``cmd_vel_cap``, and from
    which it is whole; linear in between."""
    cmd_zone_scale: float = 1.0
    """Fraction of ``cmd_vel_cap`` in force at the zone's centre."""
    relative_step: float = 0.0
    """Relative actions: each step the target moves by the action (clamped to [-1, 1]) times this [rad];
    the target starts at the default pose every episode. 0 = absolute targets."""
    shared_gripper: bool = False
    """Drive both simulated carriages with the mean of their clipped targets."""
    binary: bool = False
    """Binary open/close (Isaac Lab lift's gripper): the sign of the mean action picks ``binary_close`` or
    ``binary_open`` as every joint's goal, which the move law then approaches."""
    binary_open: float = 0.044
    """Goal of every joint when open [m]."""
    binary_latch: float = 0.0
    """Half-width of the binary decision's dead band, in action units: the term changes state only when the mean
    action leaves it, and starts each episode in the state its joints are in. 0 = the sign of the mean action."""
    binary_latch_close: float | None = None
    """The closing side of the dead band when it differs from the opening side: a task that never has to let go
    closes on a smaller action than it opens on, so a grasp is tried readily and a hold is not lost to noise."""
    binary_close: float = 0.0
    """Goal of every joint when closed [m]; a force-limited drive then presses the object with its limit."""


class TeacherGripperMemory:
    """A teacher's own view of a latched binary gripper in a rollout that the student drives.

    Such a teacher changes the latch by an action a step beyond a threshold and then rests in the dead band, and
    it reads its last action: the gripper columns of that observation are its memory of the state it commanded.
    Two things follow for a distillation. The raw gripper action is no target for a regression: its mean over the
    states the student cannot tell apart stays inside the dead band, and the student never changes the latch. And
    in a rollout the env's last action is the student's, so whatever the student writes on the gripper reaches the
    teacher as a memory it never had.

    This object keeps, per env, the teacher's last raw gripper actions (as many as the teacher's observation
    holds of the last action) and the latch state its actions would have set since the episode's start (from the
    env's latch state there). Called with the teacher and the observations, it hands the teacher its own last
    gripper actions in place of the env's, and returns the teacher's actions with the gripper columns as the
    student's target: the state the teacher commanded, written ``margin`` beyond the threshold that sets it. The
    student's mean then crosses a threshold wherever one state outweighs the other, and the student's own gripper
    outputs never reach the teacher."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        margin: float,
        obs_group: str = "policy",
        obs_term: str = "actions",
        term_name: str = "gripper_action",
    ):
        am, om = env.action_manager, env.observation_manager
        names = list(am.active_terms)
        self._env, self._term, self._group = env, am.get_term(term_name), obs_group
        cfg = self._term.cfg
        if not getattr(cfg, "binary", False) or cfg.binary_latch <= 0.0:
            raise ValueError(f"action term '{term_name}' has no latch")
        k = names.index(term_name)
        self._g0 = sum(am.action_term_dim[:k])
        self._g1 = self._g0 + am.action_term_dim[k]
        width = self._g1 - self._g0
        group_cfg = getattr(om.cfg, obs_group)
        # the group's history of a term is one block, oldest step first
        self._slots = max(int(group_cfg.history_length or 0), 1)
        if not om.group_obs_concatenate[obs_group] or (self._slots > 1 and not group_cfg.flatten_history_dim):
            raise ValueError(f"observation group '{obs_group}' must be one flat vector")
        terms = list(om.active_terms[obs_group])
        sizes = [math.prod(d) for d in om.group_obs_term_dim[obs_group]]
        t = terms.index(obs_term)
        if sizes[t] != self._slots * am.total_action_dim:
            raise ValueError(f"observation term '{obs_term}' is not the action vector over the group's history")
        block = sum(sizes[:t])
        self._cols = torch.tensor(
            [block + slot * am.total_action_dim + self._g0 + j for slot in range(self._slots) for j in range(width)],
            dtype=torch.long,
            device=env.device,
        )
        close_at = cfg.binary_latch if cfg.binary_latch_close is None else cfg.binary_latch_close
        self._closed_target, self._open_target = -(close_at + margin), cfg.binary_latch + margin
        self._raw = torch.zeros(env.num_envs, self._slots, width, device=env.device)
        self._closed = self._term._closed.clone()

    def resync(self) -> None:
        """Take the env's present latch state and the last actions in its observation as the teacher's own:
        another controller drove the episode up to here."""
        self._raw[:] = self._env.obs_buf[self._group][:, self._cols].reshape(self._raw.shape)
        self._closed[:] = self._term._closed

    def __call__(self, teacher, obs) -> torch.Tensor:
        fresh = self._env.episode_length_buf == 0
        self._raw[fresh] = 0.0
        self._closed[fresh] = self._term._closed[fresh]
        seen = obs.copy()
        group = obs[self._group].clone()
        group[:, self._cols] = self._raw.reshape(group.shape[0], -1)
        seen[self._group] = group
        actions = teacher(seen).detach().clone()
        newest = actions[:, self._g0 : self._g1]
        self._raw[:] = torch.roll(self._raw, -1, dims=1)
        self._raw[:, -1] = newest
        self._closed[:] = self._term.latch_decision(newest, self._closed)
        actions[:, self._g0 : self._g1] = torch.where(self._closed, self._closed_target, self._open_target)
        return actions


def ramp_event_range(
    env: ManagerBasedRLEnv,
    env_ids,
    event_name: str,
    param: str,
    start_range: tuple[float, float],
    end_range: tuple[float, float],
    start_step: int,
    end_step: int,
) -> float:
    """Curriculum: move an event term's ``param`` range linearly from ``start_range``
    to ``end_range`` between ``start_step`` and ``end_step`` (env steps). Returns the
    interpolation fraction for the logs. The event reads its params at call time, so a
    reset-mode event draws from the current range every episode."""
    step = env.common_step_counter
    frac = min(max((step - start_step) / max(end_step - start_step, 1), 0.0), 1.0)
    lo = start_range[0] + frac * (end_range[0] - start_range[0])
    hi = start_range[1] + frac * (end_range[1] - start_range[1])
    env.event_manager.get_term_cfg(event_name).params[param] = (lo, hi)
    return frac


##
# Reach unit test (Marco, 2026-09-11): the end effector from home to a fixed point
# above the table centre. The hardware smoke test of the whole deploy chain (driver,
# units, caps, latency) with rig-observable inputs only.
##


def constant_target(env: ManagerBasedRLEnv, target: tuple[float, float, float]) -> torch.Tensor:
    return torch.tensor(target, device=env.device, dtype=torch.float32).expand(env.num_envs, 3)


def _ee_distance(env, target) -> torch.Tensor:
    """Distance from the gripper's fingertip midpoint (the ee_frame sensor's TCP) to a point
    in the env frame."""
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0, :] - env.scene.env_origins
    t = torch.tensor(target, device=ee.device, dtype=ee.dtype)
    return torch.linalg.vector_norm(ee - t, dim=-1)


class ee_progress(ManagerTermBase):
    """Metres of approach to the target per step, clipped to +-``clip``: dense income for
    every centimetre the capped arm closes on the point, from wherever it starts (a
    kernel alone is flat far from the target and a slow arm never stumbles into range).
    The first step after a reset pays nothing."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.full((env.num_envs,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._prev[env_ids] = float("nan")

    def __call__(self, env: ManagerBasedRLEnv, target: tuple[float, float, float], clip: float = 0.05) -> torch.Tensor:
        d = _ee_distance(env, target)
        progress = torch.nan_to_num(self._prev - d, nan=0.0).clamp(-clip, clip)
        self._prev = d
        return progress


def ee_to_point(env: ManagerBasedRLEnv, std: float, target: tuple[float, float, float]) -> torch.Tensor:
    """1 - tanh(|ee - target| / std), the end effector in the env frame."""
    return 1.0 - torch.tanh(_ee_distance(env, target) / std)


def ee_at_point(env: ManagerBasedRLEnv, target: tuple[float, float, float], tol: float) -> torch.Tensor:
    """1 while the end effector is within ``tol`` of the target."""
    return (_ee_distance(env, target) < tol).float()


def joint_speed_over_l2(
    env: ManagerBasedRLEnv, limit: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sum over the selected joints of (|qd| - limit)^2 where the speed exceeds ``limit``, zero below it.

    Free below the limit, so slow motion costs nothing; quadratic and unclipped above it, so a fast
    swing costs more the faster it is, which a bounded hinge cannot express."""
    asset = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return _finite(torch.sum(torch.clamp(torch.abs(qd) - limit, min=0.0) ** 2, dim=1))


def arm_peak_speed_over_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize each arm joint's peak excess speed once per control period."""
    arm = env.action_manager.get_term("arm_action")
    # apply_actions samples before each available physics step. Include the last
    # step's result here, including on backends that step a whole period at once.
    speed = arm._asset.data.joint_vel.torch[:, arm._joint_ids].abs()
    if arm._peak_speed is not None:
        speed = torch.maximum(speed, arm._peak_speed)
    return _finite((speed - arm.cfg.cmd_vel_cap).clamp_min(0).square().sum(dim=1))


def arm_command_speed_over_l2(env: ManagerBasedRLEnv, limit: float, term_name: str = "arm_action") -> torch.Tensor:
    """Sum over the arm joints of (|commanded target speed| - limit)^2 where it exceeds ``limit``.

    The commanded speed is the change of the policy's joint target over one control step: a quantity the
    policy observes through its last action and that is identical in sim and on the rig, unlike the
    measured joint velocity."""
    term = env.action_manager.get_term(term_name)
    n = term.action_dim
    delta = env.action_manager.action[:, :n] - env.action_manager.prev_action[:, :n]
    speed = torch.abs(delta * term._scale) / env.step_dt
    return _finite(torch.sum(torch.clamp(speed - limit, min=0.0) ** 2, dim=1))


def randomize_grip_force(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    force_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Draw the force limit of the gripper's carriage drives [N], one value per env for the joints of ``asset_cfg``.
    A stiff position drive stopped short of its target by an object presses it with this limit, so the draw is the
    squeeze of the episode's grasp. Uniform over ``force_range``."""
    asset = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_ids = list(range(asset.num_joints))
    low, high = force_range
    force = low + (high - low) * torch.rand(env_ids.shape[0], 1, device=env.device)
    asset.write_joint_effort_limit_to_sim_index(
        limits=force.expand(-1, len(joint_ids)).contiguous(), joint_ids=joint_ids, env_ids=env_ids
    )
