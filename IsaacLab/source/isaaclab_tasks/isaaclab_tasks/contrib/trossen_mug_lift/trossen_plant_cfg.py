# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The mug lift on the identified Trossen plant (Marco, 2026-11-11): the campaign's lift, unchanged in
task, rewards, observations and start curriculum, in the world the rig was identified as.

What changes is the actuation and nothing else: the firmware move law on both action terms, the
gravity-compensated arm, the identified gains and effort limits, joint targets clipped to the rig's
ranges, and the controller's factory velocity limits. Nothing is randomized and there are no cameras.
The mug sits on its one tape-measured mark, as it already does in the campaign task.

Slow by choice, as the reach: arm joint speeds above ``LIFT_SPEED_SLOW`` are charged quadratically,
lightly while the lift is being discovered and then ramped up, so the policy keeps the factory limits
but does not use them.
"""

from __future__ import annotations

import os

from isaaclab.envs import mdp as isaaclab_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ..trossen_mug_slide import mdp as slide_mdp
from ..trossen_mug_slide.trossen_sim2real_cfg import (
    S2R_PLANT,
    _apply_actuation_dr,
    _apply_teacher_dr,
    _pair,
    apply_dev_video_camera,
    apply_rig_gripper,
)
from . import mdp, rig_pick
from . import standard_rewards as std
from .trossen_mug_lift_env_cfg import GRASP_BANK_POSE, MUG_RIM_HEIGHT, MUG_RIM_RADIUS, TrossenMugLiftEnvCfg

# One goal time, the controller's deployed value, instead of a per-episode draw.
LIFT_PLANT_GOAL_TIME_PERIODS = 3.0
# Transport delay of the arm and gripper commands [s]: one substep of the 1/90 s physics the plant model runs at on
# the lift. A task that steps finer hands it to its action terms as ``delay_s`` so its plant keeps the same delay.
# ``S2R_PLANT_DELAY_S`` replaces it, for evaluating a policy on a plant with another delay than it was trained on.
PLANT_TRANSPORT_DELAY_S = float(os.environ.get("S2R_PLANT_DELAY_S", 1 / 90))
# The physics step of the rig-standard board and tree [s] and its substeps per 30 Hz control period.
STANDARD_PHYSICS_DT = 1 / 450
STANDARD_DECIMATION = 15
# The hang's discount, shared by the learner and the task's potential-based term (shaping keeps the optimal policy
# only when it uses the learner's own discount). The hang pays for the seconds after the release, several seconds
# past the arrival at the branch: the horizon 1 / (1 - discount) has to span that, or a threading attempt is worth
# no more than holding the mug beside the branch.
STANDARD_HANG_DISCOUNT = float(os.environ.get("S2R_HANG_DISCOUNT", "0.997"))
if not 0.9 <= STANDARD_HANG_DISCOUNT < 1.0:
    raise ValueError(f"S2R_HANG_DISCOUNT must lie in [0.9, 1), got {STANDARD_HANG_DISCOUNT}")
# The range the hang's action noise (std, in action units) may take, "<floor>,<ceiling>"; the run starts at the
# ceiling. Floor and ceiling equal fix the noise: the task is found under constant exploration. A floor below the
# ceiling lets the learner narrow the noise, which is how a found policy is refined toward the noise-free one that is
# deployed (with RSL_STD_CEILING_SCHEDULE to bring the ceiling down).
STANDARD_HANG_STD_RANGE = tuple(float(v) for v in os.environ.get("S2R_HANG_STD_RANGE", "0.3,0.3").split(","))
if len(STANDARD_HANG_STD_RANGE) != 2 or not 0.0 < STANDARD_HANG_STD_RANGE[0] <= STANDARD_HANG_STD_RANGE[1]:
    raise ValueError(
        f"S2R_HANG_STD_RANGE must be '<floor>,<ceiling>' with 0 < floor <= ceiling, got {STANDARD_HANG_STD_RANGE}"
    )
# Env steps per learning iteration of the hang's runner (its num_steps_per_env): turns a learning iteration into the
# env steps the task's curricula count.
STANDARD_HANG_STEPS_PER_ITERATION = 24


# The actor's inputs. Unset, the actor reads the full state (the ``policy`` group, pad forces and joint velocities
# included). S2R_ACTOR_OBS=rig gives it only what the arm itself supplies; S2R_ACTOR_OBS=rig_pose adds a measured
# object pose. The critic reads the full state either way.
RIG_ACTOR_OBS = os.environ.get("S2R_ACTOR_OBS", "")
if RIG_ACTOR_OBS not in ("", "rig", "rig_pose"):
    raise ValueError(f"S2R_ACTOR_OBS must be rig or rig_pose, got '{RIG_ACTOR_OBS}'")
# Uniform noise per control step on a measured pose: position [m] and quaternion components.
RIG_POSE_NOISE_M = float(os.environ.get("S2R_RIG_POSE_NOISE_M", "0.02"))
RIG_POSE_NOISE_QUAT = float(os.environ.get("S2R_RIG_POSE_NOISE_QUAT", "0.05"))


def apply_rig_actor_observations(cfg, measured_goal: bool = False) -> None:
    """Add the ``rig`` observation group when S2R_ACTOR_OBS asks for it: the policy group's terms the rig supplies.

    Joint positions with the encoders' noise, the goal, the last action and the action anchor, in the policy group's
    order and with its history. No pad forces (the rig has no pad sensor) and no joint velocities (the deployed
    policy is not given them); a held object shows in the history as the carriages stopped short of closed. With
    ``rig_pose`` the object's pose is included with noise, standing for a camera estimate, and with ``measured_goal``
    so is the goal (a goal that follows a tracked body). Call it after the policy group is complete.
    """
    if not RIG_ACTOR_OBS:
        return
    policy = cfg.observations.policy
    with_pose = RIG_ACTOR_OBS == "rig_pose"
    group = ObsGroup(enable_corruption=True, concatenate_terms=True, history_length=policy.history_length)
    for name, term in policy.__dict__.items():
        if not isinstance(term, ObsTerm):
            continue
        if name in ("joint_vel", "contact") or (name in ("object_position", "object_orientation") and not with_pose):
            continue
        setattr(group, name, term.copy())
    group.joint_pos.noise = Unoise(n_min=-STUDENT_JOINT_NOISE, n_max=STUDENT_JOINT_NOISE)
    if with_pose:
        group.object_position.noise = Unoise(n_min=-RIG_POSE_NOISE_M, n_max=RIG_POSE_NOISE_M)
        group.object_orientation.noise = Unoise(n_min=-RIG_POSE_NOISE_QUAT, n_max=RIG_POSE_NOISE_QUAT)
        if measured_goal:
            group.target_object_position.noise = Unoise(n_min=-RIG_POSE_NOISE_M, n_max=RIG_POSE_NOISE_M)
    cfg.observations.rig = group


# The rig student (RIG_STANDARD.md, rule 2), one setup for every rig-standard task: a ``student`` observation group of
# what the arm itself measures, distilled from the task's teacher in the task's world with the arm's plant on its
# brackets. No camera and no tracker: the objects stand on their marks, within the task's placement brackets.
RIG_STUDENT_HISTORY = int(os.environ.get("S2R_STUDENT_HISTORY", "5"))
# The student's plant brackets, per env, wider than the teachers' own: the student has to hold over what the arm's
# identification leaves open. Stiffness and damping of the arm's inner loop as scales of the identified values, the
# firmware's goal time in control periods, and the gripper drive's gains as scales of the rig gripper's.
RIG_STUDENT_ARM_STIFFNESS = _pair("S2R_STUDENT_ARM_KP", (0.5, 1.5))
RIG_STUDENT_ARM_DAMPING = _pair("S2R_STUDENT_ARM_KD", (0.5, 1.5))
RIG_STUDENT_GOAL_TIME_PERIODS = _pair("S2R_STUDENT_GOAL_TIME_PERIODS", (2.5, 4.0))
RIG_STUDENT_GRIPPER_GAINS = (1 / 1.2, 1.2)
# The student's command delay [s], drawn per episode: the plant's transport delay with the rig loop's own latency
# (reading the joints, the policy, the send) on top, neither known to the millisecond.
RIG_STUDENT_DELAY_S = _pair("S2R_STUDENT_DELAY_S", (2 / 450, 9 / 450))
# The student's command limiter reads each joint's motion from its positions at the last two commands, which the rig's
# loop computes from the same two readings; the velocity at the instant of the command also carries the joint's
# motion within the period, which the plant model and the arm do not share.
RIG_STUDENT_ACC_FROM_MOTION = os.environ.get("S2R_STUDENT_ACC_FROM_MOTION", "1") == "1"
# The placement errors (object, tree, rack) the student is distilled under, as a fraction of the task's own: the
# student has no measurement of where the bodies stand, on the rig they stand on taped marks, and beyond what a
# blind grasp absorbs the teacher's actions follow a pose the student cannot read: a wider range adds no skill to
# the student, only targets that differ between states it cannot tell apart. The distillation task applies it
# (scale_placement) and the probes state every evaluation's fraction of the task's own ranges.
RIG_STUDENT_PLACEMENT_SCALE = float(os.environ.get("S2R_STUDENT_PLACEMENT_SCALE", "0.25"))
_PLACEMENT_EVENTS = ("reset_object_position", "reset_tree_pose", "reset_rack_placement")
_PLACEMENT_KEYS = ("pose_range", "shift_m", "yaw_rad")


# The student's gripper target: the latch state the teacher commanded, written this far beyond the threshold that
# sets it [action units] (slide_mdp.TeacherGripperMemory). Negative: the teacher's raw action, read back by the
# teacher as the env's last action.
RIG_STUDENT_GRIPPER_TARGET_MARGIN = float(os.environ.get("S2R_STUDENT_GRIPPER_TARGET_MARGIN", "1.0"))


# The share of a distillation's episodes the teacher drives (through the adapter's targets, under the student's
# action noise). A student that cannot see the bodies fails where the teacher would not, and the teacher's actions
# in those states are recoveries that read the bodies; the teacher's own episodes keep every stage of the task in
# the data whatever the student does, on states where its actions are the ones to copy.
RIG_STUDENT_TEACHER_DRIVEN = float(os.environ.get("S2R_STUDENT_TEACHER_DRIVEN", "0.5"))
# The learning rate at the distillation's last iteration (geometric from the algorithm's own). Each iteration fits
# the student to that iteration's rollouts alone; a rate that ends small leaves a student that is the fit to many
# iterations' rollouts and not to the last one.
RIG_STUDENT_FINAL_LEARNING_RATE = float(os.environ.get("S2R_STUDENT_FINAL_LR", "2e-5"))


def rig_student_teacher_adapter(env):
    """What stands between the teacher and the rig student's distillation loss (None: nothing)."""
    if RIG_STUDENT_GRIPPER_TARGET_MARGIN < 0.0:
        return None
    return slide_mdp.TeacherGripperMemory(env, RIG_STUDENT_GRIPPER_TARGET_MARGIN)


def placement_fraction(cfg, fraction: float | None) -> tuple[float, dict]:
    """Put the task's placement errors at ``fraction`` of the task's own ranges, whatever fraction ``cfg`` already
    runs under (``placement_scale()``, 1 without it); None keeps the cfg's. Returns the fraction now in force and
    the ranges that were rescaled."""
    own = float(cfg.placement_scale()) if hasattr(cfg, "placement_scale") else 1.0
    if fraction is None:
        return own, {}
    if fraction == 0.0:
        return 0.0, scale_placement(cfg, 0.0)
    if own <= 0.0:
        raise ValueError("the cfg's placement errors are already zero: no fraction of the task's own can be restored")
    return fraction, scale_placement(cfg, fraction / own)


def scale_placement(cfg, k: float) -> dict:
    """Scale every placement range of the task's reset events by ``k``; returns the scaled ranges by event and key."""
    scaled = {}
    for name in _PLACEMENT_EVENTS:
        params = getattr(getattr(cfg.events, name, None), "params", None)
        if not isinstance(params, dict):
            continue
        for key in _PLACEMENT_KEYS:
            if key not in params:
                continue
            v = params[key]
            params[key] = {a: (k * lo, k * hi) for a, (lo, hi) in v.items()} if isinstance(v, dict) else k * v
            scaled[f"{name}.{key}"] = params[key]
    return scaled


_GRIPPER_JOINTS = ["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]


def apply_rig_student(cfg, goal: ObsTerm | None = None) -> None:
    """Add the ``student`` observation group and put the arm's plant on the student's brackets.

    The student reads the joint positions relative to the default pose with the encoders' noise, the goal, its own
    last action and the episode's action anchor, each with a ``RIG_STUDENT_HISTORY``-step history, under the term
    names the deploy runtime builds. It has no pad force (no sensor on the rig), no joint velocity (rule 2) and no
    object pose; a held object shows in the history as the carriages stopped short of closed. ``goal`` replaces the
    policy group's goal term where that one follows a body the rig does not track. The ``policy`` group is left as
    the teacher was trained on it.

    The plant, per env, on the student's brackets (RIG_STUDENT_*): the arm's inner-loop stiffness and damping and
    the gripper's as scales of the identified values, and the firmware's goal time in control periods per episode.
    The task's own brackets on its objects and their placement stay as they are.
    """
    policy = cfg.observations.policy
    group = ObsGroup(enable_corruption=True, concatenate_terms=True, history_length=RIG_STUDENT_HISTORY)
    group.joint_pos = ObsTerm(
        func=isaaclab_mdp.joint_pos_rel, noise=Unoise(n_min=-STUDENT_JOINT_NOISE, n_max=STUDENT_JOINT_NOISE)
    )
    group.target_object_position = (
        goal
        if goal is not None
        else ObsTerm(func=policy.target_object_position.func, params=dict(policy.target_object_position.params))
    )
    group.actions = ObsTerm(func=policy.actions.func, clip=(-6.0, 6.0))
    group.action_anchor = ObsTerm(func=std.arm_action_anchor, clip=(-6.0, 6.0))
    cfg.observations.student = group
    for name, joints, stiffness, damping in (
        ("arm_gains", "follower_left_joint_[0-5]", RIG_STUDENT_ARM_STIFFNESS, RIG_STUDENT_ARM_DAMPING),
        ("gripper_gains", _GRIPPER_JOINTS, RIG_STUDENT_GRIPPER_GAINS, RIG_STUDENT_GRIPPER_GAINS),
    ):
        setattr(
            cfg.events,
            name,
            EventTerm(
                func=isaaclab_mdp.randomize_actuator_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=joints),
                    "stiffness_distribution_params": stiffness,
                    "damping_distribution_params": damping,
                    "operation": "scale",
                    "distribution": "log_uniform",
                },
            ),
        )
    for term in (cfg.actions.arm_action, cfg.actions.gripper_action):
        term.goal_time_periods = RIG_STUDENT_GOAL_TIME_PERIODS
    # one command carries the arm's and the carriages' targets: they share the episode's delay
    cfg.actions.arm_action.delay_range_s = RIG_STUDENT_DELAY_S
    cfg.actions.gripper_action.delay_like = "arm_action"
    cfg.actions.arm_action.cmd_acc_from_motion = (
        RIG_STUDENT_ACC_FROM_MOTION and not getattr(cfg.actions.arm_action, "cmd_brake", False)
    )


def apply_standard_step(cfg) -> None:
    """Step ``cfg`` at the rig-standard physics step with the plant's transport delay held in seconds."""
    cfg.sim.dt = STANDARD_PHYSICS_DT
    cfg.decimation = STANDARD_DECIMATION
    cfg.sim.render_interval = STANDARD_DECIMATION
    for name in ("arm_action", "gripper_action"):
        getattr(cfg.actions, name).delay_s = PLANT_TRANSPORT_DELAY_S


# The controller's factory joint velocity limits [rad/s]: the policy is slowed by its reward, not by a cap.
LIFT_PLANT_VELOCITY_LIMITS = {"left_shoulder": 6.283, "left_wrist_pitch": 9.425, "left_wrist_distal": 9.425}
_DYNAMICS_DR_EVENTS = ("mug_material", "mug_mass", "mug_com", "table_material", "arm_gains", "gripper_gains")

# Slow-motion term, the reach's: arm joint speeds above LIFT_SPEED_SLOW rad/s are charged quadratically at
# LIFT_SPEED_W. S2R_LIFT_SPEED_RAMP="<start iter>,<end iter>,<end weight>" moves that weight linearly to the
# end weight between the two iterations, after the lift is discovered; empty = constant weight.
# The end weight is set against this task's income, not the reach's: a joint that would otherwise race to the
# goal settles where the charge's slope equals the income it gives up by arriving later, speed^2 =
# limit^2 + income rate / weight. The reach paid about 4 per second at its goal against a weight of 1; the
# lift pays 30 per second, so the same speed needs 7.5.
LIFT_SPEED_SLOW = float(os.environ.get("S2R_LIFT_SPEED_SLOW", "1.0"))
LIFT_SPEED_W = float(os.environ.get("S2R_LIFT_SPEED_W", "-0.1"))
LIFT_SPEED_RAMP = os.environ.get("S2R_LIFT_SPEED_RAMP", "400,700,-7.5")
STEPS_PER_ITER = 24
# The identified plant scales the arm's inner loop and leaves the gripper at the vendor stiffness, with its
# target clipped at fully closed. Closing on the mug's rim wall then presses with stiffness x wall offset and no
# command can press harder. S2R_LIFT_GRIP_GAIN scales the gripper's stiffness and damping, and with them the
# force of a full close on the rim. An assumption until the rig's closing force on the rim is measured.
LIFT_GRIP_GAIN = float(os.environ.get("S2R_LIFT_GRIP_GAIN", "1.0"))
# The campaign pays its grasp income whenever both pads touch the mug. Two fingers lowered into the cup touch
# it too, closer to the mug's base than any rim pinch, so that pose out-earns a real grasp until the lift's own
# income arrives. "clamp" pays only while the mug wall is between the pads; "contact" is the campaign's test.
LIFT_GRASP_GATE = os.environ.get("S2R_LIFT_GATE", "clamp")
_GATED_TERMS = ("fingers_to_object", "good_finger_contact", "position_tracking", "success")
# The firmware law moves the carriages a third of the way to their target per control period, so the close from
# the banked pre-grasp needs several consecutive closing commands, which zero-mean exploration almost never
# strings together. This share of resets starts at the exact pre-grasp with the gripper's zero-action target at
# fully closed: the policy meets the clamp first and learns to keep it, then to carry it. Training starts only;
# evaluation is from home.
LIFT_CLAMP_BANK_FRACTION = float(os.environ.get("S2R_LIFT_CLAMP_BANK", "0.3"))
# The grasp bank's starts walk back from the pre-grasp to home between these two iterations. The campaign's
# 100 iterations assume the clamp is found almost at once; under the lagged gripper it takes longer, and a
# walk that outruns the policy leaves it with starts it cannot yet solve. S2R_LIFT_ANNEAL="<start iter>,<end iter>".
LIFT_ANNEAL = os.environ.get("S2R_LIFT_ANNEAL", "0,300")
_ARM = SceneEntityCfg("robot", joint_names=["follower_left_joint_[0-5]"])


@configclass
class TrossenMugLiftPlantEnvCfg(TrossenMugLiftEnvCfg):
    """The campaign lift on the identified plant, deterministic world, with the reach's joint-speed term."""

    def __post_init__(self):
        super().__post_init__()
        if S2R_PLANT == "legacy":
            raise ValueError("the plant lift needs the firmware plant: unset S2R_PLANT=legacy")
        # the actuation layer edits the gain events the dynamics set creates; attach the
        # set, shape the plant, then drop every randomizing event
        _apply_teacher_dr(self)
        _apply_actuation_dr(self)
        if os.environ.get("S2R_RIG_PROFILE") == "slow":
            apply_standard_step(self)
            apply_dev_video_camera(self, eye=(-0.02, -1.4, 0.65), lookat=(-0.02, 0.15, 0.02))
            self.episode_length_s = 10.0
            self.commands.object_pose.resampling_time_range = (10.0, 10.0)
            self.rewards.early_termination.params["term_keys"].append("command_fault")
        for name in _DYNAMICS_DR_EVENTS:
            setattr(self.events, name, None)
        for term in (self.actions.arm_action, self.actions.gripper_action):
            term.goal_time_periods = (LIFT_PLANT_GOAL_TIME_PERIODS, LIFT_PLANT_GOAL_TIME_PERIODS)
        for name, limit in LIFT_PLANT_VELOCITY_LIMITS.items():
            self.scene.robot.actuators[name].velocity_limit_sim = limit
        gripper = self.scene.robot.actuators["left_gripper"]
        gripper.stiffness = float(gripper.stiffness) * LIFT_GRIP_GAIN
        gripper.damping = float(gripper.damping) * LIFT_GRIP_GAIN
        self.observations.policy.enable_corruption = False
        if rig_pick.enabled() and not isinstance(self, TrossenMugLiftStdEnvCfg):
            # Every training episode starts at home. Keep the open pose
            # available to the explicit --pregrasp diagnostic only.
            self.curriculum.grow_approach = None
            self.events.randomize_arm_start = None
            self.events.reset_arm_clamp_bank = None
            self.events.reset_arm_grasp_bank.params.update(
                bank_fraction=0.0, pose=_deep_bank_pose(LIFT_GRASP_DEPTH)
            )
            self.commands.object_pose.class_type = mdp.RigDeliveryCommand
            self.scene.pad_object_contact.track_contact_points = True
            self.rewards = RimPickRewardsCfg()
            cost = float(os.environ.get("S2R_LIFT_WIDE_GRASP_COST", rig_pick.GRASP_BONUS))
            if not 0.0 <= cost < float("inf"):
                raise ValueError("S2R_LIFT_WIDE_GRASP_COST must be finite and nonnegative")
            self.rewards.pickup.params["wide_grasp_cost"] = cost
            if rig_pick.shared_gripper():
                self.actions.gripper_action.shared_gripper = True
                # Preserve the observation layout of the shared-gripper checkpoints.
                self.observations.policy.arm_anchor = ObsTerm(func=std.arm_action_anchor)
                self.observations.policy.grip_anchor = ObsTerm(
                    func=std.arm_action_anchor, params={"action_name": "gripper_action"}
                )
            return

        self.rewards.joint_speed = RewTerm(
            func=slide_mdp.joint_speed_over_l2,
            weight=LIFT_SPEED_W,
            params={"limit": LIFT_SPEED_SLOW, "asset_cfg": _ARM},
        )
        if LIFT_SPEED_RAMP:
            start_it, end_it, end_w = (float(x) for x in LIFT_SPEED_RAMP.split(","))
            self.curriculum.joint_speed_ramp = CurrTerm(
                func=slide_mdp.ramp_reward_weight,
                params={
                    "term_name": "joint_speed",
                    "start_weight": LIFT_SPEED_W,
                    "end_weight": end_w,
                    "start_step": int(start_it * STEPS_PER_ITER),
                    "end_step": int(end_it * STEPS_PER_ITER),
                },
            )
        for name in _GATED_TERMS:
            getattr(self.rewards, name).params["gate"] = LIFT_GRASP_GATE
        anneal_start, anneal_end = (float(x) for x in LIFT_ANNEAL.split(","))
        self.curriculum.grow_approach.params["start_step"] = int(anneal_start * STEPS_PER_ITER)
        self.curriculum.grow_approach.params["end_step"] = int(anneal_end * STEPS_PER_ITER)
        if LIFT_CLAMP_BANK_FRACTION > 0.0:
            # declared after the grasp bank: it takes its share of the worlds last and leaves the rest untouched
            self.events.reset_arm_clamp_bank = EventTerm(
                func=mdp.reset_arm_reverse_curriculum,
                mode="reset",
                params={
                    "pose": dict(GRASP_BANK_POSE),
                    "bank_fraction": LIFT_CLAMP_BANK_FRACTION,
                    "noise": 0.0,
                    "alpha_min": 1.0,
                    "gripper_offset": 0.0,
                    "write_home": False,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            )


@configclass
class TrossenMugLiftPlantEnvCfg_PLAY(TrossenMugLiftPlantEnvCfg):
    """Evaluation as on the rig: every episode from home, no reset bank."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.grow_approach = None
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        if getattr(self.events, "reset_arm_clamp_bank", None) is not None:
            self.events.reset_arm_clamp_bank.params["bank_fraction"] = 0.0


# Uniform noise on the student's joint readings [rad, m]: the rig's encoders against the sim's joints.
STUDENT_JOINT_NOISE = float(os.environ.get("S2R_LIFT_STUDENT_JOINT_NOISE", "0.005"))


@configclass
class TrossenMugLiftPlantDistillEnvCfg(TrossenMugLiftPlantEnvCfg):
    """Distillation stage for the rig: the teacher's world plus a ``student`` group of what the rig measures.

    The ``policy`` group stays as trained, the teacher reads it. The student sees the joint positions relative
    to the default pose, the fixed goal and its own last action, with a 5-step history, under the term names
    the deploy runtime builds. It has no pad contact (no force sensor on the rig), no mug pose (no tracker; the
    mug sits on its one mark) and no joint velocity (the measured-velocity input drove the rig's closed-loop
    wobble); a held mug shows in the history as the carriages stopped open on the rim.
    """

    def __post_init__(self):
        super().__post_init__()
        policy = self.observations.policy

        @configclass
        class StudentObsCfg(ObsGroup):
            joint_pos = ObsTerm(
                func=isaaclab_mdp.joint_pos_rel, noise=Unoise(n_min=-STUDENT_JOINT_NOISE, n_max=STUDENT_JOINT_NOISE)
            )
            target_object_position = ObsTerm(
                func=policy.target_object_position.func, params=dict(policy.target_object_position.params)
            )
            actions = ObsTerm(func=policy.actions.func, clip=(-6.0, 6.0))

            def __post_init__(self):
                self.enable_corruption = True
                self.concatenate_terms = True
                self.history_length = 5

        self.observations.student = StudentObsCfg()
        if os.environ.get("S2R_RIG_PROFILE") == "slow":
            # The student has no way to observe the per-reset arm and gripper offsets
            # of grasp-bank starts. Distill the actual home-only deployment task.
            self.curriculum = None
            self.events.randomize_arm_start = None
            self.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
            if getattr(self.events, "reset_arm_clamp_bank", None) is not None:
                self.events.reset_arm_clamp_bank.params["bank_fraction"] = 0.0

    def teacher_driven_fraction(self) -> float:
        return RIG_STUDENT_TEACHER_DRIVEN if self.actions.arm_action.cmd_brake else 0.0

    def final_learning_rate(self) -> float | None:
        return RIG_STUDENT_FINAL_LEARNING_RATE if self.actions.arm_action.cmd_brake else None


@configclass
class TrossenMugLiftPlantDistillEnvCfg_PLAY(TrossenMugLiftPlantDistillEnvCfg):
    """Evaluation as on the rig: every episode from home, no reset bank."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        if getattr(self.events, "reset_arm_clamp_bank", None) is not None:
            self.events.reset_arm_clamp_bank.params["bank_fraction"] = 0.0


# ---------------------------------------------------------------------------- rig-standard lift (2026-11-16)
# Grasp depth (Marco, 2026-11-16: grip the wall further down, not with the fingertips on the rim): the authored
# pre-grasp lowered straight down the mug wall with the gripper's orientation held, solved by damped least squares on
# link_6 of the vendor model (Menagerie wxai_follower); joints 0..5 per depth [m].
LIFT_GRASP_DEPTH = float(os.environ.get("S2R_LIFT_GRASP_DEPTH", "0.04"))
_DEPTH_POSES = {
    0.0: (0.042, 1.978, 1.586, -0.753, 0.000, -0.043),
    0.02: (0.042, 1.9926, 1.5261, -0.6785, 0.0, -0.043),
    0.025: (0.042, 1.9971, 1.5122, -0.6601, 0.0, -0.043),
    0.03: (0.042, 2.0019, 1.4988, -0.6418, 0.0, -0.043),
    0.035: (0.042, 2.0071, 1.4857, -0.6236, 0.0, -0.043),
    0.04: (0.042, 2.0126, 1.4730, -0.6055, 0.0, -0.043),
}
_HELD = {"sensor_name": "pad_object_contact", "threshold": 0.01, "gate": "clamp"}
# The TCP (EE_TCP_OFFSET on link_6) is the fingers' root at the palm; the fingers reach 7 cm past it. The reach circle
# puts the TCP this far above the rim, so the reach's optimum is the deepest pinch the palm allows: the fingers down
# the wall, the palm just clear of the rim.
LIFT_PALM_CLEARANCE = 0.01
LIFT_REACH_RIM_HEIGHT = MUG_RIM_HEIGHT + LIFT_PALM_CLEARANCE


def _deep_bank_pose(depth: float) -> dict[str, float]:
    if depth not in _DEPTH_POSES:
        raise ValueError(f"S2R_LIFT_GRASP_DEPTH={depth}: solved depths are {sorted(_DEPTH_POSES)}")
    pose = dict(GRASP_BANK_POSE)
    for i, q in enumerate(_DEPTH_POSES[depth]):
        pose[f"follower_left_joint_{i}"] = q
    return pose


@configclass
class RimPickRewardsCfg:
    """PPO controls the continuous gripper and all six arm joints at every step."""

    pickup = RewTerm(func=rig_pick.mug_pickup, weight=1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    arm_overspeed = RewTerm(func=slide_mdp.arm_peak_speed_over_l2, weight=-10.0)
    early_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=-50.0,
        params={"term_keys": ["robot_abnormal", "physics_diverged", "command_fault"]},
    )


@configclass
class LiftStdRewardsCfg:
    """Isaac Lab lift (Mittal et al. 2023) on the mug: tanh reach to the grasp circle, lifted, goal tracking coarse and
    fine paid only while lifted, action-rate and joint-velocity penalties; plus the grasp gate on every lift term
    (``standard_rewards``). The reach circle holds the palm just above the rim (LIFT_REACH_RIM_HEIGHT), so the
    reach's optimum is a pinch with the fingers down the wall rather than at the rim's edge."""

    reach = RewTerm(
        func=mdp.mug_rim_ee_distance,
        params={"std": 0.1, "rim_height": LIFT_REACH_RIM_HEIGHT, "rim_radius": MUG_RIM_RADIUS},
        weight=1.0,
    )
    # The coarse partner of the reach, as goal tracking pairs 0.3 with 0.05: the home pose's TCP starts ~0.3 m from
    # the rim, where the 0.1 kernel is flat (1 - tanh(3) = 0.005) and gives no direction.
    reach_coarse = RewTerm(
        func=mdp.mug_rim_ee_distance,
        params={"std": 0.4, "rim_height": LIFT_REACH_RIM_HEIGHT, "rim_radius": MUG_RIM_RADIUS},
        weight=1.0,
    )
    grasp = RewTerm(func=std.object_held, params=dict(_HELD), weight=1.0)
    lifted = RewTerm(func=std.object_lifted_held, params={"minimal_height": 0.04, **_HELD}, weight=15.0)
    goal_coarse = RewTerm(
        func=std.object_goal_distance,
        params={"std": 0.3, "minimal_height": 0.04, "command_name": "object_pose", **_HELD},
        weight=16.0,
    )
    goal_fine = RewTerm(
        func=std.object_goal_distance,
        params={"std": 0.05, "minimal_height": 0.04, "command_name": "object_pose", **_HELD},
        weight=5.0,
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, params={"asset_cfg": _ARM}, weight=-1e-4)
    early_termination = RewTerm(
        func=mdp.is_terminated_term, weight=-50.0, params={"term_keys": ["robot_abnormal", "physics_diverged"]}
    )


@configclass
class TrossenMugLiftStdEnvCfg(TrossenMugLiftPlantEnvCfg):
    """The plant lift with the rig-standard reward (RIG_STANDARD.md): the reward whole, 10 s episodes for the limited
    motion, the motion penalties switched on by success, and the reverse curriculum on the deeper pre-grasp."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        apply_rig_gripper(self)
        self.rewards = LiftStdRewardsCfg()
        self.curriculum.joint_speed_ramp = None
        # Isaac Lab lift's motion-penalty switch (-1e-4 -> -1e-1), triggered by success instead of a step count.
        for term in ("action_rate", "joint_vel"):
            setattr(
                self.curriculum,
                f"{term}_ramp",
                CurrTerm(
                    func=std.success_gated_reward_weight,
                    params={
                        "term_name": term,
                        "start_weight": -1e-4,
                        "end_weight": -1e-1,
                        "success_threshold": 0.5,
                        "ramp_steps": 4800,
                    },
                ),
            )
        pose = _deep_bank_pose(LIFT_GRASP_DEPTH)
        self.events.reset_arm_grasp_bank.params["pose"] = pose
        # Reverse curriculum paced by success (Florensa et al. 2017; IndustReal's success-based update) instead of
        # the fixed anneal: the starts move toward home only as the policy succeeds from them.
        self.events.reset_arm_grasp_bank.params["record_as"] = "_bank_started"
        self.curriculum.grow_approach = CurrTerm(
            func=std.success_gated_reverse_curriculum,
            params={"event_name": "reset_arm_grasp_bank", "success_source": "command:object_pose"},
        )
        if getattr(self.events, "reset_arm_clamp_bank", None) is not None:
            self.events.reset_arm_clamp_bank.params["pose"] = dict(pose)


@configclass
class TrossenMugLiftStdEnvCfg_PLAY(TrossenMugLiftStdEnvCfg):
    """Evaluation as on the rig: every episode from home, no reset bank."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        if getattr(self.events, "reset_arm_clamp_bank", None) is not None:
            self.events.reset_arm_clamp_bank.params["bank_fraction"] = 0.0
