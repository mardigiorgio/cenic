# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2real variants of the mug hang (the hardware task, Marco 2026-09-08): the
domain-randomized TEACHER world, the state student for distillation and the
vision student that sees the mug and the tree through the rig's three cameras.

The teacher warm-starts from a converged campaign checkpoint (the adaptive arm
reaches 0.99 task completion by iteration 750 from home starts) and adapts in
the slide's DR world: mug material, mass and centre of mass, tabletop friction,
actuator gains, slight placement shifts of the mug and the arm's home pose. The
tree itself is not shifted: the FSM's branch gate is authored in the env frame.
"""

from __future__ import annotations

import json
import math
import os

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ..trossen_mug_lift import standard_rewards as std
from ..trossen_mug_lift.trossen_mug_lift_env_cfg import (
    GRIPPER_JOINT,
    MUG_RIM_HEIGHT,
    MUG_RIM_RADIUS,
    OBJECT_SPLIT_BASE_USD_PATH,
)
from ..trossen_mug_lift.trossen_plant_cfg import (
    LIFT_GRASP_DEPTH,
    LIFT_PLANT_VELOCITY_LIMITS,
    LIFT_REACH_RIM_HEIGHT,
    RIG_STUDENT_FINAL_LEARNING_RATE,
    RIG_STUDENT_PLACEMENT_SCALE,
    RIG_STUDENT_TEACHER_DRIVEN,
    STANDARD_HANG_DISCOUNT,
    STANDARD_HANG_STEPS_PER_ITERATION,
    _deep_bank_pose,
    apply_rig_actor_observations,
    apply_rig_student,
    apply_standard_step,
    rig_student_teacher_adapter,
    scale_placement,
)
from ..trossen_mug_slide import visual_dr
from ..trossen_mug_slide.trossen_sim2real_cfg import (
    RIG_CAMERA_PRIMS,
    S2R_DEV_VIDEO,
    _apply_actuation_dr,
    _apply_placement_shifts,
    _apply_smoothness,
    _apply_smoothness_ramp,
    _apply_teacher_dr,
    add_curtain_box,
    add_parked_right_arm,
    apply_dev_video_camera,
    apply_rig_gripper,
    apply_visual_dr,
    image_obs_group,
    rig_camera_cfg,
)
from . import mdp
from . import standard_hang as hang
from .assets import MUG_TREE_RIGID_SPLIT_USD_PATH, TREE_MASS_KG, TRI_COLLISION_CYLINDERS, TRI_TREE_MASS_KG
from .trossen_mug_tree_env_cfg import (
    _BP,
    _BRPY,
    _GATE_PARAMS,
    GOAL_BRANCH,
    GOAL_BRANCH_AXIS_ENV,
    GOAL_BRANCH_BASE_ENV,
    TREE_POS,
    TREE_YAW_DEG,
    TrossenMugHangEnvCfg,
    _mat_vec,
    _rot_rpy,
    _yaw_quat_xyzw,
)

# The FREE tree (Marco, 2026-09-10): on the rig the tree stands loose on the table and
# is placed by tape measure, so the hardware world carries it as a rigid body and draws
# its spot per episode with the mug's own placement-error model. The goal command
# follows the live tree (the teacher's privileged view); the student is told the
# nominal goal and must close the residual from the cameras. A tipped or shoved tree
# ends the episode as a failure, so knocking it over can never count as a hang.
TREE_SHIFT_M = 0.02
TREE_YAW_SHIFT_RAD = 0.17
TREE_TOPPLE_TILT_RAD = 0.26
TREE_TOPPLE_SHIFT_M = 0.08
# Scale (2026-09-11, measured): at -10 the displacement penalty of a hung mug's
# slight tilt outweighed the hang income and the teacher learned to never touch
# the tree (completion 0.17 -> 0.01 while topples fell to 0.015). Kept below the
# success bonus's per-step rate (100 over a 240-step episode).
TREE_MOTION_W = -0.5  # per (m/s + 0.1 rad/s) per step
TREE_DISPLACEMENT_W = -1.0  # per (m + rad of tilt) per step, from the episode's placement
TREE_TOPPLE_PENALTY = -50.0  # the robot_abnormal fine
# The tree's mass bracket [kg]: from below the mass TRI's model gives this tree to the heaviest wooden trees of its
# size, since the rig's own has not been weighed. S2R_TREE_MASS_KG="lo,hi" replaces it with a measured bracket.
# TREE_MASS_SCALE is the bracket in units of the authored body's mass, which is what the mass event scales.
_TREE_MASS_KG = os.environ.get("S2R_TREE_MASS_KG")
TREE_MASS_KG_RANGE = (
    tuple(float(v) for v in _TREE_MASS_KG.split(",")) if _TREE_MASS_KG else (0.8 * TRI_TREE_MASS_KG, 0.55)
)
TREE_MASS_SCALE = tuple(m / TREE_MASS_KG for m in TREE_MASS_KG_RANGE)
# Stability curriculum (2026-09-11, from the reward audit): a teacher meeting a light
# free tree topples it in ~73 % of attempts, so with the topple fine on from step one
# every attempt nets less than never trying and the policy stops attempting
# (completion 0.17 -> 0.00 twice). The tree therefore starts HEAVY (3-5 x) and
# slides to the real bracket while the topple fine ramps in from zero once the hang
# is re-learned; the topple TERMINATION (and its forfeited income) is on throughout.
TREE_MASS_SCALE_START = (3.0, 5.0)
# S2R_TREE_CURRICULUM_SCALE stretches both windows (a from-scratch teacher needs the
# heavy trees until it has discovered the hang, ~2.5x longer than a warm start).
_CURR = float(os.environ.get("S2R_TREE_CURRICULUM_SCALE", "1.0"))
# A resumed run restarts the env's step counter at zero: S2R_TREE_RAMP_DONE_ITERS is the number of iterations of the
# mass ramp the loaded checkpoint has already trained through, so the ramp goes on from there instead of from the
# heavy trees.
_RAMP_DONE = int(os.environ.get("S2R_TREE_RAMP_DONE_ITERS", "0"))
TREE_MASS_RAMP_ITERS = (-_RAMP_DONE, int(800 * _CURR) - _RAMP_DONE)
# The rig-standard hang paces the tree's mass by success instead of by the clock. Threading a handle onto a branch is
# found through contact with the branch, and on a tree that moves under that contact a policy that cannot thread yet
# is charged for every try and stops trying. The tree therefore starts at a mass the arm cannot move (in units of the
# authored body's mass, as TREE_MASS_SCALE) and comes down to the real bracket only as the hang from the table
# succeeds. S2R_TREE_DIFFICULTY is where a resumed run takes the difficulty up again (0 the heavy tree, 1 the real).
# Favor a light free-standing tree from the first attempt. Legacy reproductions keep the old mass ramp.
_SLOW_RIG = os.environ.get("S2R_RIG_PROFILE") == "slow"
_HANG_DISCOVERY = _SLOW_RIG and os.environ.get("S2R_HANG_DISCOVERY", "1") == "1"
HANG_TREE_MASS_SCALE_START = (0.55 / TREE_MASS_KG, 1.0 / TREE_MASS_KG) if _SLOW_RIG else (20.0, 30.0)
HANG_TREE_DIFFICULTY_INITIAL = float(os.environ.get("S2R_TREE_DIFFICULTY", "0.0"))
TREE_TOPPLE_RAMP_ITERS = (int(300 * _CURR), int(700 * _CURR))
TREE_BASE_FRICTION = (0.3, 0.8)


def _apply_free_tree(cfg) -> None:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.managers import TerminationTermCfg as DoneTerm

    from ..trossen_mug_slide import mdp as slide_mdp
    from ..trossen_mug_slide.trossen_sim2real_cfg import STEPS_PER_ITER

    cfg.scene.tree = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MugTree",
        init_state=RigidObjectCfg.InitialStateCfg(pos=TREE_POS, rot=_yaw_quat_xyzw(TREE_YAW_DEG)),
        # the tree and the mug with their bases in wedges, so each stands on its whole rim as a free body does;
        # S2R_TREE_USD and S2R_MUG_USD select another authoring of either (the converters' variants)
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.environ.get("S2R_TREE_USD", MUG_TREE_RIGID_SPLIT_USD_PATH), activate_contact_sensors=True
        ),
    )
    cfg.scene.object.spawn.usd_path = os.environ.get("S2R_MUG_USD", OBJECT_SPLIT_BASE_USD_PATH)
    cfg.commands.object_pose.class_type = mdp.TreeRelativePoseCommand
    cfg.events.reset_tree_pose = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-TREE_SHIFT_M, TREE_SHIFT_M),
                "y": (-TREE_SHIFT_M, TREE_SHIFT_M),
                "yaw": (-TREE_YAW_SHIFT_RAD, TREE_YAW_SHIFT_RAD),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("tree"),
        },
    )
    cfg.terminations.tree_toppled = DoneTerm(
        func=mdp.tree_toppled, params={"max_tilt": TREE_TOPPLE_TILT_RAD, "max_shift": TREE_TOPPLE_SHIFT_M}
    )
    # The real tree's mass and base friction are unmeasured (the USD carries 1.0 kg,
    # a light wood tree tips under ~3 N at branch height): draw both per env, so the
    # teacher meets trees from light and slippery to heavy and grippy and the
    # topple rate is a gradient toward gentleness, not a wall.
    cfg.events.tree_mass = EventTerm(
        func=mdp.tree_mass_curriculum,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("tree", body_names=".*"),
            "start_range": TREE_MASS_SCALE_START,
            "end_range": TREE_MASS_SCALE,
            "start_step": TREE_MASS_RAMP_ITERS[0] * STEPS_PER_ITER,
            "end_step": TREE_MASS_RAMP_ITERS[1] * STEPS_PER_ITER,
        },
    )
    cfg.events.tree_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("tree", body_names=".*"),
            "static_friction_range": TREE_BASE_FRICTION,
            "dynamic_friction_range": TREE_BASE_FRICTION,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    # HEAVY penalties on a moving tree (Marco, 2026-09-11): every step the tree
    # moves, tilts or sits away from where it was placed costs, and toppling it
    # costs like breaking the robot. The hang must be done without touching the
    # tree hard enough to move it.
    cfg.rewards.tree_motion = RewTerm(func=mdp.tree_motion, weight=TREE_MOTION_W)
    cfg.rewards.tree_displacement = RewTerm(func=mdp.tree_displacement, weight=TREE_DISPLACEMENT_W)
    cfg.rewards.tree_toppled_penalty = RewTerm(
        func=mdp.is_terminated_term, weight=0.0, params={"term_keys": ["tree_toppled"]}
    )
    cfg.curriculum.ramp_tree_topple = CurrTerm(
        func=slide_mdp.ramp_reward_weight,
        params={
            "term_name": "tree_toppled_penalty",
            "start_weight": 0.0,
            "end_weight": TREE_TOPPLE_PENALTY,
            "start_step": TREE_TOPPLE_RAMP_ITERS[0] * STEPS_PER_ITER,
            "end_step": TREE_TOPPLE_RAMP_ITERS[1] * STEPS_PER_ITER,
        },
    )


# Gentle tree-load penalty (Marco, 2026-09-08): the hardware tree stands free on the
# table; the sim's is fixed. Force on the tree above 8 N, from the mug or from any arm
# link, costs TREE_LOAD_W per newton per step, capped at 40 N: a campaign-style 22 N
# landing costs about 1 per step for a step or two against a success bonus of 100.
TREE_LOAD_W = -0.07
TREE_LOAD_THRESHOLD_N = 8.0
TREE_LOAD_CAP_N = 40.0


def _apply_tree_load_penalty(cfg) -> None:
    """Sensors and terms for the tree load, ramped in AFTER discovery (Marco, 2026-09-08:
    the teacher grasped and carried but never threaded the loop; threading is contact
    with the tree, and a penalty on that contact from iteration 0 punishes every
    attempt before the insert milestone can be found). Weight 0 until RAMP_START_ITER,
    TREE_LOAD_W from RAMP_END_ITER, linear between, like the smoothing weights."""
    from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg

    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.managers import RewardTermCfg as RewTerm

    from ..trossen_mug_slide import mdp as slide_mdp
    from ..trossen_mug_slide.trossen_sim2real_cfg import RAMP_END_ITER, RAMP_START_ITER, RAMPS_DONE, STEPS_PER_ITER
    from . import mdp

    cfg.scene.arm_tree_contact = NewtonContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/follower_left_.*",
        filter_shape_prim_expr=["{ENV_REGEX_NS}/MugTree/collisions_.*/.*"],
    )
    for name, sensor in (("tree_load_mug", "object_tree_contact"), ("tree_load_arm", "arm_tree_contact")):
        setattr(
            cfg.rewards,
            name,
            RewTerm(
                func=mdp.tree_contact_excess,
                weight=TREE_LOAD_W if RAMPS_DONE else 0.0,
                params={"sensor_name": sensor, "threshold": TREE_LOAD_THRESHOLD_N, "cap": TREE_LOAD_CAP_N},
            ),
        )
        if RAMPS_DONE:
            continue
        setattr(
            cfg.curriculum,
            f"ramp_{name}",
            CurrTerm(
                func=slide_mdp.ramp_reward_weight,
                params={
                    "term_name": name,
                    "start_weight": 0.0,
                    "end_weight": TREE_LOAD_W,
                    "start_step": RAMP_START_ITER * STEPS_PER_ITER,
                    "end_step": RAMP_END_ITER * STEPS_PER_ITER,
                },
            ),
        )


@configclass
class TrossenMugHangTeacherEnvCfg(TrossenMugHangEnvCfg):
    """Hang teacher: the campaign's task in the DR world, clean privileged obs,
    motion penalties for deployable smoothness, a gentle tree-load penalty."""

    def __post_init__(self):
        super().__post_init__()
        _apply_teacher_dr(self)
        _apply_placement_shifts(self)
        _apply_smoothness(self)
        _apply_smoothness_ramp(self)  # discover under campaign weights, tighten from iteration 400
        _apply_tree_load_penalty(self)
        _apply_free_tree(self)
        _apply_actuation_dr(self)  # delay-aware teacher (Marco, 2026-09-11)


@configclass
class TrossenMugHangDistillEnvCfg(TrossenMugHangTeacherEnvCfg):
    """Distillation stage: the teacher's world plus a noisy ``student`` group.

    The ``policy`` group stays byte-identical to the campaign recipe (the trained
    teacher reads it). The student drops the pad contact forces (no such sensor on
    the rig) and sees the mug pose with noise; a 5-step history stands in for
    velocity estimation on hardware.
    """

    def __post_init__(self):
        super().__post_init__()
        policy = self.observations.policy

        @configclass
        class StudentObsCfg(ObsGroup):
            joint_pos = ObsTerm(func=policy.joint_pos.func, noise=Unoise(n_min=-0.05, n_max=0.05))
            joint_vel = ObsTerm(func=policy.joint_vel.func, noise=Unoise(n_min=-2.0, n_max=2.0))
            object_position = ObsTerm(func=policy.object_position.func, noise=Unoise(n_min=-0.02, n_max=0.02))
            object_orientation = ObsTerm(
                func=policy.object_orientation.func,
                params=dict(policy.object_orientation.params),
                noise=Unoise(n_min=-0.05, n_max=0.05),
            )
            target_object_position = ObsTerm(func=mdp.nominal_object_pose, params={"command_name": "object_pose"})
            actions = ObsTerm(func=policy.actions.func, clip=(-6.0, 6.0))

            def __post_init__(self):
                self.enable_corruption = True
                self.concatenate_terms = True
                self.history_length = 5

        self.observations.student = StudentObsCfg()
        self.observations.policy.enable_corruption = False


@configclass
class TrossenMugHangDistillVisionEnvCfg(TrossenMugHangDistillEnvCfg):
    """Vision student: three rig cameras, visual DR (lights, ground, tabletop, mug
    AND tree colours, camera jitter, image augmentation), no mug pose in the
    proprioceptive group."""

    def __post_init__(self):
        super().__post_init__()
        for name, rel in RIG_CAMERA_PRIMS.items():
            setattr(self.scene, name, rig_camera_cfg(rel))
            setattr(self.observations, name, image_obs_group(name))
        add_parked_right_arm(self)
        add_curtain_box(self)
        apply_visual_dr(self)
        # The real tree's colour is unknown (Marco, 2026-09-08): draw it anywhere from
        # near black to white, per env, every reset.
        self.events.visual_tree = EventTerm(
            func=visual_dr.randomize_display_color, mode="reset", params={"asset_name": "MugTree", "color": (0.05, 1.0)}
        )
        self.observations.student.object_position = None
        self.observations.student.object_orientation = None


# ---------------------------------------------------------------------------- rig-standard hang (2026-11-16)
_HELD = {"sensor_name": "pad_object_contact", "threshold": 0.01, "gate": "clamp"}
_ARM_JOINTS = SceneEntityCfg("robot", joint_names="follower_left_joint_[0-5]")
# Return per unit of the hang potential: bringing the loop face-on to the branch, and threading it.
HANG_W_PRE = 10.0
HANG_W_THREAD = 20.0
# How far the mug is turned on its mark from the lift task's yaw [deg].
HANG_MUG_YAW_OFFSET_DEG = float(os.environ.get("S2R_HANG_MUG_YAW_OFFSET_DEG", "180"))
# Income per second by stage, each stage above the one before so no step of the hang is a loss: the held terms
# with the mug at its depth on the branch pay at most reach 2 + grasp 1 + lifted 5 + twice the carry-and-insert
# weight; a threaded mug the hand has let go pays HANG_RELEASED_INCOME, above that; the mug hanging at rest adds
# HANG_INCOME on top; the arm back home adds HANG_HOME_INCOME.
HANG_INCOME = 60.0
HANG_RELEASED_INCOME = float(os.environ.get("S2R_HANG_RELEASED_INCOME", "40.0"))
# Maximum return-home income per second while the mug stays hung. The home-start
# teacher divides this between the requested and measured poses. Other profiles
# retain their two measured-distance kernels.
# The handover pose of the move from home [rad, arm joints 0..5]: on the vertical of the pre-grasp, the gripper's
# orientation held, the fingertips above the mug's rim (the lift's depth poses continued upward).
HANG_HANDOVER_ARM_Q = (0.042, 1.9561, 1.6759, -0.8648, 0.0, -0.043)
# How far down the line from the handover pose to the pre-grasp an episode may start (0 the handover pose, 1 the
# pre-grasp): the fingertips reach the rim's height at about a third of the line.
HANG_START_ALPHA_MAX = 0.3
# The hover the move from home passes through on its way to the handover pose.
HANG_HOVER_ARM_Q = (0.042, 1.9697, 1.8122, -0.9875, 0.0, -0.043)
HANG_HOME_INCOME = float(os.environ.get("S2R_HANG_HOME_INCOME", "100.0"))
# Return paid once, on the step a hang latches. The hung and home incomes are per second, so they pay more for an
# earlier hang; this is the same whenever the hang comes, and weighs hanging at all against hanging sooner. Zero: off.
HANG_SUCCESS_BONUS = float(os.environ.get("S2R_HANG_SUCCESS_BONUS", "0.0"))
# The box the mug's observed position is held in [m, robot root frame]: the table with a margin, down to a hand's
# width below its top. A mug that fell off the table keeps falling (the ground is visual only).
HANG_WORKSPACE_LOWER = (-0.6, -0.8, -0.1)
HANG_WORKSPACE_UPPER = (0.6, 0.8, 0.7)
HANG_HOME_STD_COARSE = 2.0
HANG_HOME_STD_FINE = 0.5
# Home counts as reached within HANG_HOME_TOL [rad, joint-space norm] (the logged share of episodes ending hung and
# home).
HANG_HOME_TOL = 0.2
_HANG_SUCCESS_SOURCE = "reward:hung._stable" if _SLOW_RIG else "reward:hung"
# The hang's at-rest test bounds the mug's speed [m/s]. A mug let go on the branch swings about it like a pendulum,
# and nothing in the contact model damps that swing within an episode: the bound admits the swing of a mug that
# stays on the branch and still rejects one in flight (free fall passes it within one control step).
HANG_REST_MAX_SPEED = float(os.environ.get("S2R_HANG_REST_MAX_SPEED", "0.25"))
# Scale for measured progress over HANG_HOME_POTENTIAL_REACH radians. The home-start
# teacher scores improvements in the best distance. Other profiles use a potential.
HANG_HOME_POTENTIAL = float(os.environ.get("S2R_HANG_HOME_POTENTIAL", "200.0"))
HANG_HOME_POTENTIAL_REACH = 4.0
# The joint range's ends. A target past the command clip costs HANG_BEYOND_LIMITS_COST per second per rad^2 of excess;
# a joint inside the last HANG_LIMIT_MARGIN [rad] of its range costs up to HANG_NEAR_LIMITS_COST per second at the end.
# Both stay well below the hang's income, so they choose between ways of hanging and never against hanging.
HANG_BEYOND_LIMITS_COST = float(os.environ.get("S2R_HANG_BEYOND_LIMITS_COST", "20.0"))
HANG_NEAR_LIMITS_COST = float(os.environ.get("S2R_HANG_NEAR_LIMITS_COST", "10.0"))
HANG_LIMIT_MARGIN = 0.15
# The clamped mug is carried, not levered: a charge per radian the mug turns in the hand while the pads hold it
# (HANG_SLIP_LENGTH [m] of sliding counts as one radian), so a handle brought to the branch out of square and
# wrenched square against the tree costs what it was out of square by. 0 leaves the term out. Like the motion
# penalties it comes in once the task is found (success-gated ramp).
HANG_SLIP_COST = float(os.environ.get("S2R_HANG_SLIP_COST", "0.0"))
HANG_SLIP_LENGTH = 0.05
# The mug is slowed down onto the branch, not swung onto it: a charge per metre the handle loop travels faster than
# HANG_APPROACH_SPEED_FLOOR [m/s] plus its distance to the branch over HANG_APPROACH_TIME_S, while the mug is held. At
# the speed of the carry the allowance is met a hand's length from the branch and from there it falls to the floor at
# the branch. The charge binds at every distance only if it exceeds the hang's income over the floor (a second saved
# by not slowing down must cost more than it earns). 0 leaves the term out. The charge runs on for
# HANG_APPROACH_RELEASE_WINDOW_S after the hand lets go, so a mug let go at speed costs what carrying it on at that
# speed costs, and the excess counts up to HANG_APPROACH_SPEED_CAP [m/s], above what the arm can carry at, so a mug that
# falls is not charged like one thrown. Exploration noise moves a held mug at
# speeds above the floor, so the charge is for a stage of the run whose noise is low: it waits for
# HANG_APPROACH_NOT_BEFORE_IT learning iterations, and HANG_TREE_LOAD_NOT_BEFORE_IT does the same for the tree-load
# charge.
HANG_APPROACH_SPEED_COST_PER_M = float(os.environ.get("S2R_HANG_APPROACH_SPEED_COST_PER_M", "0.0"))
HANG_APPROACH_SPEED_FLOOR = float(os.environ.get("S2R_HANG_APPROACH_SPEED_FLOOR", "0.10"))
HANG_APPROACH_TIME_S = float(os.environ.get("S2R_HANG_APPROACH_TIME_S", "0.6"))
HANG_APPROACH_RELEASE_WINDOW_S = 0.2
HANG_APPROACH_SPEED_CAP = 0.5
HANG_APPROACH_NOT_BEFORE_IT = int(os.environ.get("S2R_HANG_APPROACH_NOT_BEFORE_IT", "0"))
HANG_TREE_LOAD_NOT_BEFORE_IT = int(os.environ.get("S2R_HANG_TREE_LOAD_NOT_BEFORE_IT", "0"))
# A charge sized on one policy's habits and ramped onto another's by the clock can cost more than the hang earns, and
# the hang is then given up. With S2R_HANG_PACED_CHARGES=1 the tree-load and approach-speed charges come in at the
# pace of success instead (std.success_paced_stages): one progress value takes them from zero to full while the tree
# is still at the mass the arm cannot move, then takes the tree down to its real mass, then narrows the exploration
# noise (the learner reads that stage, RSL_STD_FROM_ENV_ATTR); each step only while the hang from the table keeps
# succeeding, and back in the reverse order when it stops. S2R_HANG_STAGE_INITIAL is the progress a run starts at
# (0 nothing, 1 the charges in full, 2 the real tree as well, 3 the narrow noise as well).
HANG_PACED_CHARGES = os.environ.get("S2R_HANG_PACED_CHARGES", "0") == "1"
HANG_STAGE_INITIAL = float(os.environ.get("S2R_HANG_STAGE_INITIAL", "0.0"))
HANG_STAGE_ATTRS = ("_hang_charge_fraction", "_tree_difficulty", "_hang_noise_stage")
# Weight of the carry-and-insert term, which runs from 0 to 2: with the lift's grasp and lift terms a mug held at depth
# on the branch earns less than HANG_INCOME.
HANG_CARRY_INSERT_WEIGHT = 15.0

# Share of reset envs that start from a recorded held state near the hang (standard_hang.reset_held_start).
HANG_HELD_FRACTION = float(os.environ.get("S2R_HANG_HELD_FRACTION", "0.5"))
# The held states (probe_hang_held_starts.py): level 0 holds the mug threaded on the goal branch, levels 1-5 back off
# along the branch and then up toward the arm; the rim pinch cannot hold the mug in its settled hung orientation, so
# every level holds it on its side and the hang completes by release.
HANG_HELD_STARTS_PATH = os.path.join(os.path.dirname(__file__), "data", "hang_held_starts.json")
with open(HANG_HELD_STARTS_PATH) as _f:
    _HANG_HELD_STARTS = json.load(_f)
# S2R_HANG_HELD_LEVELS="<lowest>,<highest>" keeps only those levels of the recorded starts in the reset (a phase of
# the task trained by itself); the geometry read from the file below always sees all of them.
_HANG_HELD_LEVELS = os.environ.get("S2R_HANG_HELD_LEVELS", "")
# The carry's target: the held mug pose of the first unthreaded level, the handle loop on the branch axis just off
# the tip (env frame, the tree at its authored placement).
HANG_PRE_INSERT_LEVEL = 3
HANG_PRE_INSERT_POSE = tuple(
    next(st for st in _HANG_HELD_STARTS if st["level"] == HANG_PRE_INSERT_LEVEL)["object_pose"]
)
# The hang's threading test counts a handle crossing only on the goal branch's collision geometry: the branch axis
# runs on past the tip, and a handle "threaded" out there is hanging on nothing.
_GOAL_BRANCH_COL = TRI_COLLISION_CYLINDERS[GOAL_BRANCH.replace("_branch_base", "_branch_col")]
_BRANCH_AXIS_TREE = _mat_vec(_rot_rpy(*_BRPY), [0.0, 0.0, 1.0])
# the collision cylinder's far end along the branch axis, from the branch's base frame
HANG_BRANCH_TIP = (
    sum((c - b) * a for c, b, a in zip(_GOAL_BRANCH_COL[0], _BP, _BRANCH_AXIS_TREE)) + _GOAL_BRANCH_COL[3] / 2.0
)
_STD_GATE = {**_GATE_PARAMS, "s_range": (-0.005, HANG_BRANCH_TIP)}
# the goal branch's tip with the tree at its authored placement, env frame
HANG_BRANCH_TIP_ENV = tuple(b + HANG_BRANCH_TIP * a for b, a in zip(GOAL_BRANCH_BASE_ENV, GOAL_BRANCH_AXIS_ENV))
# S2R_HANG_SLOW_ZONE="<near m>,<far m>,<fraction>": the arm's command speed cap is that fraction of S2R_CMD_VEL_CAP
# while the wrist is within <near> of the goal branch's nominal tip, whole from <far> on, linear in between
HANG_SLOW_ZONE = (
    tuple(float(v) for v in os.environ["S2R_HANG_SLOW_ZONE"].split(","))
    if os.environ.get("S2R_HANG_SLOW_ZONE")
    else None
)
if HANG_SLOW_ZONE is not None and len(HANG_SLOW_ZONE) != 3:
    raise ValueError(f"S2R_HANG_SLOW_ZONE wants <near m>,<far m>,<fraction>, got {HANG_SLOW_ZONE}")


def _loop_along_branch(pose7) -> float:
    """Where the handle loop's centre of a mug at ``pose7`` (env frame, x y z qx qy qz qw, the tree at its authored
    placement) lies along the goal branch's axis, from the branch's base frame [m]."""
    x, y, z, qx, qy, qz, qw = pose7
    vx, vy, vz = mdp._LOOP_CENTER_B
    # v + 2 q_v x (q_v x v + q_w v)
    cx, cy, cz = qy * vz - qz * vy + qw * vx, qz * vx - qx * vz + qw * vy, qx * vy - qy * vx + qw * vz
    loop = (
        x + vx + 2.0 * (qy * cz - qz * cy),
        y + vy + 2.0 * (qz * cx - qx * cz),
        z + vz + 2.0 * (qx * cy - qy * cx),
    )
    return sum((a - b) * c for a, b, c in zip(loop, _GATE_PARAMS["branch_base_env"], _GATE_PARAMS["branch_axis_env"]))


# The insertion runs along the branch from the pre-insertion pose's station to the depth of the recorded held state on
# the branch (level 0).
HANG_INSERT_S_START = _loop_along_branch(HANG_PRE_INSERT_POSE)
HANG_INSERT_S_END = _loop_along_branch(next(st for st in _HANG_HELD_STARTS if st["level"] == 0)["object_pose"])


def _approach_starts():
    """Practice outside the tip, from 3.5 to 108 mm away. Preserve the recorded clamp along the approach."""
    levels = {state["level"]: state for state in _HANG_HELD_STARTS}
    a, b = levels[3], levels[2]
    starts = [a, levels[4], levels[5]]
    pa, pb = a["object_pose"], b["object_pose"]
    sign = -1 if sum(x * y for x, y in zip(pa[3:], pb[3:], strict=True)) < 0 else 1
    for t in (0.25, 0.5, 0.6, 0.65):
        xyz = [(1 - t) * x + t * y for x, y in zip(pa[:3], pb[:3], strict=True)]
        quat = [(1 - t) * x + t * sign * y for x, y in zip(pa[3:], pb[3:], strict=True)]
        norm = math.hypot(*quat)
        pose = {k: (1 - t) * v + t * b["pose"][k] for k, v in a["pose"].items()}
        starts.append({"level": 3 - t, "pose": pose, "object_pose": xyz + [v / norm for v in quat]})
    return starts


# Mug keypoints in its body frame: base centre, rim centre, handle-loop centre.
HANG_MUG_KEYPOINTS = ((0.0, 0.0, 0.0), (0.0, 0.0, MUG_RIM_HEIGHT), tuple(mdp._LOOP_CENTER_B))
# Return lost per meter the tree is slid (per radian it is turned or tipped, a tenth of it): about half a second of
# the hang's income per centimeter.
TREE_PUSH_COST_PER_M = float(os.environ.get("S2R_TREE_PUSH_COST_PER_M", "2000.0"))
# The tree is handled, not leaned on: return lost per newton-second of contact force on the tree above
# HANG_TREE_LOAD_ALLOWANCE_N, from the mug and from the arm's links alike, each excess counted up to
# HANG_TREE_LOAD_CAP_N. A press over the tree's base pins it where it stands, so the charge on its motion never sees
# one. 0 leaves the terms out. Like the motion penalties the charge comes in once the task is found (success-gated
# ramp): threading is contact with the tree, and a charge on that contact from the first iteration bills every
# attempt before a hang is found.
# The excess is raised to HANG_TREE_LOAD_POWER before it is charged (the cost is then per newton^power-second). At 1
# a press pays for its force-time, so the cheapest way to pay less is a shorter press of the same height; at 2 it
# pays for the square of its excess, so lowering the press is worth more than shortening it.
HANG_TREE_LOAD_COST = float(os.environ.get("S2R_HANG_TREE_LOAD_COST", "0.0"))
# "<cost>@<learning iteration>,..." brings the charge in by stages instead, each cost from its iteration on and only
# once the cost before it is in full: a policy has to be hanging under a lighter charge before a heavier one is asked
# of it, or the heavier one can cost more than its hang earns.
HANG_TREE_LOAD_COST_SCHEDULE = tuple(
    (int(knot.split("@")[1]), float(knot.split("@")[0]))
    for knot in os.environ.get("S2R_HANG_TREE_LOAD_COST_SCHEDULE", "").split(",")
    if knot.strip()
)
if HANG_TREE_LOAD_COST_SCHEDULE:
    if HANG_TREE_LOAD_COST > 0.0 or HANG_TREE_LOAD_NOT_BEFORE_IT > 0 or HANG_PACED_CHARGES:
        raise ValueError(
            "S2R_HANG_TREE_LOAD_COST_SCHEDULE replaces S2R_HANG_TREE_LOAD_COST, S2R_HANG_TREE_LOAD_NOT_BEFORE_IT and"
            " S2R_HANG_PACED_CHARGES: set only the schedule"
        )
    if any(cost <= 0.0 for _, cost in HANG_TREE_LOAD_COST_SCHEDULE) or [
        it for it, _ in HANG_TREE_LOAD_COST_SCHEDULE
    ] != sorted({it for it, _ in HANG_TREE_LOAD_COST_SCHEDULE}):
        raise ValueError(
            "S2R_HANG_TREE_LOAD_COST_SCHEDULE needs costs above 0 at rising iterations,"
            f" got {HANG_TREE_LOAD_COST_SCHEDULE}"
        )
HANG_TREE_LOAD_ALLOWANCE_N = float(os.environ.get("S2R_HANG_TREE_LOAD_ALLOWANCE_N", "5.0"))
HANG_TREE_LOAD_CAP_N = float(os.environ.get("S2R_HANG_TREE_LOAD_CAP_N", "60.0"))
HANG_TREE_LOAD_POWER = float(os.environ.get("S2R_HANG_TREE_LOAD_POWER", "1.0"))
if HANG_TREE_LOAD_POWER < 1.0 or HANG_TREE_LOAD_CAP_N <= HANG_TREE_LOAD_ALLOWANCE_N:
    raise ValueError(
        "S2R_HANG_TREE_LOAD_POWER must be at least 1 and S2R_HANG_TREE_LOAD_CAP_N above the allowance, got"
        f" {HANG_TREE_LOAD_POWER} and {HANG_TREE_LOAD_CAP_N} (allowance {HANG_TREE_LOAD_ALLOWANCE_N})"
    )
# Maximum lean [rad] and slide [m] for a successful hang. The from-home teacher can recover within the episode. With
# S2R_HANG_TREE_LIMIT_FROM_PLACEMENT=1 the slide is measured from where the episode placed the tree (mdp.tree_moved),
# the same room on every side whatever the placement; otherwise from the tree's nominal spot.
HANG_TREE_TILT_LIMIT = float(os.environ.get("S2R_HANG_TREE_TILT_LIMIT_RAD", "0.17"))
HANG_TREE_SHIFT_LIMIT = float(os.environ.get("S2R_HANG_TREE_SHIFT_LIMIT_M", "0.05"))
HANG_TREE_LIMIT_FROM_PLACEMENT = os.environ.get("S2R_HANG_TREE_LIMIT_FROM_PLACEMENT", "1" if _SLOW_RIG else "0") == "1"


@configclass
class HangStdRewardsCfg:
    """Isaac Lab lift's reach, grasp and lift; the carry to the pre-insertion pose on keypoints and the threading
    along the branch as two stages of one term; the potential of the approach and the threading; the
    hung-and-released income, above everything a held mug can earn; the charge on the tree's motion; the arm's
    return home once the mug hangs; the motion penalties (standard_hang)."""

    reach = RewTerm(
        func=hang.hang_reach,
        params={"std_m": 0.1, "rim_height": LIFT_REACH_RIM_HEIGHT, "rim_radius": MUG_RIM_RADIUS, **_STD_GATE},
        weight=1.0,
    )
    reach_coarse = RewTerm(
        func=hang.hang_reach,
        params={"std_m": 0.4, "rim_height": LIFT_REACH_RIM_HEIGHT, "rim_radius": MUG_RIM_RADIUS, **_STD_GATE},
        weight=1.0,
    )
    # the lift's grasp and lift terms keep paying on the branch: the hang's income, not their loss, is what makes
    # letting go worth it
    grasp = RewTerm(func=std.object_held, params=dict(_HELD), weight=1.0)
    lifted = RewTerm(func=std.object_lifted_held, params={"minimal_height": 0.04, **_HELD}, weight=5.0)
    # In the slow teacher the carry reads the current entry and tip from progress.
    progress = RewTerm(
        func=hang.hang_progress_potential,
        params={
            "std_m": 0.15,
            "w_pre": HANG_W_PRE,
            "w_thread": HANG_W_THREAD,
            "gamma": STANDARD_HANG_DISCOUNT,
            **_HELD,
            **_STD_GATE,
        },
        weight=1.0,
    )
    # the carry to the pre-insertion pose, then the threading along the branch: one term that only rises
    carry_insert = RewTerm(
        func=hang.hang_carry_insert,
        params={
            "std_coarse": 0.3,
            "std_fine": 0.05,
            "target_pose_env": HANG_PRE_INSERT_POSE,
            "keypoints": HANG_MUG_KEYPOINTS,
            "s_start": HANG_INSERT_S_START,
            "s_end": HANG_INSERT_S_END,
            "lateral_tol": 0.01,
            "face_on_min": 0.9,
            "minimal_height": 0.04,
            **_HELD,
            **_GATE_PARAMS,
        },
        weight=HANG_CARRY_INSERT_WEIGHT,
    )
    released = RewTerm(func=hang.hang_released_on_branch, params={**_HELD, **_STD_GATE}, weight=HANG_RELEASED_INCOME)
    hung = RewTerm(
        func=hang.hung_released,
        params={
            "sensor_name": "pad_object_contact",
            "tree_sensor_name": "object_tree_contact",
            "threshold": 0.01,
            "max_speed": HANG_REST_MAX_SPEED,
            "max_tree_tilt": HANG_TREE_TILT_LIMIT,
            "hold_steps": 30,
            **_STD_GATE,
        },
        weight=HANG_INCOME,
    )
    # the tree is free to move and the arm should leave it where it stands: a charge on the length of the path the
    # tree is moved along, read from its poses at the control step so a shove shorter than a step is billed whole.
    # It is paid at the push and nothing comes back for leaving the tree displaced; a potential-based charge on the
    # displacement cancels under the agent's own discount and deters nothing short of the termination limit.
    tree_push = RewTerm(func=std.free_body_path, params={"asset_name": "tree"}, weight=-TREE_PUSH_COST_PER_M)
    # once the mug hangs, the arm goes back to its home pose: a wide kernel that reaches the hang pose and a narrow
    # one that settles the arm on home, both paid only while the hang stands
    home_coarse = RewTerm(
        func=std.arm_home_after_success,
        params={"std": HANG_HOME_STD_COARSE, "success_term": "hung", "asset_cfg": _ARM_JOINTS},
        weight=HANG_HOME_INCOME / 2.0,
    )
    home = RewTerm(
        func=std.arm_home_after_success,
        params={
            "std": HANG_HOME_STD_FINE,
            "success_term": "hung",
            "asset_cfg": _ARM_JOINTS,
            "home_tol": HANG_HOME_TOL,
            "log_as": "hung_and_home",
        },
        weight=HANG_HOME_INCOME / 2.0,
    )
    # the home kernels move too little within one exploration move of the rate-limited arm; this pays every step for
    # the distance to home that step covered
    home_progress = RewTerm(
        func=std.arm_home_potential,
        params={
            "w": HANG_HOME_POTENTIAL,
            "d_max": HANG_HOME_POTENTIAL_REACH,
            "gamma": STANDARD_HANG_DISCOUNT,
            "success_term": "hung",
            "asset_cfg": _ARM_JOINTS,
        },
        weight=1.0,
    )
    hang_bonus = RewTerm(func=std.success_bonus, params={"success_term": "hung"}, weight=HANG_SUCCESS_BONUS)
    # targets past the command limits do nothing, so only this term can bring the policy's mean back inside them
    beyond_limits = RewTerm(
        func=std.action_beyond_clip, params={"action_name": "arm_action"}, weight=-HANG_BEYOND_LIMITS_COST
    )
    # a joint parked at the end of its range leaves the hang no travel for a tree that stands a little off its mark
    near_limits = RewTerm(
        func=std.arm_near_clip,
        params={"action_name": "arm_action", "margin": HANG_LIMIT_MARGIN},
        weight=-HANG_NEAR_LIMITS_COST,
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, params={"asset_cfg": _ARM_JOINTS}, weight=-1e-4)
    early_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=-50.0,
        params={"term_keys": ["robot_abnormal", "physics_diverged", "tree_toppled"]},
    )


@configclass
class TrossenMugHangStdEnvCfg(TrossenMugHangEnvCfg):
    """The slow teacher learns the entire hang from home, including the approach and return.

    The legacy and outcome configurations retain their original start distributions.
    """

    def _policy_from_home(self):
        return self._use_discovery()

    def _use_discovery(self):
        return _HANG_DISCOVERY

    def __post_init__(self):
        super().__post_init__()
        _apply_teacher_dr(self)
        _apply_placement_shifts(self)
        _apply_free_tree(self)
        _apply_actuation_dr(self)
        for name, limit in LIFT_PLANT_VELOCITY_LIMITS.items():
            self.scene.robot.actuators[name].velocity_limit_sim = limit
        apply_rig_gripper(self)
        apply_standard_step(self)
        if HANG_SLOW_ZONE is not None and not self._policy_from_home():
            # the wrist near the goal branch's nominal tip: the command limiter's speed cap comes down with the distance
            arm = self.actions.arm_action
            arm.cmd_zone_body = "follower_left_link_6"
            arm.cmd_zone_point = HANG_BRANCH_TIP_ENV
            arm.cmd_zone_radii, arm.cmd_zone_scale = HANG_SLOW_ZONE[:2], HANG_SLOW_ZONE[2]
        # front-right view: the mug's mark, the tree and its branch, the arm reaching across
        apply_dev_video_camera(self, eye=(0.8, -0.55, 0.55), lookat=(0.05, -0.05, 0.15))
        self.episode_length_s = 20.0 if _SLOW_RIG else 16.0
        if self._policy_from_home():
            self.episode_length_s += 5.0  # include the approach in the policy's time budget
        # The mug stands on its mark turned by HANG_MUG_YAW_OFFSET_DEG from the lift's yaw: with the rim pinch on the
        # wall this side of the handle, the carried mug meets the branch handle-first without a half turn of the wrist
        # that would end on joint 5's limit.
        rot = self.scene.object.init_state.rot
        yaw = 2.0 * math.atan2(rot[2], rot[3]) + math.radians(HANG_MUG_YAW_OFFSET_DEG)
        self.scene.object.init_state.rot = [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]
        self.rewards = HangStdRewardsCfg()
        if _SLOW_RIG:
            self.rewards.carry_insert.params["branch_radius"] = _GOAL_BRANCH_COL[2]
            self.rewards.hung.params.update(home_cfg=_ARM_JOINTS, home_tol=HANG_HOME_TOL)
            self.rewards.progress.params["boundary_safe"] = True
            self.rewards.home_progress.params["require_stable"] = True
        if self._use_discovery():
            from ..trossen_mug_slide.mdp import arm_peak_speed_over_l2

            # The plant can exceed the command speed during a lift or a collision.
            self.rewards.arm_overspeed = RewTerm(func=arm_peak_speed_over_l2, weight=-10.0)
            # Return per episode. Use the mug and the branch in the live scene.
            # No recorded pre-insertion pose or trajectory enters the teacher reward.
            self.rewards.reach.params = {"rim_height": MUG_RIM_HEIGHT, "rim_radius": MUG_RIM_RADIUS}
            self.rewards.lifted.params = {"target_rise": 0.04, **_HELD}
            # Keep a small discovery bonus for the first lift. Most lift and all
            # approach credit now depend on keeping control of the mug.
            weights = {"reach": 12, "reach_coarse": 12, "grasp": 10, "lifted": 4}
            for name, weight in weights.items():
                measure = getattr(self.rewards, name)
                measure.func = hang.best_progress
                measure.params = {"measure": name, "parameters": measure.params}
                measure.weight = float(weight)
            self.rewards.progress = RewTerm(
                func=hang.thread_discovery,
                params={"entry_reward": 30.0, "depth_reward": 20.0, "depth_m": 0.02, **_STD_GATE},
                weight=1.0,
            )
            self.rewards.carry_insert = RewTerm(
                func=hang.retained_carry,
                params={
                    "branch_radius": _GOAL_BRANCH_COL[2],
                    "lift_reward": 8.0,
                    "alignment_reward": 72.0,
                    "detour_cost": 6.0,
                },
                weight=1.0,
            )
            self.rewards.released.weight = 0.0
            self.rewards.tree_push.func = hang.discovery_tree_motion
            self.rewards.tree_push.params["max_cost"] = 20.0
            self.rewards.hung.params["require_entry"] = True
            # Read the two current hold counters after the hung term has run.
            self.rewards.settling = RewTerm(func=hang.settle_progress, params={"success_term": "hung"}, weight=20.0)
            # The hung term logs the end-of-episode home window separately for each source.
            self.rewards.home.params["log_as"] = None
        if getattr(self.actions.arm_action, "cmd_brake", False):
            self.rewards.early_termination.params["term_keys"].append("command_fault")
        self.terminations.task_complete = None
        limits = {"max_tilt": HANG_TREE_TILT_LIMIT, "max_shift": HANG_TREE_SHIFT_LIMIT}
        if self._policy_from_home():
            # A bump can settle. Keep observing the live tree through the rest of the episode.
            self.terminations.tree_toppled = None
            self.rewards.early_termination.params["term_keys"].remove("tree_toppled")
            self.rewards.progress.params.update(
                tree_limits=limits, shift_from_placement=HANG_TREE_LIMIT_FROM_PLACEMENT, entry_ramp_m=0.006
            )
            # The limiter can take many ticks to distinguish two different requests.
            # Keep the same maximum income and give immediate target feedback only
            # after a stable hang. Completion still uses the measured six-joint pose.
            self.rewards.home_coarse.weight = 0.15 * HANG_HOME_INCOME
            self.rewards.home.weight = 0.25 * HANG_HOME_INCOME
            self.rewards.home.params.update(std=HANG_HOME_TOL, log_as="home_at_last_step")
            self.rewards.home_request = RewTerm(
                func=hang.home_request,
                params={"success_term": "hung", "action_name": "arm_action", "std": 0.55},
                weight=0.60 * HANG_HOME_INCOME,
            )
            self.rewards.home_progress = RewTerm(
                func=hang.home_progress,
                params={"success_term": "hung", "d_max": HANG_HOME_POTENTIAL_REACH},
                weight=HANG_HOME_POTENTIAL,
            )
            self.rewards.insertion = RewTerm(
                func=hang.insertion_progress,
                params={
                    "sensor_name": _HELD["sensor_name"],
                    "threshold": _HELD["threshold"],
                    "depth_m": 0.012,
                    "weights": (30.0, 36.0, 24.0),
                    "opening_reward": 48.0,
                },
                weight=1.0,
            )
        else:
            self.terminations.tree_toppled.params = limits
            if HANG_TREE_LIMIT_FROM_PLACEMENT:
                self.terminations.tree_toppled.func = mdp.tree_moved
        self.curriculum.ramp_tree_topple = None
        self.events.tree_mass.params["start_range"] = HANG_TREE_MASS_SCALE_START
        self.events.tree_mass.params["progress_attr"] = "_tree_difficulty"
        self.curriculum.tree_difficulty = CurrTerm(
            func=std.success_gated_difficulty,
            params={
                "attr": "_tree_difficulty",
                "success_source": _HANG_SUCCESS_SOURCE,
                "exclude_started": "_held_started",
                "initial": HANG_TREE_DIFFICULTY_INITIAL,
            },
        )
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
                        "success_threshold": 0.25,
                        "ramp_steps": 4800,
                        "success_source": _HANG_SUCCESS_SOURCE,
                    },
                ),
            )
        self.events.reset_arm_grasp_bank.params["pose"] = _deep_bank_pose(LIFT_GRASP_DEPTH)
        # The gripper's open goal is the pre-grasp's own opening: wide enough to straddle the mug's wall and to let it
        # go, and no wider, so the open fingers stand clear of the mug's far wall at the pre-grasp. The latch then
        # starts open there (the joints stand at the open goal) and closing on the mug is the policy's command.
        if getattr(self.actions.gripper_action, "binary", False):
            self.actions.gripper_action.binary_open = self.events.reset_arm_grasp_bank.params["pose"][GRIPPER_JOINT]
        bank = self.events.reset_arm_grasp_bank.params
        bank["track_object_xy"] = None
        bank["record_as"] = "_bank_started"
        if self._policy_from_home():
            # Clearing only the bank fraction would leave the handover pose as the home anchor.
            bank.update(bank_fraction=0.0, anchor_pose=None, offset_at_target=False, home_offset_pose=None)
        else:
            # Historical table starts are above the rim with the action offset at the pre-grasp.
            bank.update(
                bank_fraction=1.0,
                alpha_min=0.0,
                alpha_max=HANG_START_ALPHA_MAX,
                anchor_pose={
                    **bank["pose"],
                    **{f"follower_left_joint_{i}": q for i, q in enumerate(HANG_HANDOVER_ARM_Q)},
                },
                offset_at_target=True,
            )
        self.curriculum.grow_approach = None
        # The start events anchor the arm's targets at each start pose; the policy sees the anchor (last, so the
        # other terms keep their places).
        self.observations.policy.action_anchor = ObsTerm(func=std.arm_action_anchor, clip=(-6.0, 6.0))
        # the mug's position stays on the workspace's scale when a mug leaves the table
        self.observations.policy.object_position.func = mdp.object_position_in_box
        self.observations.policy.object_position.params = {"lower": HANG_WORKSPACE_LOWER, "upper": HANG_WORKSPACE_UPPER}
        if self._policy_from_home() and getattr(self.actions.arm_action, "cmd_brake", False):
            self.observations.policy.arm_command = ObsTerm(func=hang.command_observation)
        # the hang's goal follows the tree, so a camera measures it as it measures the mug
        apply_rig_actor_observations(self, measured_goal=True)
        if self._policy_from_home():
            # Keep clean simulator poses out of the optional rig observation groups.
            self.observations.policy.handle = ObsTerm(func=hang.handle_observation, params=dict(_STD_GATE))
        # Legacy starts and explicit diagnostics use this event after the placement events.
        held = _HANG_HELD_STARTS
        if self._policy_from_home():
            held = []  # keep the event interface for the diagnostic probes
        elif _HANG_HELD_LEVELS:
            lowest, highest = (int(v) for v in _HANG_HELD_LEVELS.split(","))
            held = [st for st in held if lowest <= st["level"] <= highest]
            if not held:
                raise ValueError(f"S2R_HANG_HELD_LEVELS={_HANG_HELD_LEVELS} keeps no recorded start")
        elif self._use_discovery():
            held = _approach_starts()
        self.events.reset_held_start = EventTerm(
            func=hang.reset_held_start,
            mode="reset",
            params={
                "pose": dict(self.events.reset_arm_grasp_bank.params["pose"]),
                "fraction": 0.0 if self._policy_from_home() else HANG_HELD_FRACTION,
                "trajectory": held,
                # Show a table start in development clips.
                "skip_env_ids": (0,) if S2R_DEV_VIDEO else (),
            },
        )
        # the motion penalties tighten on the success of the whole task, not of the near-goal starts
        for term in ("action_rate", "joint_vel"):
            getattr(self.curriculum, f"{term}_ramp").params["exclude_started"] = "_held_started"
        if HANG_SLIP_COST > 0.0:
            self.rewards.mug_slip = RewTerm(
                func=std.held_object_slip,
                params={
                    **_HELD,
                    "body_cfg": SceneEntityCfg("robot", body_names="follower_left_link_6"),
                    "length_scale": HANG_SLIP_LENGTH,
                },
                weight=0.0,
            )
            self.curriculum.mug_slip_ramp = CurrTerm(
                func=std.success_gated_reward_weight,
                params={
                    "term_name": "mug_slip",
                    "start_weight": 0.0,
                    "end_weight": -HANG_SLIP_COST,
                    "success_threshold": 0.25,
                    "ramp_steps": 4800,
                    "success_source": _HANG_SUCCESS_SOURCE,
                    "exclude_started": "_held_started",
                },
            )
        if HANG_TREE_LOAD_COST > 0.0 or HANG_TREE_LOAD_COST_SCHEDULE:
            from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg  # noqa: PLC0415

            self.scene.arm_tree_contact = NewtonContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/follower_left_.*",
                filter_shape_prim_expr=["{ENV_REGEX_NS}/MugTree/collisions_.*/.*"],
            )
            for name, sensor in (("tree_load_mug", "object_tree_contact"), ("tree_load_arm", "arm_tree_contact")):
                setattr(
                    self.rewards,
                    name,
                    RewTerm(
                        func=mdp.tree_contact_excess,
                        params={
                            "sensor_name": sensor,
                            "threshold": HANG_TREE_LOAD_ALLOWANCE_N,
                            "cap": HANG_TREE_LOAD_CAP_N,
                            "power": HANG_TREE_LOAD_POWER,
                        },
                        weight=0.0,
                    ),
                )
                setattr(
                    self.curriculum,
                    f"{name}_ramp",
                    CurrTerm(
                        func=std.reward_weight_from_attr,
                        params={"term_name": name, "attr": HANG_STAGE_ATTRS[0], "end_weight": -HANG_TREE_LOAD_COST},
                    )
                    if HANG_PACED_CHARGES
                    else CurrTerm(
                        func=std.success_gated_reward_weight,
                        params={
                            "term_name": name,
                            "start_weight": 0.0,
                            "end_weight": -HANG_TREE_LOAD_COST,
                            "success_threshold": 0.25,
                            "ramp_steps": 4800,
                            "success_source": _HANG_SUCCESS_SOURCE,
                            "exclude_started": "_held_started",
                            "not_before_step": HANG_TREE_LOAD_NOT_BEFORE_IT * STANDARD_HANG_STEPS_PER_ITERATION,
                            "stages": tuple(
                                (it * STANDARD_HANG_STEPS_PER_ITERATION, -cost)
                                for it, cost in HANG_TREE_LOAD_COST_SCHEDULE
                            )
                            or None,
                        },
                    ),
                )
        if HANG_APPROACH_SPEED_COST_PER_M > 0.0:
            self.rewards.approach_speed = RewTerm(
                func=hang.loop_approach_overspeed,
                params={
                    "floor": HANG_APPROACH_SPEED_FLOOR,
                    "time_to_branch": HANG_APPROACH_TIME_S,
                    "release_window_s": HANG_APPROACH_RELEASE_WINDOW_S,
                    "cap": HANG_APPROACH_SPEED_CAP,
                    **_HELD,
                    **_STD_GATE,
                },
                weight=0.0,
            )
            self.curriculum.approach_speed_ramp = (
                CurrTerm(
                    func=std.reward_weight_from_attr,
                    params={
                        "term_name": "approach_speed",
                        "attr": HANG_STAGE_ATTRS[0],
                        "end_weight": -HANG_APPROACH_SPEED_COST_PER_M,
                    },
                )
                if HANG_PACED_CHARGES
                else CurrTerm(
                    func=std.success_gated_reward_weight,
                    params={
                        "term_name": "approach_speed",
                        "start_weight": 0.0,
                        "end_weight": -HANG_APPROACH_SPEED_COST_PER_M,
                        "success_threshold": 0.25,
                        "ramp_steps": 4800,
                        "success_source": _HANG_SUCCESS_SOURCE,
                        "exclude_started": "_held_started",
                        "not_before_step": HANG_APPROACH_NOT_BEFORE_IT * STANDARD_HANG_STEPS_PER_ITERATION,
                    },
                )
            )
        if HANG_PACED_CHARGES:
            # in the tree-difficulty slot, so the stages are written before the weights that read them
            self.curriculum.tree_difficulty = CurrTerm(
                func=std.success_paced_stages,
                params={
                    "attrs": HANG_STAGE_ATTRS,
                    "success_source": _HANG_SUCCESS_SOURCE,
                    "exclude_started": "_held_started",
                    "initial": HANG_STAGE_INITIAL,
                },
            )
        # Judge complete attempts from the table separately from any diagnostic starts.
        self.curriculum.task_success = CurrTerm(
            func=std.start_filtered_success_rate,
            params={"success_source": _HANG_SUCCESS_SOURCE, "exclude_started": "_held_started"},
        )
        if _SLOW_RIG:
            # Count only the table starts that still meet the condition at episode end.
            self.curriculum.task_done = CurrTerm(
                func=std.start_filtered_success_rate,
                params={"success_source": "reward:hung._home_stable", "exclude_started": "_held_started"},
            )


@configclass
class TrossenMugHangStdEnvCfg_PLAY(TrossenMugHangStdEnvCfg):
    """Evaluate from the teacher's normal table start with no recorded starts."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        if not self._policy_from_home():
            self.events.reset_arm_grasp_bank.params["bank_fraction"] = 1.0
        self.events.reset_held_start.params["fraction"] = 0.0


@configclass
class TrossenMugHangStdDistillEnvCfg(TrossenMugHangStdEnvCfg):
    """Distillation stage of the rig-standard hang: the teacher's world on the real tree, with the rig student
    (trossen_plant_cfg.apply_rig_student). The student's goal is the nominal one, the tree on its mark: the rig has
    nothing that follows the tree."""

    def _policy_from_home(self):
        # Keep the existing rig student and export contract separate from PPO training.
        return False

    def teacher_adapter(self, env):
        """Called as ``adapter(teacher, obs)`` by the distillation's rollout for the student's targets."""
        return rig_student_teacher_adapter(env)

    def placement_scale(self) -> float:
        """The fraction of the task's placement errors this stage runs under."""
        return RIG_STUDENT_PLACEMENT_SCALE

    def teacher_driven_fraction(self) -> float:
        """The share of the distillation's episodes its teacher drives."""
        return RIG_STUDENT_TEACHER_DRIVEN

    def final_learning_rate(self) -> float:
        """The distillation's learning rate at its last iteration."""
        return RIG_STUDENT_FINAL_LEARNING_RATE

    def __post_init__(self):
        super().__post_init__()
        apply_rig_student(self, goal=ObsTerm(func=mdp.nominal_object_pose, params={"command_name": "object_pose"}))
        scale_placement(self, self.placement_scale())
        # the tree at its real mass from the first episode: the teacher is trained, nothing here paces a curriculum
        self.events.tree_mass.params["start_range"] = tuple(self.events.tree_mass.params["end_range"])
        self.curriculum.tree_difficulty = None
        # a mug on the table off its start ends the episode: what the teacher does from there reads where the mug
        # went, and the student cannot
        self.terminations.mug_down = DoneTerm(func=mdp.mug_down_unhung, params={"grace_s": 0.5, "held": dict(_HELD)})


@configclass
class TrossenMugHangStdDistillEnvCfg_PLAY(TrossenMugHangStdDistillEnvCfg):
    """Evaluation as on the rig: every episode from the pre-grasp line, no recorded starts, and the task's own
    placement errors (the probes scale them)."""

    def placement_scale(self) -> float:
        return 1.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.events.reset_arm_grasp_bank.params["bank_fraction"] = 1.0
        self.events.reset_held_start.params["fraction"] = 0.0
