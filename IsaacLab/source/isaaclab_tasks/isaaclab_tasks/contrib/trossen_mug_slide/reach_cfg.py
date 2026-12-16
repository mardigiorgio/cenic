# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reach unit test (Marco, 2026-09-11): from home, put the end effector at a fixed point
above the table centre. Same rig, same DR world as the slide teacher (delay, lag, gains,
placement shifts, servo caps, joint clips), but the reward is the reach alone and the
observation carries only what the rig can measure: joint state, the constant target
and the last action. Trained in a few hundred PPO iterations on the fixed-step solver;
its export is the hardware smoke test of the whole deploy chain.
"""

from __future__ import annotations

import os

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass

from . import mdp
from .trossen_sim2real_cfg import (
    SMOOTH_ACTION_JERK_W,
    SMOOTH_ACTION_RATE_W,
    SMOOTH_JOINT_VEL_W,
    TrossenMugSlideTeacherEnvCfg,
)

REACH_TARGET = (0.0, 0.0, 0.15)  # env frame: above the table centre, 13 cm over the top
REACH_STD_FINE = 0.05  # precision near the point
REACH_STD_COARSE = 0.40  # a gradient from the home pose, half a metre away
REACH_TOL = 0.03
REACH_ACTION_RATE_W = 10.0 * SMOOTH_ACTION_RATE_W
REACH_ACTION_JERK_W = 5.0 * SMOOTH_ACTION_JERK_W
REACH_JOINT_VEL_W = 5.0 * SMOOTH_JOINT_VEL_W
REACH_EPISODE_S = 6.0
# Slow-motion term: arm joint speeds above REACH_SPEED_SLOW rad/s are charged quadratically, so the policy
# moves slowly by choice while the actuators keep the controller's factory limits.
REACH_SPEED_SLOW = float(os.environ.get("S2R_REACH_SPEED_SLOW", "1.0"))
REACH_SPEED_W = float(os.environ.get("S2R_REACH_SPEED_W", "-1.0"))
# Optional ramp of that weight, S2R_REACH_SPEED_RAMP="<start iter>,<end iter>,<end weight>": the policy discovers
# the reach under REACH_SPEED_W, then the weight moves linearly to the end weight between the two iterations.
REACH_SPEED_RAMP = os.environ.get("S2R_REACH_SPEED_RAMP", "")
# S2R_REACH_NO_VEL=1: the policy does not observe joint velocity. The rig's firmware makes each joint's velocity
# ripple within every control period while the sim's is smooth, and a policy that reacts to velocity turns
# that ripple into command reversals.
REACH_NO_VEL = os.environ.get("S2R_REACH_NO_VEL", "0") == "1"
# S2R_REACH_VEL_NOISE=<rad/s>: uniform noise of this half-width on the observed joint velocity, wider than the
# rig's per-period ripple, so the policy does not react to velocity fluctuations of that size.
REACH_VEL_NOISE = float(os.environ.get("S2R_REACH_VEL_NOISE", "0"))
# S2R_REACH_SPEED_ON=command: the slow-motion term charges the commanded target speed instead of the measured
# joint speed (the policy controls the former exactly and it needs no velocity observation).
REACH_SPEED_ON = os.environ.get("S2R_REACH_SPEED_ON", "joint")
STEPS_PER_ITER = 24  # the capped shoulder needs about 3 s to swing down, then settle
LEFT = "follower_left_.*"


@configclass
class ReachObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names="follower_left_.*")}
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names="follower_left_.*")}
        )
        target_object_position = ObsTerm(func=mdp.constant_target, params={"target": REACH_TARGET})
        actions = ObsTerm(func=mdp.last_action, clip=(-6.0, 6.0))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ReachRewardsCfg:
    # Marco, 2026-09-11: the arm's velocity caps stay (the rig must not die), so the reward
    # has to carry the arm from home under them: progress pays every centimetre of approach
    # (about 0.45 m from home, 20 per metre), the coarse kernel slopes all the way out, the
    # fine kernel and the arrival bonus hold it on the point.
    progress = RewTerm(func=mdp.ee_progress, weight=20.0, params={"target": REACH_TARGET, "clip": 0.05})
    reach_coarse = RewTerm(func=mdp.ee_to_point, weight=1.0, params={"std": REACH_STD_COARSE, "target": REACH_TARGET})
    reach = RewTerm(func=mdp.ee_to_point, weight=2.0, params={"std": REACH_STD_FINE, "target": REACH_TARGET})
    # arrived is also the unit test's success metric: Episode_Reward/arrived is the fraction
    # of the episode's steps with the fingertip midpoint within REACH_TOL of the point
    arrived = RewTerm(func=mdp.ee_at_point, weight=1.0, params={"target": REACH_TARGET, "tol": REACH_TOL})
    # Marco, 2026-09-11: the first reach policy was uncontrollably jittery on the rig. Ten
    # times the slide's action-rate weight and five times its jerk and joint-velocity
    # weights: near the point the reach earns about 3 per step, so a raw-action change of
    # 1 per joint now costs more than half of that instead of a few percent.
    action_rate = RewTerm(func=mdp.arm_action_rate_l2, weight=REACH_ACTION_RATE_W)
    action_jerk = RewTerm(func=mdp.arm_action_jerk_l2, weight=REACH_ACTION_JERK_W)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=REACH_JOINT_VEL_W,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["follower_left_joint_[0-5]"])},
    )
    joint_speed = RewTerm(
        func=mdp.joint_speed_over_l2,
        weight=REACH_SPEED_W,
        params={
            "limit": REACH_SPEED_SLOW,
            "asset_cfg": SceneEntityCfg("robot", joint_names=["follower_left_joint_[0-5]"]),
        },
    )
    table_scrape = RewTerm(
        func=mdp.body_contact, weight=-2.0, params={"sensor_name": "arm_table_contact", "threshold": 1.0}
    )


@configclass
class ReachTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    robot_abnormal = DoneTerm(func=mdp.robot_state_abnormal, params={"max_joint_vel": 25.0})
    physics_diverged = DoneTerm(func=mdp.physics_diverged)


@configclass
class ReachCurriculumCfg:
    joint_speed_ramp = CurrTerm(
        func=mdp.ramp_reward_weight,
        params={"term_name": "joint_speed", "start_weight": 0.0, "end_weight": 0.0, "start_step": 0, "end_step": 1},
    )


@configclass
class TrossenReachTeacherEnvCfg(TrossenMugSlideTeacherEnvCfg):
    observations: ReachObservationsCfg = ReachObservationsCfg()
    rewards: ReachRewardsCfg = ReachRewardsCfg()
    terminations: ReachTerminationsCfg = ReachTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = REACH_EPISODE_S
        self.curriculum = None
        if REACH_SPEED_ON == "command":
            self.rewards.joint_speed.func = mdp.arm_command_speed_over_l2
            self.rewards.joint_speed.params = {"limit": REACH_SPEED_SLOW}
        if REACH_NO_VEL:
            self.observations.policy.joint_vel = None
        elif REACH_VEL_NOISE > 0:
            from isaaclab.utils.noise import UniformNoiseCfg

            self.observations.policy.joint_vel.noise = UniformNoiseCfg(n_min=-REACH_VEL_NOISE, n_max=REACH_VEL_NOISE)
            self.observations.policy.enable_corruption = True
        if REACH_SPEED_RAMP:
            start_it, end_it, end_w = (float(x) for x in REACH_SPEED_RAMP.split(","))
            self.curriculum = ReachCurriculumCfg()
            self.curriculum.joint_speed_ramp.params = {
                "term_name": "joint_speed",
                "start_weight": REACH_SPEED_W,
                "end_weight": end_w,
                "start_step": int(start_it * STEPS_PER_ITER),
                "end_step": int(end_it * STEPS_PER_ITER),
            }
        # the slide teacher's post-init writes its own smoothing weights onto these terms
        self.rewards.action_rate.weight = REACH_ACTION_RATE_W
        self.rewards.action_jerk.weight = REACH_ACTION_JERK_W
        self.rewards.joint_vel.weight = REACH_JOINT_VEL_W
        # No mug: the reach is the arm alone over an empty table. Everything the slide
        # teacher's post-init attached to the mug goes: the body, its contact sensor, its
        # pose command, its reset/material/mass/com events and its reward terms.
        self.scene.object = None
        for name, entity in list(vars(self.scene).items()):
            filters = getattr(entity, "filter_shape_prim_expr", None) or []
            if any("/Object/" in f for f in filters):  # a contact sensor counting touches on the mug
                setattr(self.scene, name, None)
        self.commands = None
        for name in ("reset_object_position", "mug_material", "mug_mass", "mug_com"):
            if hasattr(self.events, name):
                setattr(self.events, name, None)
        for name in ("upright_on_table", "delivery", "reaching_progress"):
            if hasattr(self.rewards, name):
                setattr(self.rewards, name, None)
