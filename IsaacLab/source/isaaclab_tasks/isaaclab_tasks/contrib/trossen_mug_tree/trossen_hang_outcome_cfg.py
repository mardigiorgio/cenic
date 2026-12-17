# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rig-standard mug hang on the outcome reward (hang_outcome): the same world, starts, observations and
terminations as the standard hang (trossen_sim2real_cfg.TrossenMugHangStdEnvCfg), with its reward replaced whole.

    IsaacContrib-MugHang-Trossen-Outcome-v0        TASK=tree-outcome scripts/experiments/trossen_rig_standard.sh
"""

from __future__ import annotations

import os

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from ..trossen_mug_lift import standard_rewards as std
from ..trossen_mug_lift.trossen_mug_lift_env_cfg import MUG_RIM_RADIUS
from ..trossen_mug_lift.trossen_plant_cfg import LIFT_REACH_RIM_HEIGHT, STANDARD_HANG_DISCOUNT
from . import hang_outcome as outcome
from . import mdp
from .trossen_sim2real_cfg import (
    _ARM_JOINTS,
    _GOAL_BRANCH_COL,
    _SLOW_RIG,
    _HELD,
    _STD_GATE,
    HANG_APPROACH_RELEASE_WINDOW_S,
    HANG_APPROACH_SPEED_COST_PER_M,
    HANG_APPROACH_SPEED_FLOOR,
    HANG_APPROACH_TIME_S,
    HANG_BEYOND_LIMITS_COST,
    HANG_HOME_POTENTIAL_REACH,
    HANG_HOME_TOL,
    HANG_INSERT_S_END,
    HANG_INSERT_S_START,
    HANG_LIMIT_MARGIN,
    HANG_MUG_KEYPOINTS,
    HANG_NEAR_LIMITS_COST,
    HANG_PACED_CHARGES,
    HANG_PRE_INSERT_POSE,
    HANG_REST_MAX_SPEED,
    HANG_SLIP_COST,
    HANG_TREE_LOAD_ALLOWANCE_N,
    HANG_TREE_LOAD_COST,
    HANG_TREE_LOAD_COST_SCHEDULE,
    HANG_TREE_TILT_LIMIT,
    TrossenMugHangStdEnvCfg,
)

# The return of a hang that broke no constraint, and the share of it a hang keeps whatever it broke: the hang that
# violates everything must still be worth more than carrying the mug to the branch and stopping there.
OUTCOME_RETURN = float(os.environ.get("S2R_OUTCOME_RETURN", "1500"))
OUTCOME_FLOOR = float(os.environ.get("S2R_OUTCOME_FLOOR", "0.2"))
# The share of that return the hang earns by itself; the arm's way home earns the rest. Each part must be worth
# keeping while the other is still being learned: a hang the arm does not yet come home from, and a way home that
# risks the hang.
OUTCOME_HANG_SHARE = float(os.environ.get("S2R_OUTCOME_HANG_SHARE", "0.5"))
# Control steps the arm must keep a distance from home for it to count on the way home: the hang's own hold time, so
# the arm has to come to rest at home and not swing through it. 1 counts the distance of the step itself.
OUTCOME_HOME_HOLD_STEPS = int(os.environ.get("S2R_OUTCOME_HOME_HOLD_STEPS", "30"))
# The share of the way home's return that is paid for staying at home that long, the rest being paid for coming: with
# all of it paid for coming, an arm that passes home slowly and rests elsewhere earns nearly as much as one that stops.
OUTCOME_HOME_STAY_SHARE = float(os.environ.get("S2R_OUTCOME_HOME_STAY_SHARE", "0.5"))
# Return per stage of the guidance. A potential, so its size ranks no two policies differently; it sets how strongly
# a step forward shows in the return while the outcome is still out of reach.
OUTCOME_STAGE_RETURN = float(os.environ.get("S2R_OUTCOME_STAGE_RETURN", "50"))
# Per control step, the most of the outcome a constraint at the end of its span can take (the soft tier of the
# termination-probability scale). What one violating step costs is this share times the survival left, which is
# largest when the share is one over the number of violating steps in a hang: sized for the hangs a reward without
# constraints produces, it stays several times the discount's price of a step of delay once a hang is clean.
OUTCOME_VIOLATION_P = float(os.environ.get("S2R_OUTCOME_VIOLATION_P", "0.03"))
# The spans over which the constraints go from kept to fully broken: speed of the handle loop above what its
# distance to the branch allows [m/s], contact force on the tree above the allowance [N], rate at which the tree is
# moved above the allowance [m/s].
OUTCOME_SPEED_SPAN = 0.3
OUTCOME_LOAD_SPAN_N = 20.0
OUTCOME_TREE_RATE_ALLOWANCE = float(os.environ.get("S2R_OUTCOME_TREE_RATE_ALLOWANCE", "0.005"))
OUTCOME_TREE_RATE_SPAN = 0.05
# The control cost: one fixed coefficient on the change of the action and on the arm's joint speed, from the first
# iteration.
OUTCOME_CONTROL_COST = float(os.environ.get("S2R_OUTCOME_CONTROL_COST", "0.1"))
# An episode ended by a failure costs more than the control cost of running it to its end, so ending it is never the
# cheaper way out of a lost episode.
OUTCOME_FAILURE_COST = float(os.environ.get("S2R_OUTCOME_FAILURE_COST", "150"))
# Exploration noise the learner sets between these bounds, starting at the ceiling: a hang without violations needs
# less of it than finding the hang does.
OUTCOME_STD_RANGE = tuple(float(v) for v in os.environ.get("S2R_OUTCOME_STD_RANGE", "0.05,0.3").split(","))

if not 0.0 <= OUTCOME_FLOOR < 1.0:
    raise ValueError(f"S2R_OUTCOME_FLOOR must be in [0, 1), got {OUTCOME_FLOOR}")
if OUTCOME_HOME_HOLD_STEPS < 1:
    raise ValueError(f"S2R_OUTCOME_HOME_HOLD_STEPS must be at least 1, got {OUTCOME_HOME_HOLD_STEPS}")
if not 0.0 <= OUTCOME_HOME_STAY_SHARE <= 1.0:
    raise ValueError(f"S2R_OUTCOME_HOME_STAY_SHARE must be in [0, 1], got {OUTCOME_HOME_STAY_SHARE}")
if not 0.0 <= OUTCOME_HANG_SHARE <= 1.0:
    raise ValueError(f"S2R_OUTCOME_HANG_SHARE must be in [0, 1], got {OUTCOME_HANG_SHARE}")
if not 0.0 <= OUTCOME_VIOLATION_P <= 1.0:
    raise ValueError(f"S2R_OUTCOME_VIOLATION_P must be in [0, 1], got {OUTCOME_VIOLATION_P}")
if len(OUTCOME_STD_RANGE) != 2 or not 0.0 < OUTCOME_STD_RANGE[0] <= OUTCOME_STD_RANGE[1]:
    raise ValueError(
        f"S2R_OUTCOME_STD_RANGE must be '<floor>,<ceiling>' with 0 < floor <= ceiling, got {OUTCOME_STD_RANGE}"
    )

_STAGE_PARAMS = {
    "reach": {"std_fine": 0.1, "std_coarse": 0.4, "rim_height": LIFT_REACH_RIM_HEIGHT, "rim_radius": MUG_RIM_RADIUS},
    "held": dict(_HELD),
    "minimal_height": 0.04,
    "carry": {
        "std_coarse": 0.3,
        "std_fine": 0.05,
        "target_pose_env": HANG_PRE_INSERT_POSE,
        "keypoints": HANG_MUG_KEYPOINTS,
        "s_start": HANG_INSERT_S_START,
        "s_end": HANG_INSERT_S_END,
        "lateral_tol": 0.01,
        "branch_radius": _GOAL_BRANCH_COL[2] if _SLOW_RIG else 0.0,
        "face_on_min": 0.9,
    },
    "branch": dict(_STD_GATE),
    "asset_cfg": _ARM_JOINTS,
    "home_reach": HANG_HOME_POTENTIAL_REACH,
}


@configclass
class HangOutcomeRewardsCfg:
    """The outcome's two parts (the hang, the arm's way home) with their constraints, the stage potential's guidance,
    the control cost, and the cost of a failure (hang_outcome). Nothing pays per second for being in a state."""

    # named as the standard reward's hang term: the curricula and the probes read its latch
    hung = RewTerm(
        func=outcome.hang_outcome,
        params={
            "held": dict(_HELD),
            "tree_sensor_name": "object_tree_contact",
            "arm_tree_sensor_name": "arm_tree_contact",
            "branch": dict(_STD_GATE),
            "max_speed": HANG_REST_MAX_SPEED,
            "max_tree_tilt": HANG_TREE_TILT_LIMIT,
            "hold_steps": 30,
            "asset_cfg": _ARM_JOINTS,
            "home_tol": HANG_HOME_TOL,
            "hang_share": OUTCOME_HANG_SHARE,
            "home_hold_steps": OUTCOME_HOME_HOLD_STEPS,
            "home_stay_share": OUTCOME_HOME_STAY_SHARE,
            "speed": {
                "floor": HANG_APPROACH_SPEED_FLOOR,
                "time_to_branch": HANG_APPROACH_TIME_S,
                "release_window_s": HANG_APPROACH_RELEASE_WINDOW_S,
                "span": OUTCOME_SPEED_SPAN,
                "p": OUTCOME_VIOLATION_P,
            },
            "load": {"allowance_n": HANG_TREE_LOAD_ALLOWANCE_N, "span": OUTCOME_LOAD_SPAN_N, "p": OUTCOME_VIOLATION_P},
            "motion": {
                "allowance": OUTCOME_TREE_RATE_ALLOWANCE,
                "span": OUTCOME_TREE_RATE_SPAN,
                "angular_weight": 0.1,
                "p": OUTCOME_VIOLATION_P,
            },
            "floor": OUTCOME_FLOOR,
        },
        weight=OUTCOME_RETURN,
    )
    # after the outcome term, whose hang test of this step it reads
    guidance = RewTerm(
        func=outcome.stage_potential_shaping,
        params={"gamma": STANDARD_HANG_DISCOUNT, "outcome_term": "hung", **_STAGE_PARAMS},
        weight=OUTCOME_STAGE_RETURN,
    )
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
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-OUTCOME_CONTROL_COST)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, params={"asset_cfg": _ARM_JOINTS}, weight=-OUTCOME_CONTROL_COST)
    failure = RewTerm(
        func=outcome.episode_failed,
        weight=-OUTCOME_FAILURE_COST,
        params={"term_keys": ("robot_abnormal", "physics_diverged", "tree_toppled")},
    )


@configclass
class TrossenMugHangOutcomeEnvCfg(TrossenMugHangStdEnvCfg):
    """The rig-standard hang with the outcome reward: no income per second, no charges and no schedules on them. The
    tree's heavy-to-real mass curriculum and the recorded starts stay; the critic also sees the episode's survival."""

    def _use_discovery(self):
        return False

    def __post_init__(self):
        if (
            HANG_SLIP_COST > 0.0
            or HANG_TREE_LOAD_COST > 0.0
            or HANG_TREE_LOAD_COST_SCHEDULE
            or HANG_APPROACH_SPEED_COST_PER_M > 0.0
            or HANG_PACED_CHARGES
        ):
            raise ValueError(
                "the outcome reward has no charges: unset S2R_HANG_SLIP_COST, S2R_HANG_TREE_LOAD_COST,"
                " S2R_HANG_APPROACH_SPEED_COST_PER_M and S2R_HANG_PACED_CHARGES"
            )
        super().__post_init__()
        from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg  # noqa: PLC0415

        # the force the arm's links put on the tree, beside the mug's (object_tree_contact)
        self.scene.arm_tree_contact = NewtonContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/follower_left_.*",
            filter_shape_prim_expr=["{ENV_REGEX_NS}/MugTree/collisions_.*/.*"],
        )
        self.rewards = HangOutcomeRewardsCfg()
        if getattr(self.actions.arm_action, "cmd_brake", False):
            self.rewards.failure.params["term_keys"] += ("command_fault",)
        # the control cost is fixed, so nothing ramps a reward weight
        self.curriculum.action_rate_ramp = None
        self.curriculum.joint_vel_ramp = None
        # What a state is worth depends on how much of the outcome the episode has kept and been paid; the best
        # action does not.
        group = ObsGroup(enable_corruption=False, concatenate_terms=True)
        group.survival = ObsTerm(func=outcome.outcome_survival, params={"outcome_term": "hung"})
        self.observations.outcome = group
        # the whole task from its real starts: hung and the arm home, the recorded starts left out
        self.curriculum.task_done = CurrTerm(
            func=std.start_filtered_success_rate,
            params={
                "success_source": "reward:hung._home_stable" if _SLOW_RIG else "reward:hung._done",
                "exclude_started": "_held_started",
            },
        )


@configclass
class TrossenMugHangOutcomeEnvCfg_PLAY(TrossenMugHangOutcomeEnvCfg):
    """Evaluation as on the rig: every episode from the pre-grasp, where the move from home hands over to the
    policy; no recorded starts."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.events.reset_arm_grasp_bank.params["bank_fraction"] = 1.0
        self.events.reset_held_start.params["fraction"] = 0.0
