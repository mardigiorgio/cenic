# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Slide a mug from its mark to the fixed target, let it settle and withdraw the arm."""

import os

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from ..trossen_mug_lift import standard_rewards as std
from ..trossen_mug_lift.mdp import SUCCESS_HOLD_STEPS, RigDeliveryCommand
from ..trossen_mug_lift.trossen_mug_lift_env_cfg import OBJECT_SPLIT_BASE_USD_PATH
from ..trossen_mug_lift.trossen_plant_cfg import (
    LIFT_PLANT_GOAL_TIME_PERIODS,
    LIFT_PLANT_VELOCITY_LIMITS,
    RIG_STUDENT_FINAL_LEARNING_RATE,
    RIG_STUDENT_PLACEMENT_SCALE,
    RIG_STUDENT_TEACHER_DRIVEN,
    apply_rig_student,
    apply_standard_step,
    scale_placement,
)
from .mdp import joint_speed_over_l2
from .trossen_sim2real_cfg import (
    S2R_PLANT,
    TrossenMugSlideTeacherEnvCfg,
    _apply_placement_shifts,
    apply_dev_video_camera,
    apply_rig_gripper,
)


@configclass
class TrossenSlideStdEnvCfg(TrossenMugSlideTeacherEnvCfg):
    """Slow slide teacher on the firmware plant. The mug is placed on its taped mark."""

    def __post_init__(self):
        if S2R_PLANT != "firmware":
            raise ValueError("The rig slide requires S2R_PLANT=firmware")
        super().__post_init__()
        self.episode_length_s = 12.0
        if self.actions.arm_action.cmd_brake:
            self.rewards.early_termination.params["term_keys"].append("command_fault")
            self.rewards.arm_overspeed = RewTerm(
                func=joint_speed_over_l2,
                weight=-10.0,
                params={"limit": self.actions.arm_action.cmd_vel_cap, **self.rewards.joint_vel.params},
            )
        self.commands.object_pose.resampling_time_range = (self.episode_length_s, self.episode_length_s)
        self.scene.object.spawn.usd_path = os.environ.get("S2R_MUG_USD", OBJECT_SPLIT_BASE_USD_PATH)
        # The camera task scatters the mug by 5 cm. Use the taped placement tolerance here.
        _apply_placement_shifts(self)
        for name, limit in LIFT_PLANT_VELOCITY_LIMITS.items():
            self.scene.robot.actuators[name].velocity_limit_sim = limit
        for term in (self.actions.arm_action, self.actions.gripper_action):
            term.goal_time_periods = (LIFT_PLANT_GOAL_TIME_PERIODS, LIFT_PLANT_GOAL_TIME_PERIODS)
        apply_standard_step(self)
        apply_dev_video_camera(self, eye=(-0.02, -1.4, 0.65), lookat=(-0.02, 0.15, 0.02))
        apply_rig_gripper(self)
        # The slide needs no grasp. Keep both carriages at their open home offsets in
        # simulation and in the exported affine target map, independent of exploration.
        self.actions.gripper_action.binary = False
        self.actions.gripper_action.scale = 0.0

        # Reward a controlled push once per metre. A stationary mug or arm short of
        # the goal earns nothing more. Only the completed task pays per second.
        self.commands.object_pose.class_type = RigDeliveryCommand
        self.rewards.upright_on_table.params["penalize_loss"] = True
        std.pay_improvements(self.rewards.reaching_object, 5.0)
        self.rewards.object_goal_tracking.params.update(max_speed=0.25, per_metre=True)
        self.rewards.object_goal_tracking.weight = 120.0
        self.rewards.object_goal_tracking_fine_grained.params.update(max_speed=0.10, min_up_cos=0.87)
        std.pay_improvements(self.rewards.object_goal_tracking_fine_grained, 10.0)
        self.rewards.arm_settled.weight = 0.0
        self.rewards.delivery.params.update(
            hold_steps=SUCCESS_HOLD_STEPS, min_up_cos=0.87, max_speed=0.05, home_std=2.0, require_settled=True
        )


@configclass
class TrossenSlideStdDistillEnvCfg(TrossenSlideStdEnvCfg):
    """A state student driven by encoder history, the fixed goal and previous actions."""

    def __post_init__(self):
        super().__post_init__()
        apply_rig_student(self)
        scale_placement(self, self.placement_scale())

    def placement_scale(self) -> float:
        return RIG_STUDENT_PLACEMENT_SCALE

    def teacher_driven_fraction(self) -> float:
        return RIG_STUDENT_TEACHER_DRIVEN

    def final_learning_rate(self) -> float:
        return RIG_STUDENT_FINAL_LEARNING_RATE


@configclass
class TrossenSlideStdDistillEnvCfg_PLAY(TrossenSlideStdDistillEnvCfg):
    """The exported student starts at the arm's home pose with a fresh history."""

    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_arm_start = None
        self.observations.student.enable_corruption = False
