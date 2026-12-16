# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO config for the plate pick: the mug lift's, under the shared
experiment directory (one checkpoint tree for the whole rig family)."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from isaaclab_tasks.contrib.trossen_mug_lift.agents.rsl_rl_ppo_cfg import (
    TrossenMugLiftPPORunnerCfg,
    TrossenRigStudentDistillationRunnerCfg,
)
from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import RIG_ACTOR_OBS


@configclass
class TrossenPlatePickPPORunnerCfg(TrossenMugLiftPPORunnerCfg):
    run_name = "plate_pick"

    def __post_init__(self):
        super().__post_init__()
        # Hot search: the plate's pre-grasp discovery needs it.
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.5, std_type="log", std_range=(0.05, 3.0)
        )


@configclass
class TrossenBoardPickPPORunnerCfg(TrossenPlatePickPPORunnerCfg):
    """The board pick on the rig standard: gamma 0.99, whose ~100-step horizon (3.3 s at 30 Hz) spans a slow
    extraction that the lift's 0.98 (1.7 s) does not; quiet exploration, since the recorded starts do the
    discovering and a hot search on the plate's wide joint scales knocks the free rack over."""

    run_name = "board_pick"

    def __post_init__(self):
        super().__post_init__()
        # S2R_ACTOR_OBS: the actor on the terms the rig supplies, the critic on the full state
        if RIG_ACTOR_OBS:
            self.obs_groups = {"actor": ["rig"], "critic": ["policy"]}
        self.algorithm.gamma = 0.99
        # no entropy bonus: with a weak gradient it inflates the policy's noise instead of exploring usefully; the
        # pre-grasp starts do the discovering
        self.algorithm.entropy_coef = 0.0
        # the initial mean action is zero, which holds every start pose: the recorded starts begin as held states,
        # not as whatever arm motion a random output layer commands
        self.actor.zero_init_output = True
        # small exploration noise that can shrink but not grow: the board hangs from a two-pad pinch like a pendulum,
        # arm jitter pumps its swing and levers the free rack (probe_board_held_reset.py --noise), and a noise level
        # shared by every state drifts up with the phases that want speed and takes the hold's precision with it
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=0.15, std_type="log", std_range=(0.05, 0.15)
        )


@configclass
class TrossenBoardPickDistillationRunnerCfg(TrossenRigStudentDistillationRunnerCfg):
    """The rig student of the board pick; the teacher tower is the board's trained actor."""

    def __post_init__(self):
        super().__post_init__()
        self.teacher = TrossenBoardPickPPORunnerCfg().actor
