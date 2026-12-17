# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Trossen Stationary AI mug SLIDE (push A to B without tipping)."""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_mug_slide_env_cfg:TrossenMugSlideEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlidePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_mug_slide_env_cfg:TrossenMugSlideEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlidePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-Teacher-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_sim2real_cfg:TrossenMugSlideTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlidePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-Distill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_sim2real_cfg:TrossenMugSlideDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlideDistillationRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-Finetune-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_sim2real_cfg:TrossenMugSlideDistillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlideFinetunePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-S2R-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_sim2real_cfg:TrossenMugSlideS2REnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlidePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-DistillVision-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_sim2real_cfg:TrossenMugSlideDistillVisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlideVisionDistillationRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Slide-Mug-Trossen-FinetuneVision-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.trossen_sim2real_cfg:TrossenMugSlideDistillVisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenMugSlideVisionFinetunePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="IsaacContrib-Reach-Trossen-Teacher-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_cfg:TrossenReachTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:TrossenReachPPORunnerCfg",
    },
)

# These tasks share the lift's five-step state student and matching feedforward teacher.
_runners = "isaaclab_tasks.contrib.trossen_mug_lift.agents.rsl_rl_ppo_cfg"
for _suffix, _env, _runner in (
    ("", "TrossenSlideStdEnvCfg", "TrossenMugLiftStdPPORunnerCfg"),
    ("-Distill", "TrossenSlideStdDistillEnvCfg", "TrossenRigStudentDistillationRunnerCfg"),
    ("-Distill-Play", "TrossenSlideStdDistillEnvCfg_PLAY", "TrossenRigStudentDistillationRunnerCfg"),
):
    gym.register(
        id=f"IsaacContrib-Slide-Mug-Trossen-Std{_suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rig_cfg:{_env}",
            "rsl_rl_cfg_entry_point": f"{_runners}:{_runner}",
        },
        disable_env_checker=True,
    )
