# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO runner for the Trossen mug lift.

The Stationary AI cube task's rig-validated recipe (which itself mirrors the reference
Franka lift PPO), with the reference single-observation-group layout: no privileged /
teacher split -- the policy sees proprioception + object position directly, exactly as
the Franka cube lift does.
"""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class TrossenMugLiftPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # NaN observations are the object of study here, not a bug to abort on:
    # a fixed step that cannot resolve this contact drives joint state
    # non-finite, and the run has to survive that to record what it looks like.
    check_for_nan = False
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 50
    experiment_name = "trossen_mug_lift"

    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        # The lift's TESTED pinch guard, restored by ruling: a held pinch
        # survives only while sampled jitter stays inside the clamp's seat.
        # Wide-search tasks override in their own runner cfgs.
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5, std_type="log", std_range=(0.05, 1.5)),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TrossenMugLiftPlantPPORunnerCfg(TrossenMugLiftPPORunnerCfg):
    """Give the slow lift a longer return horizon and bound exploration for the shared gripper."""

    def __post_init__(self):
        super().__post_init__()
        from .. import rig_pick

        if rig_pick.enabled():
            self.algorithm.gamma = 0.99
            self.algorithm.entropy_coef = 0.0
        if rig_pick.shared_gripper():
            self.actor.distribution_cfg.class_name = (
                "isaaclab_tasks.contrib.trossen_mug_lift.bounded_noise:BoundedGaussianDistribution"
            )
            self.actor.distribution_cfg.std_range = (0.025, 0.5)


from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg  # noqa: E402


@configclass
class TrossenMugLiftPlantDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """State student for the rig, distilled from the plant lift teacher: an MLP over the student group's
    5-step history. The teacher tower equals the trained lift actor (this file's PPO actor: [256, 128, 64],
    no observation normalization, log-std head)."""

    num_steps_per_env = 24
    max_iterations = 300
    save_interval = 50
    experiment_name = "trossen_mug_lift"
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    student = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0, std_type="log"),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=5,
        gradient_length=5,
        learning_rate=1e-3,
        loss_type="mse",
    )


@configclass
class TrossenRigStudentDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """The rig student of a rig-standard task (trossen_plant_cfg.apply_rig_student), distilled from the task's
    teacher: an MLP over the ``student`` group's history, trained on its own rollouts toward the teacher's mean
    action. A task's runner sets ``teacher`` to its PPO runner's actor, so the trained actor loads into it whole."""

    num_steps_per_env = 24
    max_iterations = 900
    save_interval = 50
    experiment_name = "trossen_mug_lift"
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    student = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0, std_type="log"),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=5,
        gradient_length=5,
        learning_rate=1e-3,
        loss_type="mse",
    )


@configclass
class TrossenMugLiftStdPPORunnerCfg(TrossenMugLiftPPORunnerCfg):
    """The rig-standard lift: gamma 0.99, whose ~100-step horizon (3.3 s at 30 Hz) spans a slow carry that 0.98
    (1.7 s) does not. No entropy bonus: with a weak gradient it inflates the policy's noise instead of exploring
    usefully (the hang runner drops it for the same reason), and the reverse curriculum does the discovering."""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = 0.99
        self.algorithm.entropy_coef = 0.0
