# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO config for the mug hang: the mug lift's, under the shared experiment directory."""

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.trossen_mug_lift.agents.rsl_rl_ppo_cfg import (
    TrossenMugLiftPPORunnerCfg,
    TrossenRigStudentDistillationRunnerCfg,
)
from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import (
    RIG_ACTOR_OBS,
    STANDARD_HANG_DISCOUNT,
    STANDARD_HANG_STD_RANGE,
    STANDARD_HANG_STEPS_PER_ITERATION,
)


@configclass
class TrossenMugHangPPORunnerCfg(TrossenMugLiftPPORunnerCfg):
    run_name = "mug_hang"

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        # Longer credit horizon for the place->release->retreat chain (the
        # completion sits ~100 steps past the grasp), and normalized obs for
        # both networks: the reward refactor changes return scales anyway.
        self.algorithm.gamma = 0.99
        self.actor.obs_normalization = True
        self.critic.obs_normalization = True
        # Std floor 0.05 (2026-08-28; the 0.3 floor was a discovery crutch
        # from the pre-ratchet economy and became a PERMANENT jitter source:
        # a converged policy still sampled +/-0.3 rad on the wrist every step
        # and never looked settled). Hot start (init 1.5) explores; once the
        # hang is learned sigma is free to collapse to 0.05.
        self.actor.distribution_cfg.std_range = (0.05, 3.0)
        # entropy_coef 0.006 -> 0.0 (2026-08-28): with init_std 1.5 the bonus held
        # sigma at ~1.5 for 1000 iterations (entropy rising 13.8 -> 14.0) while
        # the MEAN policy placed the mug 60-86% of the time and the sampled
        # rollouts ~0.6%. The std floor (0.3) is the exploration guarantee; the
        # bonus only fought the anneal the pinch needs.
        self.algorithm.entropy_coef = 0.0


# ---------------------------------------------------------------------------
# Sim2real runners (Marco, 2026-09-08: the mug tree is the hardware task).
# Same pipeline policy as the slide's validated G1 recipe (24 steps/env, 2000
# distillation iterations, LSTM state student, epochs/gradient_length/lr/loss).
# The teacher tower must equal the TRAINED hang actor: the lift's [256, 128, 64]
# MLP with obs normalization ON (this runner turns it on) and a log-std head.
# ---------------------------------------------------------------------------
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlRNNModelCfg,
)

from isaaclab_tasks.contrib.trossen_mug_slide.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    VISION_OBS_SET,
    _vision_student_cfg,
)


@configclass
class TrossenMugHangDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 100
    experiment_name = "trossen_mug_lift"
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    student = RslRlRNNModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=3,
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0, std_type="log"),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=5,
        gradient_length=5,
        learning_rate=1e-3,
        loss_type="mse",
    )


@configclass
class TrossenMugHangFinetunePPORunnerCfg(TrossenMugHangPPORunnerCfg):
    """RL finetune of the distilled state student: the actor mirrors the LSTM student
    (the checkpoint bridge loads it as the actor), the critic sees the clean group."""

    obs_groups = {"actor": ["student"], "critic": ["policy"]}
    actor = RslRlRNNModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1),
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=3,
    )
    critic = RslRlRNNModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
        rnn_type="lstm",
        rnn_hidden_dim=256,
        rnn_num_layers=3,
    )

    def __post_init__(self):
        super().__post_init__()
        # The hang runner turns obs normalization on and widens the std range for its
        # teacher tower; the finetuned actor must mirror the distilled student instead.
        self.actor.obs_normalization = False
        self.critic.obs_normalization = False
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1)
        self.algorithm.learning_rate = 3.0e-5


@configclass
class TrossenMugHangVisionDistillationRunnerCfg(TrossenMugHangDistillationRunnerCfg):
    obs_groups = {"student": VISION_OBS_SET, "teacher": ["policy"]}
    student = _vision_student_cfg()


@configclass
class TrossenMugHangVisionFinetunePPORunnerCfg(TrossenMugHangFinetunePPORunnerCfg):
    """Actor = the CNN student on the camera groups; critic = a feed-forward tower on the
    clean group (a recurrent critic would make PPO batch rollouts as sequences)."""

    obs_groups = {"actor": VISION_OBS_SET, "critic": ["policy"]}
    actor = _vision_student_cfg()
    critic = RslRlMLPModelCfg(hidden_dims=[256, 256, 128], activation="elu", obs_normalization=False)


@configclass
class TrossenMugHangStdPPORunnerCfg(TrossenMugHangPPORunnerCfg):
    """The rig-standard hang: the hang runner with exploration noise held inside STANDARD_HANG_STD_RANGE, and an
    output layer that starts at zero."""

    def __post_init__(self):
        super().__post_init__()
        # S2R_ACTOR_OBS: the actor on the terms the rig supplies, the critic on the full state
        if RIG_ACTOR_OBS:
            self.obs_groups = {"actor": ["rig"], "critic": ["policy"]}
        # the discount the task's potential-based term is written for
        self.algorithm.gamma = STANDARD_HANG_DISCOUNT
        # the task's curricula turn learning iterations into env steps with this count
        if self.num_steps_per_env != STANDARD_HANG_STEPS_PER_ITERATION:
            raise ValueError(
                f"num_steps_per_env {self.num_steps_per_env} != STANDARD_HANG_STEPS_PER_ITERATION"
                f" {STANDARD_HANG_STEPS_PER_ITERATION}"
            )
        # a noise level shared by every state drifts up with the phases that want speed and takes the precision of
        # the hold and the threading with it; the ceiling is the starting value
        self.actor.distribution_cfg.init_std = STANDARD_HANG_STD_RANGE[1]
        self.actor.distribution_cfg.std_range = STANDARD_HANG_STD_RANGE
        self.actor.distribution_cfg.init_std_per_dim = None
        # the stock clamp leaves a std parameter that stepped over its ceiling without a gradient, and a std that
        # starts at the ceiling steps over it at once: this class keeps the parameter on the bound, where it can shrink
        self.actor.distribution_cfg.class_name = (
            "isaaclab_tasks.contrib.trossen_mug_lift.bounded_noise:BoundedGaussianDistribution"
        )
        # the initial mean action is zero, which holds every start pose: the recorded starts begin as held states,
        # not as whatever arm motion a random output layer commands
        self.actor.zero_init_output = True


@configclass
class TrossenMugHangOutcomePPORunnerCfg(TrossenMugHangStdPPORunnerCfg):
    """The rig-standard hang on the outcome reward: the critic also reads the episode's survival, and the learner
    sets the exploration noise inside OUTCOME_STD_RANGE, from its ceiling down."""

    def __post_init__(self):
        super().__post_init__()
        from ..trossen_hang_outcome_cfg import OUTCOME_STD_RANGE  # noqa: PLC0415

        self.obs_groups = {"actor": list(self.obs_groups["actor"]), "critic": ["policy", "outcome"]}
        self.actor.distribution_cfg.init_std = OUTCOME_STD_RANGE[1]
        self.actor.distribution_cfg.std_range = OUTCOME_STD_RANGE


@configclass
class TrossenMugHangStdDistillationRunnerCfg(TrossenRigStudentDistillationRunnerCfg):
    """The rig student of the rig-standard hang; the teacher tower is the hang's trained actor."""

    def __post_init__(self):
        super().__post_init__()
        self.teacher = TrossenMugHangStdPPORunnerCfg().actor
