# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO config for the mug flip: the mug lift's runner with its own
experiment tree and a wider exploration band."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlRNNModelCfg,
)

from isaaclab_tasks.contrib.trossen_mug_lift.agents.rsl_rl_ppo_cfg import TrossenMugLiftPPORunnerCfg


@configclass
class TrossenMugFlipPPORunnerCfg(TrossenMugLiftPPORunnerCfg):
    run_name = "mug_flip"
    experiment_name = "trossen_mug_flip"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = 0.99  # the staged economy's discount (hang_fsm_core.GAMMA)
        self.actor.obs_normalization = True
        self.critic.obs_normalization = True
        # Between the lift's pinch guard and the plate's hot search: the
        # flip needs the wrist reorientation DISCOVERED, then a pinch HELD.
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(
            # init_std 1.0 -> 0.1 (2026-08-28, measured): the handle pinch is a
            # fingertip-edge hold with ~6 mm of margin (bar 8 mm off the wall,
            # fingers 36 mm blocks) and the vendor gripper gain gives ~6 N at the
            # bar. A held bank start survives 30 steps of exploration 65-77% at
            # sigma 0.05, 14-17% at 0.15, ~0% at 0.3 -- at ANY arm scale, gripper
            # scale, gripper gain (10k/50k) or EMA smoothing tested. Wrist joints
            # (scale 1.5) still explore +-0.15 rad at 0.1.
            # Per-dimension (2026-08-28, probe_flip_lifted_state): the LIFTED pinch
            # survives 30 steps 36% at sigma 0.05 everywhere, 33% with wrist ROLL at
            # 0.15 (the doorknob axis is nearly free), 9% with wrist pitch/forearm
            # roll at 0.1, 2% at 0.1 everywhere. Action order: j0..j5, gripper x2.
            # rsl_rl's head takes a SCALAR init_std; the per-dimension split is applied
            # at launch with RSL_RESET_STD=0.05,0.05,0.05,0.05,0.05,0.15,0.05,0.05.
            init_std=0.05,
            std_type="log",
            std_range=(0.05, 2.5),
            # fast-L (2026-08-29): per-joint std j0..j5, carriage x2 -- roll joints wide, wrist pitch narrow
            init_std_per_dim=[0.12, 0.12, 0.12, 0.40, 0.05, 0.50, 0.30, 0.30],
        )
        self.actor.zero_init_output = True  # the initial mean holds the banked start (was RSL_ZERO_INIT_POLICY_HEAD=1)
        self.algorithm.entropy_coef = 0.0  # fast-L


@configclass
class TrossenMugFlipDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Teacher->student distillation for the flip, G1-true via the slide's
    validated runner: identical pipeline policy (24 steps/env, 2000
    iterations, LSTM student, epochs/gradient_length/lr/loss). Scene-specific
    only where forced: the teacher tower must equal the TRAINED flip actor
    ([256, 128, 64] MLP WITH obs normalization -- the flip trains with it
    on), and the student group is this env's sensor set."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 100
    experiment_name = "trossen_mug_flip"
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
class TrossenMugFlipFinetunePPORunnerCfg(TrossenMugFlipPPORunnerCfg):
    """RL finetune of the distilled flip student: asymmetric actor-critic.

    G1 pattern: the actor MUST mirror the distillation student architecture
    exactly so the distilled weights transfer (the same checkpoint bridge
    the slide's finetune runner documents)."""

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
        # The base flip runner re-arms its TEACHER-tower choices (obs-norm on,
        # per-dimension init_std, zero-init head) on whatever actor it finds;
        # the finetuned actor must mirror the DISTILLED STUDENT instead, so
        # undo them on the LSTM towers. Gamma 0.99 and entropy 0 stand.
        self.actor.obs_normalization = False
        self.critic.obs_normalization = False
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1)
        self.actor.zero_init_output = False
        self.algorithm.learning_rate = 3.0e-5


# Vision student for the flip: the slide's CNN tower on the same three camera groups.
from isaaclab_tasks.contrib.trossen_mug_slide.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    VISION_OBS_SET,
    _vision_student_cfg,
)


@configclass
class TrossenMugFlipVisionDistillationRunnerCfg(TrossenMugFlipDistillationRunnerCfg):
    obs_groups = {"student": VISION_OBS_SET, "teacher": ["policy"]}
    student = _vision_student_cfg()


@configclass
class TrossenMugFlipVisionFinetunePPORunnerCfg(TrossenMugFlipFinetunePPORunnerCfg):
    """RL finetune of the distilled flip vision student: actor = the CNN student on the
    camera groups, critic = a feed-forward tower on the clean privileged group. The critic
    must not be recurrent: a recurrent tower anywhere makes PPO batch rollouts as
    sequences, which the CNN actor cannot consume."""

    obs_groups = {"actor": VISION_OBS_SET, "critic": ["policy"]}
    actor = _vision_student_cfg()
    critic = RslRlMLPModelCfg(hidden_dims=[256, 256, 128], activation="elu", obs_normalization=False)
