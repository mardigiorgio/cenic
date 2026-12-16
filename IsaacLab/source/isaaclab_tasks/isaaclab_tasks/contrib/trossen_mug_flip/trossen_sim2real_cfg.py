# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2real pipeline for the Trossen mug flip: teacher -> student -> finetune.

The pipeline is the validated G1 walking recipe as already carried by the
slide series (``trossen_mug_slide/trossen_sim2real_cfg.py``): a TEACHER
trained in the dynamics-randomized world with clean privileged
observations, an LSTM STUDENT distilled from it on sensor-grade
observations only, and an RL FINETUNE of the student. The dynamics DR set
(mug material/mass/COM, table material, interval nudges) is imported from
the slide module — same mug, same table, same G1 lineage.

Scene-specific to the flip, and only these:

* Placement (2026-08-30, Marco's ruling): the rig protocol places the mug
  by tape measure on the shared mark — upside-down for this task — and
  every real episode starts from home. The teacher's world adds the
  slight-shift residual of that CORRECT setup: mug ±1 cm x/y and ±10° yaw
  around the authored inverted spawn (z pinned), home ±0.03 rad (the
  authored ``home_noise`` on the bank event's home path).
* All reset banks are OFF: their arm poses are authored against the exact
  mug spawn with no placement Jacobian (``track_object_xy`` never probed
  for this scene), so a jittered mug under a banked start would misalign
  the ~1 %-of-path pinch window — and the real rig cannot start banked.
  The teacher therefore FINE-TUNES the campaign's trained flip checkpoint
  (``--resume`` / ``load_run``) rather than discovering the flip from
  scratch without its banks.
* The student's sensor set: encoders (joint state), the table camera's mug
  pose estimate (position AND orientation — the flip cannot right an
  orientation it cannot see), and the policy's own action memory.
  ``handle_pinch`` (pad-contact flags) has no sensor on the rig and is
  NOT given to the student; the LSTM's history carries contact inference.
  ``tip_handle`` survives as FK + the estimated mug pose, with the camera
  noise. The ``policy`` group stays byte-identical — the trained teacher
  reads it, so its layout is load-bearing.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ..trossen_mug_slide.trossen_sim2real_cfg import (
    S2R_MUG_POSE_RANGE,
    _apply_teacher_dr,
)
from .trossen_mug_flip_env_cfg import TrossenMugFlipEnvCfg

_BANK_EVENTS = (
    "reset_arm_grasp_bank",
    "reset_arm_lift_bank",
    "reset_arm_rotate_bank",
    "reset_arm_hover_bank",
    "reset_arm_home_via_bank",
)


def _apply_placement_shifts(cfg) -> None:
    """Slight shifts of the (inverted) mug on its mark; home starts only.

    Home noise ±0.03 rad is already authored on the bank event's home path
    and serves every episode once the bank fractions are zero."""
    cfg.events.reset_object_position.params["pose_range"] = dict(S2R_MUG_POSE_RANGE)
    for name in _BANK_EVENTS:
        getattr(cfg.events, name).params["bank_fraction"] = 0.0


@configclass
class TrossenMugFlipS2REnvCfg(TrossenMugFlipEnvCfg):
    """Flip under slight placement shifts only (no dynamics DR): the
    ablation of the teacher's placement axis."""

    def __post_init__(self):
        super().__post_init__()
        _apply_placement_shifts(self)


@configclass
class TrossenMugFlipTeacherEnvCfg(TrossenMugFlipEnvCfg):
    """Flip teacher: the campaign task + dynamics DR + slight placement
    shifts, home starts only, clean privileged obs. Fine-tune the campaign
    checkpoint into this world."""

    def __post_init__(self):
        super().__post_init__()
        _apply_teacher_dr(self)
        _apply_placement_shifts(self)


@configclass
class TrossenMugFlipDistillEnvCfg(TrossenMugFlipTeacherEnvCfg):
    """Distillation stage for the flip: the teacher's randomized world with
    a second, sensor-grade ``student`` observation group."""

    def __post_init__(self):
        super().__post_init__()

        policy = self.observations.policy

        @configclass
        class StudentObsCfg(ObsGroup):
            joint_pos = ObsTerm(func=policy.joint_pos.func, noise=Unoise(n_min=-0.05, n_max=0.05))
            joint_vel = ObsTerm(func=policy.joint_vel.func, noise=Unoise(n_min=-2.0, n_max=2.0))
            object_position = ObsTerm(func=policy.object_position.func, noise=Unoise(n_min=-0.02, n_max=0.02))
            object_orientation = ObsTerm(func=policy.object_orientation.func, noise=Unoise(n_min=-0.05, n_max=0.05))
            target_object_position = ObsTerm(
                func=policy.target_object_position.func, params=dict(policy.target_object_position.params)
            )
            actions = ObsTerm(func=policy.actions.func, clip=(-6.0, 6.0))
            action_offset = ObsTerm(func=policy.action_offset.func, clip=(-6.0, 6.0))
            tip_handle = ObsTerm(
                func=policy.tip_handle.func,
                params=dict(policy.tip_handle.params),
                noise=Unoise(n_min=-0.02, n_max=0.02),
            )
            # no handle_pinch: the rig's gripper has no contact sensing.

            def __post_init__(self):
                self.enable_corruption = True
                self.concatenate_terms = True
                self.history_length = 5

        self.observations.student = StudentObsCfg()
        self.observations.policy.enable_corruption = False


# ---------------------------------------------------------------------------
# Vision student (Marco, 2026-09-06): the same three rig cameras as the slide's
# vision student; the flip's student drops every term derived from the mug pose
# (position, orientation, tip_handle), which the cameras must now carry.
# ---------------------------------------------------------------------------
from ..trossen_mug_slide.trossen_sim2real_cfg import (  # noqa: E402
    RIG_CAMERA_PRIMS,
    add_curtain_box,
    add_parked_right_arm,
    apply_visual_dr,
    image_obs_group,
    rig_camera_cfg,
)


@configclass
class TrossenMugFlipDistillVisionEnvCfg(TrossenMugFlipDistillEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        for name, rel in RIG_CAMERA_PRIMS.items():
            setattr(self.scene, name, rig_camera_cfg(rel))
            setattr(self.observations, name, image_obs_group(name))
        add_parked_right_arm(self)
        add_curtain_box(self)
        apply_visual_dr(self)
        self.observations.student.object_position = None
        self.observations.student.object_orientation = None
        self.observations.student.tip_handle = None
