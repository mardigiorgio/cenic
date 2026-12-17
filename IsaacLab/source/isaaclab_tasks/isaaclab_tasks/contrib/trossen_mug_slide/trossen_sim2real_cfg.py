# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2real variant of the Trossen mug slide: the domain-randomized TEACHER
environment for the teacher->student distillation pipeline.

The randomization set mirrors the in-house-validated G1 walking recipe
(``core/velocity/velocity_env_cfg.py``), adapted to manipulation scale:
multiplicative log-uniform mass, per-shape friction bucketing, small COM
shifts, and interval nudges standing in for real-world disturbances. The
teacher keeps CLEAN privileged observations (exact object state) — dynamics
are randomized, sensors are not; heavy sensor corruption belongs to the
camera STUDENT, which is distilled from this teacher with rsl_rl's
distillation runner.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from ..trossen_mug_lift import assets
from . import mdp, visual_dr
from .trossen_mug_slide_env_cfg import TrossenMugSlideEnvCfg

# The bracket of the factor on the mug's authored mass. The authored mass is the source model's, not a weighing of the
# rig's mug, so the bracket runs from it up to the mass of plastic mugs of the same maker and size.
# S2R_MUG_MASS_SCALE="<low>,<high>" replaces it with a bracket around a weighed mug.
_MUG_MASS_SCALE = tuple(float(v) for v in os.environ.get("S2R_MUG_MASS_SCALE", "").split(",") if v) or (1.0, 4.5)
if len(_MUG_MASS_SCALE) != 2 or not 0.0 < _MUG_MASS_SCALE[0] <= _MUG_MASS_SCALE[1]:
    raise ValueError(f"S2R_MUG_MASS_SCALE must be '<low>,<high>' with 0 < low <= high, got {_MUG_MASS_SCALE}")


def _apply_teacher_dr(cfg) -> None:
    """Attach the shared dynamics-randomization set to a task cfg's events."""
    # The mug is from an object set authored with REAL measured values of a
    # mug Marco owns (2026-08-30), so its brackets model residuals only —
    # wear, dust, moisture on a KNOWN object — not an unknown one.
    cfg.events.mug_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (0.15, 0.3),
            "dynamic_friction_range": (0.15, 0.3),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    # Mass: a bracket around one known object's, not a range of objects.
    cfg.events.mug_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "mass_distribution_params": _MUG_MASS_SCALE,
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    # COM: a few millimeters of model residual on the measured object. ICF
    # reads body_com live from the model, unlike the MJWarp path where the G1
    # recipe disables this term.
    cfg.events.mug_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "com_range": {"x": (-0.003, 0.003), "y": (-0.003, 0.003), "z": (-0.005, 0.005)},
        },
    )
    # Tabletop friction: the real table is FINISHED WOOD (Marco, 2026-08-30),
    # so the bracket spans slick varnish to raw-ish wood around the authored
    # 0.6 — never up to rubber-grippy. The mug-table pair IS the slide's
    # dynamics, so this is the bracket that decides where the mug parks.
    cfg.events.table_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="tabletop_link"),
            "static_friction_range": (0.20, 0.50),
            "dynamic_friction_range": (0.20, 0.50),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    # Actuator gain DR (the G1 idea that matters most on this rig): the real
    # firmware runs a position cascade whose effective kp/kv differ from the
    # vendor MuJoCo gains the sim authors (hardware brief B28), so the policy
    # must not overfit one stiffness. Per-world scale around the vendor
    # values, arm and gripper separately — the pinch rides ~6 N of gripper
    # force and deserves its own bracket.
    # UNVALIDATED on the ICF backend: whether startup-scaled gains reach the
    # implicit PD (K = dt·kp + kd) needs a one-off probe (zero one world's kp
    # and watch the arm sag) before a teacher run is trusted.
    cfg.events.arm_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names="follower_left_joint_[0-5]"),
            "stiffness_distribution_params": (1 / 1.2, 1.2),
            "damping_distribution_params": (1 / 1.3, 1.3),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    cfg.events.gripper_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]
            ),
            "stiffness_distribution_params": (1 / 1.2, 1.2),
            "damping_distribution_params": (1 / 1.2, 1.2),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    # No interval push (Marco, 2026-08-30): the rig is stationary and the
    # placement correct — a mid-episode velocity kick models nothing real
    # here and would break held grasps unrealistically.


# Marco's smoothing weights (2026-09-08): 10x the slide's action-rate and jerk
# penalties and 4x its joint-velocity penalty, for a deployable, non-jerky
# policy. They cost no success in his runs (0.736 vs 0.723). Command-line
# overridable (env.rewards.action_rate.weight=...).
SMOOTH_ACTION_RATE_W = -0.03
SMOOTH_ACTION_JERK_W = -0.01
SMOOTH_JOINT_VEL_W = -0.002


def _apply_smoothness(cfg) -> None:
    """Raise the task's motion penalties to the sim2real weights, creating the terms
    on a task that has none (the hang's economy carries only action_l2)."""
    from isaaclab.managers import RewardTermCfg as RewTerm

    if getattr(cfg.rewards, "action_rate", None) is None:
        cfg.rewards.action_rate = RewTerm(func=mdp.arm_action_rate_l2, weight=SMOOTH_ACTION_RATE_W)
    else:
        cfg.rewards.action_rate.weight = SMOOTH_ACTION_RATE_W
    if getattr(cfg.rewards, "action_jerk", None) is None:
        cfg.rewards.action_jerk = RewTerm(func=mdp.arm_action_jerk_l2, weight=SMOOTH_ACTION_JERK_W)
    else:
        cfg.rewards.action_jerk.weight = SMOOTH_ACTION_JERK_W
    if getattr(cfg.rewards, "joint_vel", None) is None:
        cfg.rewards.joint_vel = RewTerm(
            func=mdp.joint_vel_l2,
            weight=SMOOTH_JOINT_VEL_W,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["follower_left_joint_[0-5]"])},
        )
    else:
        cfg.rewards.joint_vel.weight = SMOOTH_JOINT_VEL_W


# Hold gate (2026-09-08): the campaign's optimal slide is a FLICK (mug batted to the
# spot in 0.4 s, arm retreats 1 m and freezes) because the goal annuity never asked
# where the arm was. The teacher pays goal income only while the end effector is
# within HOLD_EE_MAX of the mug: push it there and stay with it.
HOLD_EE_MAX = 0.15


def _apply_hold_gate(cfg, ee_max: float = HOLD_EE_MAX) -> None:
    for name in ("object_goal_tracking", "object_goal_tracking_fine_grained", "arm_settled"):
        term = getattr(cfg.rewards, name, None)
        if term is not None:
            term.params["ee_max"] = ee_max


# Delivery stage machine and upright income (Marco, 2026-09-08): the slide should
# push the mug to the goal, then peel the arm away and settle; standing upright on
# the table is paid every step, not only required.
UPRIGHT_ON_TABLE_W = 2.0


def _apply_delivery_fsm(cfg) -> None:
    from isaaclab.managers import RewardTermCfg as RewTerm

    cfg.rewards.upright_on_table = RewTerm(func=mdp.object_upright_on_table, weight=UPRIGHT_ON_TABLE_W)
    # every centimetre of the approach pays (push stage only): the capped arm never found
    # the tanh kernel's range from home on its own (Marco, 2026-09-12)
    cfg.rewards.reaching_progress = RewTerm(func=mdp.object_progress, weight=20.0, params={"clip": 0.05})
    cfg.rewards.delivery = RewTerm(
        func=mdp.delivery_fsm,
        weight=1.0,
        params={
            "command_name": "object_pose",
            "goal_tol": 0.05,
            "hold_steps": 15,
            "home_std": 0.5,
            "home_tol": 0.15,
            "home_w": 8.0,
            "home_bonus_w": 4.0,
            "disturb_w": -8.0,
        },
    )


# Smoothing weight ramp (Marco, 2026-09-08, "the tree is stuck"): the 10x penalties tax
# the sampled action, so PPO shrinks its exploration noise before discovery. Start at
# the campaign-level weights and reach the sim2real weights between RAMP_START_ITER
# and RAMP_END_ITER (24 env steps per PPO iteration).
RAMP_START_ITER = 400
RAMP_END_ITER = 800
STEPS_PER_ITER = 24
CAMPAIGN_SMOOTH_W = {"action_rate": -3e-3, "action_jerk": -1e-3, "joint_vel": -5e-4}


# S2R_RAMPS_DONE=1: the run warm-starts a policy that has already discovered the
# task, so every ramped penalty starts at its END weight and no ramp curriculum is
# attached. Without it the curricula count env steps from zero in EVERY run, so a
# warm start replays the ramp and the penalties are never at strength for long.
RAMPS_DONE = os.environ.get("S2R_RAMPS_DONE", "0") == "1"


def _apply_smoothness_ramp(cfg) -> None:
    from isaaclab.managers import CurriculumTermCfg as CurrTerm

    targets = {
        "action_rate": SMOOTH_ACTION_RATE_W,
        "action_jerk": SMOOTH_ACTION_JERK_W,
        "joint_vel": SMOOTH_JOINT_VEL_W,
    }
    for name, end_w in targets.items():
        if RAMPS_DONE:
            getattr(cfg.rewards, name).weight = end_w
            continue
        getattr(cfg.rewards, name).weight = CAMPAIGN_SMOOTH_W[name]
        setattr(
            cfg.curriculum,
            f"ramp_{name}",
            CurrTerm(
                func=mdp.ramp_reward_weight,
                params={
                    "term_name": name,
                    "start_weight": CAMPAIGN_SMOOTH_W[name],
                    "end_weight": end_w,
                    "start_step": RAMP_START_ITER * STEPS_PER_ITER,
                    "end_step": RAMP_END_ITER * STEPS_PER_ITER,
                },
            ),
        )


# Actuation DR for the STUDENT's world, ported from the G1 hardware DR
# (contrib/g1_29_dofs): per-episode 0-2 step action delay with first-order lag on
# both action terms, and a wider servo-gain bracket whose soft side covers a
# real servo answering slower than the model. The teacher keeps its own world.
# The brackets come from the environment so a world can be narrowed to what the rig
# measured (2026-09-12: the rig's joints follow a setpoint within one control step and
# its step response matches the vendor gains with about 30 % more overshoot):
#   S2R_DELAY_STEPS=0,1  S2R_LAG_BETA=0.8,1.0  S2R_ARM_KP=0.8,1.2  S2R_ARM_KD=0.7,1.2


def _pair(name: str, default: tuple, cast=float) -> tuple:
    raw = os.environ.get(name)
    if not raw:
        return default
    lo, hi = (cast(v) for v in raw.split(","))
    return (lo, hi)


ACTUATION_DELAY_STEPS = _pair("S2R_DELAY_STEPS", (0, 2), int)
ACTUATION_LAG_BETA = _pair("S2R_LAG_BETA", (0.5, 1.0))
STUDENT_ARM_STIFFNESS = _pair("S2R_ARM_KP", (0.6, 1.2))
STUDENT_ARM_DAMPING = _pair("S2R_ARM_KD", (0.6, 1.3))


# The carriages travel 0 to 0.044 m. The campaign's gripper term clips the TARGET at
# +-6 (meaningless for a prismatic joint): a saturated action commanded targets 0.9 m
# outside the range, the 400 N / kp 1000 actuator slammed the carriage into its hard
# stop, and the solver's limit impulse put thousands of m/s on it (robot_abnormal,
# measured 2026-09-11: every trip was a carriage at its limit with no sensed contact).
GRIPPER_TARGET_CLIP = (
    (0.0, 0.044) if os.environ.get("S2R_GRIPPER_CLIP", "1") == "1" else (-6.0, 6.0)
)  # =0 replays the old world


# Commanded ARM targets clipped to the joint ranges of the rig USD (degrees there:
# +-175, 0..180, 0..135, +-90, +-90, +-180) minus a 0.05 rad margin, so no command can
# drive a joint into its hard stop (Marco, 2026-09-11: "limit the joint positions").
ARM_JOINT_CLIP = {
    "follower_left_joint_0": (-3.00, 3.00),
    "follower_left_joint_1": (0.05, 3.09),
    "follower_left_joint_2": (0.05, 2.31),
    "follower_left_joint_3": (-1.52, 1.52),
    "follower_left_joint_4": (-1.52, 1.52),
    "follower_left_joint_5": (-3.09, 3.09),
}
# Servo velocity caps, WAY down (Marco, 2026-09-11): rad/s per actuator group. The
# cfg applies them (S2R_CAP_SCALE=<x> scales all three for a battery cell).
_CAP_SCALE = float(os.environ.get("S2R_CAP_SCALE", "1.0"))
S2R_VELOCITY_CAPS = {
    "left_shoulder": 0.5 * _CAP_SCALE,
    "left_wrist_pitch": 0.75 * _CAP_SCALE,
    "left_wrist_distal": 0.75 * _CAP_SCALE,
}
S2R_SLIDE_EPISODE_S = 8.0  # the slower arm needs the time (was 5 s)


# S2R_LAG_JITTER=1: the delay and the lag coefficient re-draw at every control step
# (the delay never reaching back past last step's target) instead of once per episode.
ACTUATION_JITTER_PER_STEP = os.environ.get("S2R_LAG_JITTER", "0") == "1"


# The identified plant (rig session 2026-09-23, to_rig/sysid/rig_2026-09-23): the controller moves
# 1/N of the remaining error per period at goal_time N periods, its inner loop answers in about
# 10 ms after a 10 ms transport delay, it holds a setpoint with no gravity sag, and its torque
# ceiling is the nominal limit over the effort correction. S2R_PLANT=legacy restores the
# delay-plus-lag world the earlier students trained in.
S2R_PLANT = os.environ.get("S2R_PLANT", "firmware")
S2R_GOAL_TIME_PERIODS = _pair("S2R_GOAL_TIME_PERIODS", (2.8, 3.3))
S2R_DELAY_SUBSTEPS = int(os.environ.get("S2R_DELAY_SUBSTEPS", "1"))
S2R_GAIN_SCALE = float(os.environ.get("S2R_GAIN_SCALE", "4.0"))
S2R_EFFORT_LIMITS = {"left_shoulder": 27.0 / 1.3, "left_wrist_pitch": 7.0 / 1.2, "left_wrist_distal": 7.0 / 1.2}
# S2R_JOINT_FRICTION="f0,f1,f2,f3,f4,f5": Coulomb friction torque per arm joint [N m] (Newton's joint frictionloss;
# honoured by the MuJoCo solvers, a no-op under ICF). S2R_JOINT_ARMATURE: rotor inertia per arm joint [kg m^2].
S2R_JOINT_FRICTION = (
    [float(x) for x in os.environ["S2R_JOINT_FRICTION"].split(",")] if os.environ.get("S2R_JOINT_FRICTION") else None
)
S2R_JOINT_ARMATURE = (
    [float(x) for x in os.environ["S2R_JOINT_ARMATURE"].split(",")] if os.environ.get("S2R_JOINT_ARMATURE") else None
)
_ARM_GROUP_JOINTS = {"left_shoulder": (0, 1, 2), "left_wrist_pitch": (3,), "left_wrist_distal": (4, 5)}


# S2R_CMD_VEL_CAP / S2R_CMD_ACC_CAP: the rig deploy loop's command shaping (--vel_cap / --acc_cap) on the arm
# action, so the policy trains under the commands the rig receives. 0 = off.
S2R_CMD_VEL_CAP = float(os.environ.get("S2R_CMD_VEL_CAP", "0"))
S2R_CMD_ACC_CAP = float(os.environ.get("S2R_CMD_ACC_CAP", "0"))
# S2R_CMD_ACC_FROM_MOTION=1: the acceleration cap reads the joint's motion from its positions at the two commands
S2R_CMD_ACC_FROM_MOTION = os.environ.get("S2R_CMD_ACC_FROM_MOTION", "0") == "1"
# S2R_CMD_BRAKE=1: the shaped command brakes in time to end on the policy's target (a point-to-point profile under
# the two caps), where the default law only starts slowing once the target is inside one step's reach and runs past
# it. The rig loop must shape its commands the same way.
S2R_CMD_BRAKE = os.environ.get("S2R_CMD_BRAKE", "0") == "1"
# S2R_CMD_LEAD=<rad>: the largest lead of the shaped command over the measured joint position. With the speed cap set
# far above any move and no acceleration cap, the lead is the whole shaping: the command is the policy's target, at
# most this far from where the joint is.
S2R_CMD_LEAD = float(os.environ.get("S2R_CMD_LEAD", "0.3"))
# S2R_ARM_RELATIVE_STEP=<rad>: relative arm actions, the target moves at most this far per control step.
S2R_ARM_RELATIVE_STEP = float(os.environ.get("S2R_ARM_RELATIVE_STEP", "0"))


def _firmware(action_cfg, clip=None, arm=False):
    return mdp.FirmwareJointPositionActionCfg(
        cmd_vel_cap=S2R_CMD_VEL_CAP if arm else 0.0,
        cmd_acc_cap=S2R_CMD_ACC_CAP if arm else 0.0,
        cmd_acc_from_motion=S2R_CMD_ACC_FROM_MOTION,
        cmd_brake=S2R_CMD_BRAKE if arm else False,
        cmd_lead=S2R_CMD_LEAD,
        relative_step=S2R_ARM_RELATIVE_STEP if arm else 0.0,
        asset_name=action_cfg.asset_name,
        joint_names=list(action_cfg.joint_names),
        scale=action_cfg.scale,
        use_default_offset=action_cfg.use_default_offset,
        clip=action_cfg.clip if clip is None else clip,
        goal_time_periods=S2R_GOAL_TIME_PERIODS,
        plan_from_measured=os.environ.get("S2R_PLAN_FROM_MEASURED", "0") == "1",
        delay_substeps=S2R_DELAY_SUBSTEPS,
        delay_velocity=S2R_CMD_BRAKE,
    )


def _delayed(action_cfg, clip=None):
    return mdp.DelayedJointPositionActionCfg(
        asset_name=action_cfg.asset_name,
        joint_names=list(action_cfg.joint_names),
        scale=action_cfg.scale,
        use_default_offset=action_cfg.use_default_offset,
        clip=action_cfg.clip if clip is None else clip,
        min_delay=ACTUATION_DELAY_STEPS[0],
        max_delay=ACTUATION_DELAY_STEPS[1],
        lag_beta_range=ACTUATION_LAG_BETA,
        jitter_per_step=ACTUATION_JITTER_PER_STEP,
    )


# The rig gripper's squeeze. WidowX AI spec: max gripping force 100 N; the driver scales the force limit by a factor
# whose default is not documented, so the squeeze the rig applies is unmeasured. A position drive stiff enough to
# reach its force limit within 5 mm of blocked travel presses an object with that limit per carriage; the vendor
# spring (1000 N/m to a fully closed target) presses kp x opening, a few newtons on a 1 cm board.
S2R_GRIP_FORCE_N = float(os.environ.get("S2R_GRIP_FORCE_N", "50"))
# S2R_GRIP_FORCE_RANGE_N="<low>,<high>": the squeeze is drawn per episode from this bracket instead (a squeeze that is
# not measured is a parameter to be robust to, like the arm's gains).
S2R_GRIP_FORCE_RANGE_N = tuple(float(v) for v in os.environ.get("S2R_GRIP_FORCE_RANGE_N", "").split(",") if v)
if S2R_GRIP_FORCE_RANGE_N and (
    len(S2R_GRIP_FORCE_RANGE_N) != 2 or not 0.0 < S2R_GRIP_FORCE_RANGE_N[0] <= S2R_GRIP_FORCE_RANGE_N[1]
):
    raise ValueError(
        f"S2R_GRIP_FORCE_RANGE_N must be '<low>,<high>' with 0 < low <= high, got {S2R_GRIP_FORCE_RANGE_N}"
    )
S2R_GRIP_STIFFNESS = float(os.environ.get("S2R_GRIP_STIFFNESS", "10000"))  # [N/m]
S2R_GRIP_DAMPING = 2.0 * (S2R_GRIP_STIFFNESS * 0.1) ** 0.5  # [N s/m]: critical for the carriage's 0.1 kg armature


# S2R_DEV_VIDEO=1: reward-development videos for W&B (train.py --video --viz newton). The viewer draws env 0 only from a
# fixed close camera, so the recording shows one arm at work instead of the whole grid and rendering stays cheap.
S2R_DEV_VIDEO = os.environ.get("S2R_DEV_VIDEO", "0") == "1"


def apply_dev_video_camera(cfg, eye: tuple[float, float, float], lookat: tuple[float, float, float]) -> None:
    """Reward-development recording camera on env 0 (only when S2R_DEV_VIDEO=1). ``eye`` and ``lookat`` are in the env
    frame and are moved to env 0's origin on the scene's centred grid (isaaclab.cloner.grid_transforms). train.py sets
    the env count after the task config is built, so the launch passes it as S2R_DEV_VIDEO_NUM_ENVS. The viewer draws
    the collision shapes: the physics model must hold the same shapes, in the same order, as in a run without a
    viewer, because the material randomization events address an asset's shapes as one contiguous range and
    visual-only shapes in the model break that range."""
    if not S2R_DEV_VIDEO:
        return
    physics = cfg.sim.physics
    for preset in [physics, *vars(physics).values()]:
        if hasattr(preset, "load_visual_shapes"):
            preset.load_visual_shapes = False
    import math  # noqa: PLC0415

    from isaaclab_visualizers.newton import NewtonVisualizerCfg  # noqa: PLC0415

    n = int(os.environ.get("S2R_DEV_VIDEO_NUM_ENVS", cfg.scene.num_envs))
    rows = int(math.ceil(n / math.sqrt(n)))
    cols = int(math.ceil(n / rows))
    spacing = cfg.scene.env_spacing
    origin = ((rows - 1) / 2.0 * spacing, -(cols - 1) / 2.0 * spacing, 0.0)
    cfg.sim.visualizer_cfgs = [
        NewtonVisualizerCfg(
            headless=True,
            eye=tuple(o + e for o, e in zip(origin, eye)),
            lookat=tuple(o + t for o, t in zip(origin, lookat)),
            visible_env_indices=[0],
            show_collision=True,
            window_width=960,
            window_height=540,
        )
    ]


# S2R_GRIP_BINARY=1: the gripper action is a binary open/close (FirmwareJointPositionActionCfg.binary).
S2R_GRIP_BINARY = os.environ.get("S2R_GRIP_BINARY", "0") == "1"
# The binary gripper's dead band (FirmwareJointPositionActionCfg.binary_latch, binary_latch_close): it opens when the
# mean gripper action rises above S2R_GRIP_LATCH, closes when it falls below -S2R_GRIP_LATCH_CLOSE, and keeps its state
# in between. Closing takes the smaller action: a grasp has to be tried readily to be learned, and a hold must not be
# lost to the policy's noise.
S2R_GRIP_LATCH = float(os.environ.get("S2R_GRIP_LATCH", "0.65"))
S2R_GRIP_LATCH_CLOSE = float(os.environ.get("S2R_GRIP_LATCH_CLOSE", "0.45"))


def apply_rig_gripper(cfg) -> None:
    """The rig-standard gripper (RIG_STANDARD.md): stiff position drive, force-limited at S2R_GRIP_FORCE_N; with
    S2R_GRIP_BINARY, a latched binary open/close action on the firmware move law."""
    act = cfg.scene.robot.actuators["left_gripper"]
    act.stiffness = S2R_GRIP_STIFFNESS
    act.damping = S2R_GRIP_DAMPING
    act.effort_limit_sim = S2R_GRIP_FORCE_N
    if S2R_GRIP_FORCE_RANGE_N:
        cfg.events.grip_force = EventTerm(
            func=mdp.randomize_grip_force,
            mode="reset",
            params={
                "force_range": S2R_GRIP_FORCE_RANGE_N,
                "asset_cfg": SceneEntityCfg("robot", joint_names=list(act.joint_names_expr)),
            },
        )
    if S2R_GRIP_BINARY:
        cfg.actions.gripper_action.binary = True
        cfg.actions.gripper_action.binary_open = GRIPPER_TARGET_CLIP[1]
        cfg.actions.gripper_action.binary_close = GRIPPER_TARGET_CLIP[0]
        cfg.actions.gripper_action.binary_latch = S2R_GRIP_LATCH
        cfg.actions.gripper_action.binary_latch_close = S2R_GRIP_LATCH_CLOSE


def _apply_actuation_dr(cfg) -> None:
    """The identified plant on the arm and gripper action terms and actuators (or the legacy
    delay-plus-lag world), the servo velocity caps, and the arm-gain bracket."""
    shape = _delayed if S2R_PLANT == "legacy" else _firmware
    if shape is _firmware:
        cfg.actions.arm_action = _firmware(cfg.actions.arm_action, clip=dict(ARM_JOINT_CLIP), arm=True)
        if cfg.actions.arm_action.cmd_brake:
            from isaaclab.managers import TerminationTermCfg as DoneTerm

            cfg.terminations.command_fault = DoneTerm(func=mdp.command_profile_fault)
    else:
        cfg.actions.arm_action = shape(cfg.actions.arm_action, clip=dict(ARM_JOINT_CLIP))
    for name, cap in S2R_VELOCITY_CAPS.items():
        cfg.scene.robot.actuators[name].velocity_limit_sim = cap
    cfg.actions.gripper_action = shape(cfg.actions.gripper_action, clip={".*": GRIPPER_TARGET_CLIP})
    if S2R_PLANT != "legacy":
        cfg.scene.robot.spawn.rigid_props.disable_gravity = True
        for name, limit in S2R_EFFORT_LIMITS.items():
            act = cfg.scene.robot.actuators[name]
            act.stiffness = float(act.stiffness) * S2R_GAIN_SCALE
            act.damping = float(act.damping) * S2R_GAIN_SCALE
            act.effort_limit_sim = limit
    for name, idx in _ARM_GROUP_JOINTS.items():
        act = cfg.scene.robot.actuators[name]
        if S2R_JOINT_FRICTION is not None:
            act.friction = {f"follower_left_joint_{i}": S2R_JOINT_FRICTION[i] for i in idx}
        if S2R_JOINT_ARMATURE is not None:
            act.armature = {f"follower_left_joint_{i}": S2R_JOINT_ARMATURE[i] for i in idx}
    cfg.events.arm_gains.params["stiffness_distribution_params"] = STUDENT_ARM_STIFFNESS
    cfg.events.arm_gains.params["damping_distribution_params"] = STUDENT_ARM_DAMPING


@configclass
class TrossenMugSlideTeacherEnvCfg(TrossenMugSlideEnvCfg):
    """Slide teacher: slidev1 rewards + dynamics randomization + slight
    placement shifts (2026-08-30), clean privileged obs, sim2real smoothing
    weights, the hold gate on goal income, upright income and the delivery
    stage machine."""

    def __post_init__(self):
        super().__post_init__()
        _apply_teacher_dr(self)
        _apply_actuation_dr(self)  # delay-aware teacher (Marco, 2026-09-11)
        _apply_placement_shifts(self, xy=SLIDE_MUG_SPAWN_HALF_M)
        _apply_smoothness(self)
        _apply_hold_gate(self)
        _apply_delivery_fsm(self)
        self.episode_length_s = S2R_SLIDE_EPISODE_S


@configclass
class TrossenMugSlideDistillEnvCfg(TrossenMugSlideTeacherEnvCfg):
    """Distillation stage for the slide: the teacher's randomized world with
    a second, heavy-noise ``student`` observation group. The ``policy`` group
    stays byte-identical to the frozen slidev1 recipe — the trained teacher
    checkpoint reads it, so its layout is load-bearing."""

    def __post_init__(self):
        super().__post_init__()

        policy = self.observations.policy

        @configclass
        class StudentObsCfg(ObsGroup):
            joint_pos = ObsTerm(func=policy.joint_pos.func, noise=Unoise(n_min=-0.05, n_max=0.05))
            joint_vel = ObsTerm(func=policy.joint_vel.func, noise=Unoise(n_min=-2.0, n_max=2.0))
            object_position = ObsTerm(func=policy.object_position.func, noise=Unoise(n_min=-0.02, n_max=0.02))
            target_object_position = ObsTerm(
                func=policy.target_object_position.func, params=dict(policy.target_object_position.params)
            )
            actions = ObsTerm(func=policy.actions.func, clip=(-6.0, 6.0))

            def __post_init__(self):
                self.enable_corruption = True
                self.concatenate_terms = True
                self.history_length = 5

        self.observations.student = StudentObsCfg()
        self.observations.policy.enable_corruption = False


# Placement-error model (2026-08-30, Marco's ruling): the rig is set up by
# tape measure (trossen_mug_lift/REAL_SETUP.md), so position and orientation
# are CORRECT and the residual is slight — a hand-placed mug on a taped mark
# and the home pose the driver actually reaches. Part of the TEACHER's world
# alongside the dynamics DR; also available alone as the -S2R variant.
S2R_MUG_XY_SHIFT_M = 0.01
S2R_MUG_YAW_SHIFT_RAD = 0.17
S2R_ARM_HOME_SHIFT_RAD = 0.03

S2R_MUG_POSE_RANGE = {
    "x": (-S2R_MUG_XY_SHIFT_M, S2R_MUG_XY_SHIFT_M),
    "y": (-S2R_MUG_XY_SHIFT_M, S2R_MUG_XY_SHIFT_M),
    "z": (0.0, 0.0),
    "yaw": (-S2R_MUG_YAW_SHIFT_RAD, S2R_MUG_YAW_SHIFT_RAD),
}


# The slide's mug spawns over a 10 x 10 cm area (2026-09-11, on advice relayed by
# Marco): with the mug within 1 cm of its mark a student succeeds from a memorized
# trajectory and never looks; a wide spawn makes the cameras the only way to know
# where to push. The blind battery cell is the check.
SLIDE_MUG_SPAWN_HALF_M = float(os.environ.get("S2R_SLIDE_SPAWN_HALF", "0.05"))


def _apply_placement_shifts(cfg, xy: float = S2R_MUG_XY_SHIFT_M) -> None:
    """Shifts of the mug on its mark (+-xy in x and y, +-S2R_MUG_YAW_SHIFT_RAD) and of
    the arm's home pose."""
    pose = dict(S2R_MUG_POSE_RANGE)
    pose["x"], pose["y"] = (-xy, xy), (-xy, xy)
    cfg.events.reset_object_position.params["pose_range"] = pose
    # The slide has no arm-start term (pure default home); the shift adds one.
    cfg.events.randomize_arm_start = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-S2R_ARM_HOME_SHIFT_RAD, S2R_ARM_HOME_SHIFT_RAD),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names="follower_left_joint_[0-5]"),
        },
    )


@configclass
class TrossenMugSlideS2REnvCfg(TrossenMugSlideEnvCfg):
    """Slide under slight placement shifts only (no dynamics DR): the
    ablation of the teacher's placement axis."""

    def __post_init__(self):
        super().__post_init__()
        _apply_placement_shifts(self)


# ---------------------------------------------------------------------------
# Vision student (Marco, 2026-09-06): the deployable policy must SEE the mug
# through the rig's three D405 cameras. The teacher and its DR world are the
# ones above; only the student's inputs change: three RGB images from the
# vendor's calibrated camera prims (cam_high, cam_low, the gripper cam_left)
# plus proprioception WITHOUT the mug position. Requires Kit rendering, so it
# trains through scripts/reinforcement_learning/train_vision.py (Kit first).
# ---------------------------------------------------------------------------
from isaaclab.sensors import TiledCameraCfg  # noqa: E402

# The cameras render at twice the student's 80 x 60 so the table crop (visual_dr.TABLE_CROP,
# about 70 % of cam_high's width and 40 % of cam_low's height) still holds a full 80 x 60
# after the resize.
VISION_RENDER_SCALE = int(os.environ.get("S2R_RENDER_SCALE", "2"))
VISION_CAM_WIDTH = VISION_RENDER_SCALE * visual_dr.OUT_W
VISION_CAM_HEIGHT = VISION_RENDER_SCALE * visual_dr.OUT_H
VISUAL_ENVS_PER_STEP = int(os.environ.get("S2R_VISUAL_ENVS_PER_STEP", "32"))
RIG_CAMERA_PRIMS = {
    "cam_high": "cam_high_link/cam_high_color_frame/cam_high",
    "cam_low": "cam_low_link/cam_low_color_frame/cam_low",
    "cam_wrist": "follower_left_camera_link/follower_left_camera_color_frame/cam_left",
}
# The student's eyes: the two mast cameras, fixed over the table. The wrist camera looks
# out into the room as the arm moves and nothing in sim ever showed it that room.
STUDENT_CAMERAS = ("cam_high", "cam_low")


def rig_camera_cfg(rel_prim: str) -> TiledCameraCfg:
    """A tiled RGB camera on one of the vendor's D405 prims, pose and intrinsics as authored
    (the task USD layer sets the D405's 87 deg field of view)."""
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + rel_prim,
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="opengl"),
        data_types=["rgb"],
        spawn=None,
        width=VISION_CAM_WIDTH,
        height=VISION_CAM_HEIGHT,
    )


def image_obs_group(sensor_name: str) -> ObsGroup:
    """An observation group holding one camera's RGB image as (N, 3, H, W), which rsl_rl's
    CNN model recognizes as an image input. The image carries the per-env photometric
    and shift augmentation of visual_dr.image_augmented (its parameters are the
    randomization ranges; the term is the sensor otherwise)."""

    @configclass
    class _ImageGroup(ObsGroup):
        image = ObsTerm(
            func=visual_dr.image_augmented,
            params={
                "sensor_cfg": SceneEntityCfg(sensor_name),
                "data_type": "rgb",
                "color_gain": 0.15,
                "contrast": 0.25,
                "brightness": 0.2,
                "shift_px": 2.0,
                "noise_std": 0.02,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    return _ImageGroup()


# ---------------------------------------------------------------------------
# The rig's second arm (Marco, 2026-09-08): the hardware keeps the follower_right
# arm mounted, parked off to the side and turned inward, so the cameras see it.
# The task USD deactivates it; the vision envs load the dual-arm layer instead,
# hold the right arm at RIGHT_ARM_PARK_POSE with the left arm's PD gains (the
# policy never drives it; a small per-reset offset keeps the student from keying
# on one exact pose), and pin every joint observation to the LEFT arm so the
# policy group stays byte-identical to the campaign checkpoints.
# ---------------------------------------------------------------------------
STATIONARY_AI_TASK_RAILS_DUAL_USD = os.path.join(
    os.path.dirname(assets.STATIONARY_AI_TASK_RAILS_USD), "stationary_ai_task_rails_dual.usda"
)
RIGHT_ARM_PARK_POSE = {
    # sleep pose (arm folded on its base), base yaw at +90 deg: the folded arm lies
    # along the table edge it sits on, toward the corner, out of every camera's
    # working view (Marco, 2026-09-08: "parallel with the edge it sits on").
    "follower_right_joint_0": 1.5708,
    "follower_right_joint_[1-5]": 0.0,
    "follower_right_left_carriage_joint": 0.0,
    "follower_right_right_carriage_joint": 0.0,
}
RIGHT_ARM_PARK_JITTER_RAD = 0.1
LEFT_ARM_JOINTS = "follower_left_.*"


def add_parked_right_arm(cfg, park_pose: dict[str, float] | None = None) -> None:
    """Load the dual-arm rig, park the right arm, pin joint observations to the left arm."""
    import copy

    robot = copy.deepcopy(cfg.scene.robot)  # STATIONARY_AI_CFG's dicts are shared; never mutate them in place
    robot.spawn.usd_path = STATIONARY_AI_TASK_RAILS_DUAL_USD
    robot.init_state.joint_pos.update(park_pose or RIGHT_ARM_PARK_POSE)
    for name in [n for n in robot.actuators if n.startswith("left_")]:
        left = robot.actuators[name]
        right = copy.deepcopy(left)
        right.joint_names_expr = [e.replace("follower_left", "follower_right") for e in left.joint_names_expr]
        robot.actuators["right_" + name[len("left_") :]] = right
    cfg.scene.robot = robot
    for group_name in ("policy", "student"):
        group = getattr(cfg.observations, group_name, None)
        if group is None:
            continue
        for term_name in ("joint_pos", "joint_vel"):
            term = getattr(group, term_name, None)
            if term is not None:
                term.params = {**(term.params or {}), "asset_cfg": SceneEntityCfg("robot", joint_names=LEFT_ARM_JOINTS)}
    cfg.events.right_arm_park_offset = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-RIGHT_ARM_PARK_JITTER_RAD, RIGHT_ARM_PARK_JITTER_RAD),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names="follower_right_joint_[0-5]"),
        },
    )
    # The parked arm has no action term: pin its PD targets to where the reset put it,
    # else they stay at zero and the arm drives itself to the straight-ahead default.
    cfg.events.right_arm_hold = EventTerm(
        func=visual_dr.hold_joints_where_placed,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="follower_right_.*")},
    )


# Curtain box (Marco, 2026-09-08): the lab background is a shelf and odd lighting;
# curtains box the table and rig in. The vision envs spawn the same enclosure: four
# visual-only walls, floor to above the frame, one colour per env drawn at every
# reset (Marco: the curtains are BLACK; the draw spans black to dark grey, the shades
# lighting puts on black fabric). The rig spans
# x -0.41..0.37, y -0.73..0.73 (1.09 m tall); the box sits at +-1.15 m inside the
# 2.5 m env spacing so neighbouring boxes never overlap.
# The rig's curtains hang right at the table (Marco, 2026-09-11, from the rig video): the
# tabletop spans x [-0.38, 0.37], y [-0.61, 0.61], so the walls stand 5 cm outside it
# (the camera masts at x -0.42 sit just inside the mast-side wall).
# S2R_CURTAIN_HALF=<m> overrides both half-extents (replay of older worlds: 1.15);
# S2R_ARM_COLOR_DR=0 disables the arm colour draw (worlds before 2026-09-11 15:00).
CURTAIN_HALF_X = float(os.environ.get("S2R_CURTAIN_HALF", "0.45"))
CURTAIN_HALF_Y = float(os.environ.get("S2R_CURTAIN_HALF", "0.66"))
ARM_COLOR_DR = os.environ.get("S2R_ARM_COLOR_DR", "1") == "1"
CURTAIN_HEIGHT = 2.4
CURTAIN_THICKNESS = 0.02


def add_curtain_box(cfg, color: tuple[float, float] = (0.0, 0.12)) -> None:
    """Four walls at the table's edges standing in for the rig's curtains: subdivided
    meshes coloured per vertex, a dark gradient plus blotches re-drawn per env at reset
    (Marco, 2026-09-11: never one solid colour)."""
    walls = {
        "curtain_xp": ((CURTAIN_HALF_X, 0.0), (CURTAIN_THICKNESS, 2 * CURTAIN_HALF_Y + CURTAIN_THICKNESS)),
        "curtain_xn": ((-CURTAIN_HALF_X, 0.0), (CURTAIN_THICKNESS, 2 * CURTAIN_HALF_Y + CURTAIN_THICKNESS)),
        "curtain_yp": ((0.0, CURTAIN_HALF_Y), (2 * CURTAIN_HALF_X + CURTAIN_THICKNESS, CURTAIN_THICKNESS)),
        "curtain_yn": ((0.0, -CURTAIN_HALF_Y), (2 * CURTAIN_HALF_X + CURTAIN_THICKNESS, CURTAIN_THICKNESS)),
    }
    for name, ((x, y), (sx, sy)) in walls.items():
        setattr(
            cfg.scene,
            name,
            AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + name,
                init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, CURTAIN_HEIGHT / 2)),
                spawn=visual_dr.GradientWallCfg(size=(sx, sy, CURTAIN_HEIGHT)),
            ),
        )
    cfg.events.visual_curtains = EventTerm(
        func=visual_dr.randomize_wall_gradient,
        mode="reset",
        params={"prim_rels": tuple(walls), "color": color, "noise": 0.04},
    )


ARM_COLOR = (0.02, 0.6)


def apply_visual_dr(cfg) -> None:
    """Scene-level visual randomization for a vision env (see visual_dr): a key light joins
    the dome light; lights and ground tint re-draw on a global timer, tabletop and mug
    colours re-draw per env at reset, camera poses get one per-env jitter at startup."""
    # Debug markers are USD prims and the cameras render them like any other: the goal
    # pose marker the base task draws would hand the student a mug position the rig never
    # shows. Nothing is visualized in the world the cameras see.
    if cfg.commands is not None:
        for term in vars(cfg.commands).values():
            if term is not None and hasattr(term, "debug_vis"):
                term.debug_vis = False
    for entity in vars(cfg.scene).values():
        if entity is not None and hasattr(entity, "debug_vis"):
            entity.debug_vis = False
    cfg.scene.keylight = AssetBaseCfg(
        prim_path="/World/keylight",
        spawn=sim_utils.DistantLightCfg(intensity=1500.0, color=(1.0, 1.0, 1.0), angle=1.0),
    )
    # Lights and ground re-draw EVERY control step (an interval of zero fires each step),
    # and a rotating block of envs re-draws its backdrop, tabletop, mug and arm colours each
    # step (Marco, 2026-09-11: all of it at every control step).
    cfg.events.visual_lights = EventTerm(
        func=visual_dr.randomize_lights, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True, params={}
    )
    cfg.events.visual_ground = EventTerm(
        func=visual_dr.randomize_ground_tint,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={},
    )
    cfg.events.visual_every_step = EventTerm(
        func=visual_dr.redraw_block,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={
            "terms": ("visual_curtains", "visual_tabletop", "visual_mug", "visual_arm"),
            "envs_per_step": VISUAL_ENVS_PER_STEP,
        },
    )
    # The tabletop mesh is bound to a textured Plywood MDL (Looks/tabletop_looks); a colour
    # written to it never shows. Rebind it to a per-env plain surface at startup, then
    # randomize that surface's colour like the arm's.
    cfg.events.visual_tabletop_material = EventTerm(
        func=visual_dr.rebind_preview_surface,
        mode="startup",
        params={
            "material_rel": "Robot/Looks/table_dr",
            "mesh_regex": r"/Robot/tabletop_link/visuals/",
            "initial_color": (0.75, 0.65, 0.5),
        },
    )
    cfg.events.visual_tabletop = EventTerm(
        func=visual_dr.randomize_shader_color,
        mode="reset",
        params={"prim_rels": ("Robot/Looks/table_dr",), "input_name": "inputs:diffuseColor", "color": (0.3, 1.0)},
    )
    cfg.events.visual_mug = EventTerm(
        func=visual_dr.randomize_display_color, mode="reset", params={"asset_name": "Object"}
    )
    # The arm's colour: the vendor's anodized-aluminium MDL is textured and ignores a
    # diffuse write, so the arm links get a per-env PreviewSurface at startup and its
    # colour is drawn dark-to-mid per env at reset (the real arm is black under
    # unknown light).
    if ARM_COLOR_DR:
        _add_arm_color_dr(cfg)
    cfg.events.visual_camera_jitter = EventTerm(
        func=visual_dr.jitter_camera_pose,
        mode="startup",
        params={"cameras": tuple(RIG_CAMERA_PRIMS[c] for c in STUDENT_CAMERAS), "pos_m": 0.005, "rot_deg": 2.0},
    )


def _add_arm_color_dr(cfg) -> None:
    cfg.events.visual_arm_material = EventTerm(
        func=visual_dr.rebind_preview_surface,
        mode="startup",
        params={"material_rel": "Robot/Looks/arm_dr", "mesh_regex": r"/Robot/follower_(left|right)_[^/]*/visuals/"},
    )
    cfg.events.visual_arm = EventTerm(
        func=visual_dr.randomize_shader_color,
        mode="reset",
        params={
            "prim_rels": ("Robot/Looks/arm_dr",),
            "input_name": "inputs:diffuseColor",
            "color": ARM_COLOR,
            "shared": True,
        },
    )


@configclass
class TrossenMugSlideDistillVisionEnvCfg(TrossenMugSlideDistillEnvCfg):
    """Distillation stage with the two mast cameras as the student's eyes.

    The ``student`` proprioception group keeps joint state, the goal command and
    the last action (with the same noise and 5-step history) and DROPS the mug
    position: the mug is only visible through the cameras, as on the rig.
    """

    def __post_init__(self):
        super().__post_init__()
        for name in STUDENT_CAMERAS:
            setattr(self.scene, name, rig_camera_cfg(RIG_CAMERA_PRIMS[name]))
            setattr(self.observations, name, image_obs_group(name))
        add_parked_right_arm(self)
        add_curtain_box(self)
        apply_visual_dr(self)
        self.observations.student.object_position = None
