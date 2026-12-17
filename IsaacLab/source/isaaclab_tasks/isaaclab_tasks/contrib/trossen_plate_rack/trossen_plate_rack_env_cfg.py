# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Trossen Stationary AI PLATE PICK: lift a plate out of a dishrack slot.

The thin-shell stiff-contact task for the adaptive-vs-fixed comparison — the
CENIC paper's own hardest regime (dishrack clutter) as a learnable
manipulation task: a 4 mm ceramic shell standing between 6 mm wire tines,
where a coarse fixed step tunnels or ejects and only resolved contact can
thread the slot.

Everything transfers from the validated mug lift: the rig, the physics stack,
the action/observation/command/termination structure, the reward economics.
The deltas are the scene (plate in rack replaces mug on table), the reach
target (the plate's rim circle — the orientation-agnostic rim kernel finds
the exposed top arc of a standing plate unchanged), and the start
distribution (home scatter only: no teleop pre-grasp exists for the plate
yet, and the wide-gripper discovery arithmetic that found the mug pinch
applies to the thinner plate rim a fortiori)."""

from __future__ import annotations

import json
import math
import os

from isaaclab_newton.sim.schemas import MujocoCollisionCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import RigidBodyPropertiesCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import (
    _SPAWN_Y,
    TrossenMugLiftEnvCfg,
    TrossenMugLiftSceneCfg,
)
from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import (
    _DYNAMICS_DR_EVENTS,
    LIFT_PLANT_GOAL_TIME_PERIODS,
    LIFT_PLANT_VELOCITY_LIMITS,
    RIG_STUDENT_FINAL_LEARNING_RATE,
    RIG_STUDENT_PLACEMENT_SCALE,
    RIG_STUDENT_TEACHER_DRIVEN,
    apply_rig_actor_observations,
    apply_rig_student,
    apply_standard_step,
    rig_student_teacher_adapter,
    scale_placement,
)
from isaaclab_tasks.contrib.trossen_mug_slide.mdp import joint_speed_over_l2
from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import (
    S2R_DEV_VIDEO,
    _apply_actuation_dr,
    _apply_teacher_dr,
    apply_dev_video_camera,
    apply_rig_gripper,
)

from . import mdp
from .assets import DISHRACK_RIGID_USD_PATH, DISHRACK_USD_PATH, PLATE_USD_PATH

# Contact representation, fixed by decision (no switches): arm, plate and
# mug collide as per-piece convex hulls; ONLY the dishrack is a raw
# triangle mesh. Full tri-tri plate contact needs thousands of contacts
# per env and is unaffordable at batch scale; per-piece hulls of the
# 25-piece plate keep the rim/wall structure at hull cost.

# Rim circle of the TRI ikea_dinera plate in its body frame, measured by
# assets/convert_plate_rack.py from the source mesh (R=0.0981, rim z=0.0178):
# the pinch target ring sits just inside the outer lip so the nearest-rim-
# point kernel pulls the TCP onto the graspable edge, not the outer face.
PLATE_RIM_HEIGHT = 0.016
PLATE_RIM_RADIUS = 0.095
# A plate standing in a slot rests its bottom rim on the rack's base tray
# (tabletop 0.02 + tray height 0.032), disc center one radius up.
PLATE_STAND_Z = 0.02 + 0.032 + 0.098
# Center-most slot of the sweet_home wireframe, from the converter's slot
# census: slot center x = -0.017 in the rack frame.
SLOT_X_OFFSET = -0.017


# Rack placement on the slab (rationale at the rack's init_state below).
RACK_POS = (-0.08, _SPAWN_Y + 0.08, 0.02)


@configclass
class PlateRackSceneCfg(TrossenMugLiftSceneCfg):
    """The rig scene with the mug replaced by a plate standing in a dishrack."""

    # Kinematic wire rack, centered on the tape-measure spot the mug used.
    rack: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Rack",
        # 50 mm toward the arm vs the mug spot: the wrist-constrained Y-closing
        # plate grasp measured 10-25 mm past dexterous reach at the mug
        # placement; the plate protocol authors its own tape point.
        init_state=AssetBaseCfg.InitialStateCfg(
            # the spawn previously sat ~0.15 m from the fixed goal, inside
            # its success kernel's skirt -- the episode began half-solved.
            # -0.10: a nudge right of the original -0.18 tape point, rack
            # fully on the slab, clear of the camera center line
            # +0.05 further along +Y moves it away from the front recording
            # camera (which sits beyond the table on -Y) so the rack does
            # not dominate the video frame.
            pos=RACK_POS,
            # Yaw returned to identity (a further 180 from the rail-row-
            # toward-the-arm arrangement, ordered after pose-lab
            # inspection): slots still run along Y, rail row away from the
            # arm. Wrist exploration (widened action scale on joints 3-5)
            # compensates the ~24-degree Y-closing misalignment.
            # rot is (x, y, z, w).
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        spawn=sim_utils.UsdFileCfg(usd_path=DISHRACK_USD_PATH.replace("dishrack.usd", "dishrack_mesh.usd")),
    )

    def __post_init__(self):
        # Plate standing vertically in the center slot: body Z (the disc
        # axis) rotated onto env +X by a +90-degree pitch, so the plate
        # plane spans Y-Z and the slot tines bracket it along X.
        self.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(
                # TRI's own plate-in-rack pose: the PutSpatulaInUtensilCrock
                # FromDryingRack scenario welds the plate to a slot rail with
                # X_PC t=[0.00922, 0.00230, 0.02007], rpy=[84.55, 0, 90] deg;
                # center rail (plate_slot_rail_4) chosen, frames mapped into
                # this rack USD by vertex registration of the wireframe mesh
                # (rotation Rz(-90), translation (0, 0, 0.032), residual
                # 2e-6 m). TRI holds this pose with a weld; here it lives
                # under real contact, so a small settle slide off the
                # authored pose is expected and TRI-faithful. Verify with
                # the settle probe (in-slot, finite) after any rack change.
                pos=[-0.1798, 0.0943, 0.1488],
                # rot is (x, y, z, w).
                rot=[0.6727, 0.0, 0.0, 0.7399],
            ),
            spawn=sim_utils.UsdFileCfg(
                usd_path=PLATE_USD_PATH,
                activate_contact_sensors=True,
                collision_props=[
                    sim_utils.schemas.UsdPhysicsCollisionCfg(),
                    # Per-piece convex hulls: the plate's 25 collision pieces
                    # approximate as hulls (arm likewise, via the rig USD);
                    # only the dishrack collides as a raw triangle mesh.
                    sim_utils.schemas.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
                    self.object.spawn.collision_props[2],  # rig-matched MujocoCollisionCfg(solref)
                ],
                # TRI's authored coefficient for THIS plate (its SDF's
                # drake:mu_static/mu_dynamic = 0.3) -- NOT the mug's 0.2,
                # which the earlier revision recycled.
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.3,
                    dynamic_friction=0.3,
                    restitution=0.0,
                ),
                rigid_props=self.object.spawn.rigid_props,
            ),
        )
        # The mug's sensor filters name its piece set; the plate's pieces are
        # collisions_base / _wall_[0-11] / _rim_[0-11].
        self.arm_body_contact.filter_shape_prim_expr = ["{ENV_REGEX_NS}/Object/collisions_.*/.*"]


@configclass
class PlateEventCfg:
    """Fixed starts: exact plate spawn, arm at home/ready; the grasp bank is
    attached in the env cfg's __post_init__ when a validated pose exists.

    No arm scatter, deliberately: at this rack placement the mug task's
    +/-0.6 rad scatter samples poses that spawn the gripper inside the
    rack basket. Exploration is the policy's own noise plus the widened
    wrist action scale."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


# Pre-grasp bank pose for THIS rack, validated 2026-09-05 by
# scripts/probes/probe_generate_bank.py: IK hover over the rim's arm-side arc
# (TCP -0.132, 0.094, 0.231; closing axis +Y = the plate normal; approach
# (-0.5, 0, -0.866); hover back 0.02 m; jaw-roll seed -2.5), 0 N pad-plate
# force at spawn, scripted close to ~115 N, vertical IK lift of 12 cm over
# 90 steps raises the plate 108 mm (HELD; the shoulder-arc raise of the
# original proof drags a racked plate into the tines and never lifts it).
# PD-sag compensated hover, as the generator prints it.
PLATE_BANK_POSE = {
    "follower_left_joint_0": -0.1461,
    "follower_left_joint_1": 1.8822,
    "follower_left_joint_2": 1.7481,
    "follower_left_joint_3": -1.3117,
    "follower_left_joint_4": 0.4415,
    "follower_left_joint_5": -1.9036,
    "follower_left_left_carriage_joint": 0.0440,
    "follower_left_right_carriage_joint": 0.0440,
}

# The bank the plate curriculum runs on, or None. Set ONLY to a pose that has
# passed probe_generate_bank's existence proof (hover clear of the plate,
# scripted close, scripted raise lifts it) on THIS rack; with None the task
# stays in bootstrap mode (home starts, no curriculum). Wired exactly like the
# lift below: bank_fraction 0.5, alpha_min annealed 1 -> 0 over the first
# 2400 env steps (100 iterations), exact bank poses (noise 0).
PLATE_BANK_POSE_VALIDATED: dict[str, float] | None = PLATE_BANK_POSE


@configclass
class PlateCurriculumCfg:
    """Empty: bootstrap mode trains from home scatter, no curriculum."""


@configclass
class TrossenPlatePickEnvCfg(TrossenMugLiftEnvCfg):
    scene: PlateRackSceneCfg = PlateRackSceneCfg(num_envs=8192, env_spacing=2.5)
    events: PlateEventCfg = PlateEventCfg()
    curriculum: PlateCurriculumCfg = PlateCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # Goal on the table's RIGHT (+X): with the rack at the left edge the
        # commanded carry point is ~0.3 m from the spawn, outside the success
        # kernel's skirt -- the transport has to be earned.
        self.commands.object_pose.ranges.pos_x = (0.18, 0.18)
        # LIFTING IS THE POINT (Marco, 2026-08-31): the plate spawns and is
        # naturally carried near-vertical (rim pinch out of the rack), so the
        # inherited mug tilt gate scored every correct carry as failure.
        # Success is position + hold, orientation-free.
        self.commands.object_pose.orientation_success_threshold = 3.141592653589793
        # Physical-hold metrics next to the plain success rate: a 33 ms fixed
        # step jams the pads through the plate hull and carries it on
        # penetration force (1.3 kN per pad); that reads as success in
        # Metrics/success_rate and as 0 in Metrics/success_rate_physical.
        # The reward is NOT gated: the jam is the artifact to be shown.
        self.commands.object_pose.hold_sensor_name = "pad_object_contact"
        # The success income inherits the mug's upright gate; the plate is
        # orientation-free by the same ruling, so the gate is disabled here.
        self.rewards.success.params["min_up_cos"] = -1.0
        # The plate keeps the success weight its curriculum check ran with.
        self.rewards.success.weight = 10
        # Reach shapes toward the plate's rim CIRCLE, not its root: the root
        # (disc center) sits inside the rack behind the tines, and a root pull
        # drags the fingers into the wires. The rim kernel reads the live
        # orientation, so it tracks the exposed top arc as the plate leans.
        self.rewards.fingers_to_object = RewTerm(
            func=mdp.mug_rim_ee_distance,
            params={"std": 0.2, "rim_height": PLATE_RIM_HEIGHT, "rim_radius": PLATE_RIM_RADIUS},
            weight=3.0,
        )
        # The plate's wide-search actions: the pre-grasp is a wrist-
        # orientation problem, so the distal (doorknob) axes carry the
        # widest band and the fingers command the full stroke.
        self.actions.arm_action.scale = {
            "follower_left_joint_[0-2]": 0.5,
            "follower_left_joint_3": 1.0,
            "follower_left_joint_[4-5]": 1.5,
        }
        self.actions.gripper_action.scale = 0.15
        # Metrics/success_rate comes from the inherited lift command cfg,
        # which already wires the shared ObjectPoseSuccessCommand and gates.
        # Reverse curriculum below (PLATE_BANK_POSE_VALIDATED): the lift's
        # recipe on the validated pose. With the constant set to None the
        # task falls back to bootstrap mode (home starts, no bank), which is
        # how the 2026-09-04/05 plate runs were trained.

        # Reverse curriculum, the LIFT's recipe verbatim (Marco, 2026-09-05:
        # "the plate's curriculum almost exactly like the lift"), armed only by
        # a validated pose.
        if PLATE_BANK_POSE_VALIDATED is not None:
            self.events.reset_arm_grasp_bank = EventTerm(
                func=mdp.reset_arm_reverse_curriculum,
                mode="reset",
                params={
                    "pose": PLATE_BANK_POSE_VALIDATED,
                    "bank_fraction": 0.5,
                    "noise": 0.0,
                    "alpha_min": 1.0,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            )
            self.curriculum.grow_approach = CurrTerm(
                func=mdp.anneal_reverse_curriculum,
                params={"start_step": 0, "end_step": 2_400, "event_name": "reset_arm_grasp_bank"},
            )


@configclass
class TrossenPlatePickEnvCfg_PLAY(TrossenPlatePickEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False


# ---------------------------------------------------------------------------- cutting board (Marco, 2026-11-16)
# The cutting board replaces the dish: a plastic slab standing in the rack's center slot on its long edge, the
# long side along the rack's long axis (X), which is the direction the rack's wire loops and slots run.
# Length along X, thickness along Y, height along Z [m]: the rig's board.
BOARD_SIZE = (0.377, 0.010, 0.264)
# Uniform density of the board's plastic (HDPE) [kg/m^3]; mass follows from the box.
BOARD_DENSITY = 950.0
# Friction of the board's own pairs: the plate's TRI coefficient, until the board's is known.
BOARD_FRICTION = 0.3
# Center slot of the rack mesh: the gap between the wire loops at rack-frame y = 0.010 and 0.034, its center
# along X on the loops' span (rack-frame x = -0.19 .. +0.165).
BOARD_SLOT_IN_RACK = (-0.0125, 0.022)
# The board task's rack sits closer to the arm than the plate's: the top-edge pinch and the straight pull out of the
# slot must stay inside the arm's dexterous reach. Shift along +Y (toward the arm's base plate) [m].
BOARD_RACK_SHIFT_Y = float(os.environ.get("S2R_BOARD_RACK_SHIFT_Y", "0.0"))
# The board task's rack yaw on the table [deg] and its centre (x, y) [m]. The pinch closes across the board's
# thickness; the arm's wrist reaches a top-down pinch only when that closing axis runs across the arm's reach (env X),
# which puts the board's plane, and with it the rack's long axis, along env Y, toward the arm.
BOARD_RACK_YAW_DEG = float(os.environ.get("S2R_BOARD_RACK_YAW_DEG", "90.0"))
# The placement the board's pre-grasp was validated at (probe_generate_bank, 2026-11-16): the rack's near edge 8 cm
# from the arm's base plate. A real-setup change from the plate's placement.
_BOARD_RACK_XY = os.environ.get("S2R_BOARD_RACK_XY", "-0.05,0.155")
# Top of the cross wires under the center slot in the rack frame (rack-frame x = -0.16, -0.04, +0.055): a
# straight edge rests on them, not on the base tray the round plate reaches between them.
BOARD_SUPPORT_Z_IN_RACK = 0.0548
# The rack's highest point in the rack frame: the carry goal lifts the board's bottom edge clear of it.
RACK_TOP = 0.1461
BOARD_GOAL_CLEARANCE = 0.02
if _BOARD_RACK_XY:
    _bx, _by = (float(v) for v in _BOARD_RACK_XY.split(","))
    BOARD_RACK_POS = (_bx, _by, RACK_POS[2])
else:
    BOARD_RACK_POS = (RACK_POS[0], RACK_POS[1] + BOARD_RACK_SHIFT_Y, RACK_POS[2])
_YAW = math.radians(BOARD_RACK_YAW_DEG)
# rot is (x, y, z, w): the rack's yaw, shared by the board standing in it
BOARD_RACK_ROT = (0.0, 0.0, math.sin(_YAW / 2.0), math.cos(_YAW / 2.0))
_SLOT_ENV = (
    math.cos(_YAW) * BOARD_SLOT_IN_RACK[0] - math.sin(_YAW) * BOARD_SLOT_IN_RACK[1],
    math.sin(_YAW) * BOARD_SLOT_IN_RACK[0] + math.cos(_YAW) * BOARD_SLOT_IN_RACK[1],
)
BOARD_SPAWN = (
    BOARD_RACK_POS[0] + _SLOT_ENV[0],
    BOARD_RACK_POS[1] + _SLOT_ENV[1],
    # 1 mm above the wires: the board settles onto them instead of starting in contact
    BOARD_RACK_POS[2] + BOARD_SUPPORT_Z_IN_RACK + BOARD_SIZE[2] / 2.0 + 0.001,
)
# The rise at which the board's bottom edge is level with the rack's top: out of the slot.
BOARD_EXTRACTED_RISE = BOARD_RACK_POS[2] + RACK_TOP - (BOARD_SPAWN[2] - BOARD_SIZE[2] / 2.0)
# The top of the pull: the rise that leaves BOARD_GOAL_CLEARANCE between the bottom edge and the rack's top.
BOARD_PULL_RISE = BOARD_EXTRACTED_RISE + BOARD_GOAL_CLEARANCE
# The goal: the board held beside the rack, clear of it, at the end of the carry of probe_board_extract_ladder.py (a
# pull out of the slot, a swing of the arm's base joint over the rack, an unfold to the side). A goal above the slot
# sits within reach of every distance kernel from the seated board, and within the success radius of a board resting
# on the rack's rim. The goal is where the board's pinch point (BOARD_PINCH_POINT) ends, not its centre: the board
# pivots in the pinch, so its centre swings with its tilt while the pinch point is where the arm put it.
BOARD_GOAL = (0.262, 0.157, 0.41)
_BOARD_SHAPES = "{ENV_REGEX_NS}/Object/geometry/.*"
# The board's pre-grasp at the default placement, validated 2026-11-16 (probe_generate_bank with the firmware action
# term re-planned from the teleported pose, 3 of 3 passes): TCP 2 cm above the top edge and 4 cm toward the arm from
# the board's centre, approach 45 degrees toward -Y in the board's plane, closing across its thickness; hover 3 cm
# back. Scripted close presses ~49 N per pad and a straight 12 cm raise lifts the board upright in every env.
BOARD_BANK_POSE = {
    "follower_left_joint_0": -0.2613,
    "follower_left_joint_1": 1.3015,
    "follower_left_joint_2": 1.6031,
    "follower_left_joint_3": -1.2636,
    "follower_left_joint_4": -0.1579,
    "follower_left_joint_5": -0.2160,
    "follower_left_left_carriage_joint": 0.0440,
    "follower_left_right_carriage_joint": 0.0440,
}
# The rack's own friction, applied to all its shapes: rubber feet on the finished-wood table.
RACK_FRICTION = 0.8


@configclass
class BoardRackSceneCfg(PlateRackSceneCfg):
    """The plate scene with the plate replaced by the cutting board standing in the center slot, and the rack a
    free rigid body standing loose on the table, as on the rig."""

    rack: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Rack",
        init_state=RigidObjectCfg.InitialStateCfg(pos=BOARD_RACK_POS, rot=BOARD_RACK_ROT),
        spawn=sim_utils.UsdFileCfg(
            usd_path=DISHRACK_RIGID_USD_PATH,
            # the raw triangle mesh stays raw (no hull approximation); the object family's contact response time
            # and torsional friction rows
            collision_props=[
                sim_utils.schemas.UsdPhysicsCollisionCfg(),
                MujocoCollisionCfg(condim=6, solref=(0.02, 1.0)),
            ],
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=RACK_FRICTION, dynamic_friction=RACK_FRICTION, restitution=0.0
            ),
            rigid_props=RigidBodyPropertiesCfg(disable_gravity=False),
        ),
    )

    def __post_init__(self):
        super().__post_init__()
        self.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            # rot is (x, y, z, w): the rack's yaw; in the rack frame the box's length runs along the slot, its
            # thickness across it, its height up.
            init_state=RigidObjectCfg.InitialStateCfg(pos=list(BOARD_SPAWN), rot=list(BOARD_RACK_ROT)),
            spawn=sim_utils.CuboidCfg(
                size=BOARD_SIZE,
                activate_contact_sensors=True,
                # the plate's (the mug's) contact settings: rigid collider plus the authored response time and
                # torsional friction rows
                collision_props=[sim_utils.schemas.UsdPhysicsCollisionCfg(), self.object.spawn.collision_props[2]],
                mass_props=sim_utils.MassPropertiesCfg(density=BOARD_DENSITY),
                rigid_props=self.object.spawn.rigid_props,
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=BOARD_FRICTION, dynamic_friction=BOARD_FRICTION, restitution=0.0
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.92, 0.88)),
            ),
        )
        # The primitive's collider sits at Object/geometry/mesh, not at the authored collisions_* pieces.
        for sensor in (self.pad_object_contact, self.pad_left_contact, self.pad_right_contact, self.arm_body_contact):
            sensor.filter_shape_prim_expr = [_BOARD_SHAPES]


# Return lost per meter the rack is pushed along the table (a radian it is turned counts as a tenth of a meter):
# charged while the rack moves and never given back, so dragging the rack with the board always costs.
RACK_PUSH_COST_PER_M = float(os.environ.get("S2R_RACK_PUSH_COST_PER_M", "1000.0"))
# The rack is toppled or shoved from where the episode placed it: a failed episode.
RACK_TOPPLE_TILT_RAD = 0.17
RACK_TOPPLE_SHIFT_M = 0.05
# Placement error of the rack on its mark, with the board standing in its slot: up to this far along each table axis
# [m] and this turn about the vertical [rad], drawn per episode.
RACK_SHIFT_M = float(os.environ.get("S2R_RACK_SHIFT_M", "0.02"))
RACK_YAW_SHIFT_RAD = float(os.environ.get("S2R_RACK_YAW_SHIFT_RAD", "0.1"))
# The board has fallen over (out of the gripper and the slot).
BOARD_FALLEN_TILT_RAD = 1.0
# The tilt at which the level-carry term reaches zero.
BOARD_LEVEL_TILT_RAD = 0.5
_HELD = {"sensor_name": "pad_object_contact", "threshold": 0.01, "gate": "clamp"}
# The pinch: the point of the board's mid-plane the pads close on, in its body frame (above the centre of mass, below
# the top edge), and the pads' midpoint along the fingers from the TCP (probe_board_extract_ladder.py).
BOARD_PINCH_POINT = (0.0, 0.0, 0.102)
BOARD_PAD_OFFSET = 0.054
# Share of reset envs that start from a recorded state of the pick and carry (standard_rewards.reset_held_start), and
# the states: level 0 holds the board at the goal, the next levels back along the carry to the top of the pull, then
# down the pull to the clamp on the board seated in the slot, and last the open fingers around the seated board.
BOARD_HELD_FRACTION = float(os.environ.get("S2R_BOARD_HELD_FRACTION", "0.5"))
# The mean gripper action above which the gripper opens [action units]; it closes below -S2R_GRIP_LATCH_CLOSE.
BOARD_GRIP_OPEN_AT = float(os.environ.get("S2R_BOARD_GRIP_OPEN_AT", "1.5"))
# The mean gripper action below which the gripper closes [action units, sign dropped]: about two standard deviations
# of the mean of the two gripper actions under the runner's exploration noise.
BOARD_GRIP_CLOSE_AT = float(os.environ.get("S2R_BOARD_GRIP_CLOSE_AT", "0.23"))
BOARD_HELD_STARTS_PATH = os.path.join(os.path.dirname(__file__), "data", "board_held_starts.json")
_ARM_JOINTS = SceneEntityCfg("robot", joint_names="follower_left_joint_[0-5]")


@configclass
class BoardRewardsCfg:
    """Isaac Lab lift (Mittal et al. 2023) on the board: tanh reach, here to the pinch point; goal tracking coarse and
    fine, paid only while the board is held and out of the slot; action-rate and joint-velocity penalties. In place
    of lift's lifted bonus, the pull out of the slot as the share of the rise covered while held, so the seated
    board earns nothing, every centimetre up to the rack's top pays the same, and height above the carry's is
    charged back. Plus the grasp gate and the charge on the path the rack is pushed along (``standard_rewards``)."""

    reach = RewTerm(
        func=mdp.slab_pinch_point_distance,
        params={"std": 0.1, "point_b": BOARD_PINCH_POINT, "pad_offset": BOARD_PAD_OFFSET},
        weight=1.0,
    )
    # the coarse partner of the reach: the 0.1 kernel is flat at the home pose's distance from the board
    reach_coarse = RewTerm(
        func=mdp.slab_pinch_point_distance,
        params={"std": 0.4, "point_b": BOARD_PINCH_POINT, "pad_offset": BOARD_PAD_OFFSET},
        weight=1.0,
    )
    grasp = RewTerm(func=std.object_held, params=dict(_HELD), weight=1.0)
    # the pull out of the slot, paid up to the height that clears the rack and taken back above the carry's height
    extract = RewTerm(
        func=std.object_rise_band_held,
        params={"rise_lo": BOARD_EXTRACTED_RISE, "rise_hi": BOARD_PULL_RISE + 0.02, **_HELD},
        weight=10.0,
    )
    goal_coarse = RewTerm(
        func=std.object_goal_distance,
        params={
            "std": 0.3,
            "minimal_height": BOARD_EXTRACTED_RISE,
            "command_name": "object_pose",
            "object_point_b": BOARD_PINCH_POINT,
            **_HELD,
        },
        weight=16.0,
    )
    goal_fine = RewTerm(
        func=std.object_goal_distance,
        params={
            "std": 0.05,
            "minimal_height": BOARD_EXTRACTED_RISE,
            "command_name": "object_pose",
            "object_point_b": BOARD_PINCH_POINT,
            **_HELD,
        },
        weight=5.0,
    )
    # the board carried as it stood in the rack, not swung over in the pinch
    level = RewTerm(
        func=std.object_level_held,
        params={"max_tilt": BOARD_LEVEL_TILT_RAD, "minimal_height": BOARD_EXTRACTED_RISE, **_HELD},
        weight=3.0,
    )
    rack_push = RewTerm(func=std.free_body_path, params={"asset_name": "rack"}, weight=-RACK_PUSH_COST_PER_M)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, params={"asset_cfg": _ARM_JOINTS}, weight=-1e-4)
    # a board dropped or swung past BOARD_FALLEN_TILT_RAD ends the episode at the rack-topple price: a rough pull
    # that sometimes loses the board must not come out ahead of a careful one
    early_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=-50.0,
        params={"term_keys": ["robot_abnormal", "physics_diverged", "rack_toppled", "board_fallen"]},
    )


@configclass
class TrossenBoardPickEnvCfg(TrossenPlatePickEnvCfg):
    """Pick the cutting board out of the rack: the plate task on the board, home starts, no grasp bank."""

    scene: BoardRackSceneCfg = BoardRackSceneCfg(num_envs=8192, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        self.commands.object_pose.ranges.pos_x = (BOARD_GOAL[0], BOARD_GOAL[0])
        self.commands.object_pose.ranges.pos_y = (BOARD_GOAL[1], BOARD_GOAL[1])
        self.commands.object_pose.ranges.pos_z = (BOARD_GOAL[2], BOARD_GOAL[2])
        self.commands.object_pose.object_point_b = BOARD_PINCH_POINT
        # Under the limiter the reach, the pull, the carry and the hold need more than the plate's 5 s.
        self.episode_length_s = 18.0 if os.environ.get("S2R_RIG_PROFILE") == "slow" else 14.0
        # The rig-standard reward, whole: nothing inherited from the plate's.
        self.rewards = BoardRewardsCfg()
        slow = os.environ.get("S2R_RIG_PROFILE") == "slow"
        if slow:
            self.commands.object_pose.class_type = mdp.RigDeliveryCommand
            self.rewards.grasp.func = mdp.board_grasp
            self.rewards.grasp.params.update(extract_height=BOARD_EXTRACTED_RISE, board_size=BOARD_SIZE)
            self.rewards.grasp.weight = 8.0
            # A board parked over the rack used to collect the pull and level rewards for
            # the whole episode. Pay for new ground up to the goal, then for holding there.
            self.rewards.goal_coarse.params.update(std=0.40, linear=True)
            for name in ("extract", "level", "goal_coarse", "goal_fine"):
                getattr(self.rewards, name).params["gate"] = "grasp_quality"
            std.pay_improvements(self.rewards.reach, 2.0)
            std.pay_improvements(self.rewards.reach_coarse, 2.0)
            std.pay_improvements(self.rewards.extract, 12.0)
            std.pay_improvements(self.rewards.level, 2.0)
            std.pay_improvements(self.rewards.goal_coarse, 80.0)
            std.pay_improvements(self.rewards.goal_fine, 20.0)
            self.rewards.delivery = RewTerm(func=mdp.board_hold, weight=24.0)
        success = "reward:grasp._stable" if slow else "command:object_pose"
        self.terminations.rack_toppled = DoneTerm(
            func=std.free_body_moved,
            params={"asset_name": "rack", "max_tilt": RACK_TOPPLE_TILT_RAD, "max_shift": RACK_TOPPLE_SHIFT_M},
        )
        self.terminations.board_fallen = DoneTerm(
            func=std.free_body_toppled,
            params={"asset_name": "object", "max_tilt": BOARD_FALLEN_TILT_RAD, "max_shift": 1.0},
        )
        # Isaac Lab lift's motion-penalty switch (-1e-4 -> -1e-1), triggered by success instead of a step count.
        for term in ("action_rate", "joint_vel"):
            setattr(
                self.curriculum,
                f"{term}_ramp",
                CurrTerm(
                    func=std.success_gated_reward_weight,
                    params={
                        "term_name": term,
                        "start_weight": -1e-4,
                        "end_weight": -1e-1,
                        "success_threshold": 0.25,
                        "ramp_steps": 4800,
                        "success_source": success,
                    },
                ),
            )
        # Reverse curriculum (Florensa et al. 2017; Popov et al. 2017's instructive starts): half the starts on the
        # validated board pre-grasp, moved back toward home only as the policy succeeds from them.
        self.events.reset_arm_grasp_bank = EventTerm(
            func=mdp.reset_arm_reverse_curriculum,
            mode="reset",
            params={
                "pose": dict(BOARD_BANK_POSE),
                "bank_fraction": 0.5,
                "noise": 0.0,
                "alpha_min": 1.0,
                "record_as": "_bank_started",
                # every start of this event, home included, anchors its arm targets at the pre-grasp: a zero action
                # carries the arm there, and an episode from home meets the board in the same state, with the same
                # anchor, as one that started at the pre-grasp
                "offset_pose": dict(BOARD_BANK_POSE),
                "home_offset_pose": dict(BOARD_BANK_POSE),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        self.curriculum.grow_approach = CurrTerm(
            func=std.success_gated_reverse_curriculum,
            params={"event_name": "reset_arm_grasp_bank", "success_source": success},
        )
        # The start events anchor the arm's targets at each start pose; the policy sees the anchor (last, so the
        # other terms keep their places).
        self.observations.policy.action_anchor = ObsTerm(func=std.arm_action_anchor, clip=(-6.0, 6.0))
        apply_rig_actor_observations(self)
        # Starts along the recorded pick and carry (reference-state initialisation, Peng et al. 2018; resets to
        # demonstration states, Nair et al. 2018): the board held at the goal, back along the carry, down the pull to
        # the clamp on the seated board, and the open fingers around it; every phase is practised from the first
        # iteration. Defined last, so the event runs after every other reset event.
        with open(BOARD_HELD_STARTS_PATH) as f:
            held = json.load(f)
        if slow:
            # Recorded levels 0 and 1 already put the pinch point inside the 5 cm goal.
            held = [state for state in held if state["level"] >= 2]
        self.events.reset_held_start = EventTerm(
            func=std.reset_held_start,
            mode="reset",
            params={
                "pose": dict(BOARD_BANK_POSE),
                "fraction": BOARD_HELD_FRACTION,
                "trajectory": held,
                # the env a development clip records always shows the task from its own starts
                "skip_env_ids": (0,) if S2R_DEV_VIDEO else (),
            },
        )
        # The rack is set on its mark by hand: each episode places it, and the board in its slot, off the mark. The
        # recorded states hold for the mark only, so the envs that took one stay on it. Defined after the recorded
        # starts, whose record it reads.
        self.events.reset_rack_placement = EventTerm(
            func=std.reset_rigid_placement,
            mode="reset",
            params={
                "anchor": "rack",
                "riders": ("object",),
                "shift_m": RACK_SHIFT_M,
                "yaw_rad": RACK_YAW_SHIFT_RAD,
                "skip_started": ("_held_started",),
            },
        )
        # the motion penalties tighten on the success of the whole task, not of the near-goal starts
        for term in ("action_rate", "joint_vel"):
            getattr(self.curriculum, f"{term}_ramp").params["exclude_started"] = "_held_started"
        # the task's own success rate: the episodes that started at the pre-grasp or at home, not the near-goal ones
        self.curriculum.task_success = CurrTerm(
            func=std.start_filtered_success_rate,
            params={"success_source": success, "exclude_started": "_held_started"},
        )
        # The rig standard (RIG_STANDARD.md): the identified plant on both action terms, the command limiter from
        # S2R_CMD_VEL_CAP / S2R_CMD_ACC_CAP, goal time 3, the controller's factory velocity limits. The shared
        # dynamics brackets describe the mug, not the board, so they are dropped.
        _apply_teacher_dr(self)
        _apply_actuation_dr(self)
        if getattr(self.actions.arm_action, "cmd_brake", False):
            self.rewards.early_termination.params["term_keys"].append("command_fault")
            self.rewards.arm_overspeed = RewTerm(
                func=joint_speed_over_l2,
                weight=-10.0,
                params={"limit": self.actions.arm_action.cmd_vel_cap, "asset_cfg": _ARM_JOINTS},
            )
        for name in _DYNAMICS_DR_EVENTS:
            setattr(self.events, name, None)
        for term in (self.actions.arm_action, self.actions.gripper_action):
            term.goal_time_periods = (LIFT_PLANT_GOAL_TIME_PERIODS, LIFT_PLANT_GOAL_TIME_PERIODS)
        for name, limit in LIFT_PLANT_VELOCITY_LIMITS.items():
            self.scene.robot.actuators[name].velocity_limit_sim = limit
        apply_rig_gripper(self)
        apply_standard_step(self)
        # the board is never let go: opening takes an action the policy's noise does not reach, and closing one
        # its noise reaches now and then
        self.actions.gripper_action.binary_latch = BOARD_GRIP_OPEN_AT
        self.actions.gripper_action.binary_latch_close = BOARD_GRIP_CLOSE_AT
        # side view across the rack: the arm's reach, the board in its slot, the rack on the table
        apply_dev_video_camera(self, eye=(0.75, 0.3, 0.45), lookat=(-0.05, 0.25, 0.2))
        # The board's and the rack's unknowns, per env at startup: board plastic density and surface, rack mass
        # and the feet's grip on the table.
        for name, asset, mass_scale, friction in (
            ("board", "object", (1 / 1.2, 1.2), (0.2, 0.45)),
            ("rack", "rack", (1 / 1.33, 1.33), (0.5, 1.0)),
        ):
            setattr(
                self.events,
                f"{name}_mass",
                EventTerm(
                    func=mdp.randomize_rigid_body_mass,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg(asset, body_names=".*"),
                        "mass_distribution_params": mass_scale,
                        "operation": "scale",
                        "distribution": "log_uniform",
                    },
                ),
            )
            setattr(
                self.events,
                f"{name}_material",
                EventTerm(
                    func=mdp.randomize_rigid_body_material,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg(asset, body_names=".*"),
                        "static_friction_range": friction,
                        "dynamic_friction_range": friction,
                        "restitution_range": (0.0, 0.0),
                        "num_buckets": 64,
                    },
                ),
            )


@configclass
class TrossenBoardPickEnvCfg_PLAY(TrossenBoardPickEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.reset_held_start.params["fraction"] = 0.0


@configclass
class TrossenBoardPickDistillEnvCfg(TrossenBoardPickEnvCfg):
    """Distillation stage of the board pick: the teacher's world with the rig student
    (trossen_plant_cfg.apply_rig_student). The starts that are not recorded ones span the whole line from the
    pre-grasp to home from the first episode: the teacher knows the way, and nothing here paces a curriculum."""

    def teacher_adapter(self, env):
        """Called as ``adapter(teacher, obs)`` by the distillation's rollout for the student's targets."""
        return rig_student_teacher_adapter(env)

    def placement_scale(self) -> float:
        """The fraction of the task's placement errors this stage runs under."""
        return RIG_STUDENT_PLACEMENT_SCALE

    def teacher_driven_fraction(self) -> float:
        """The share of the distillation's episodes its teacher drives."""
        return RIG_STUDENT_TEACHER_DRIVEN

    def final_learning_rate(self) -> float:
        """The distillation's learning rate at its last iteration."""
        return RIG_STUDENT_FINAL_LEARNING_RATE

    def __post_init__(self):
        super().__post_init__()
        apply_rig_student(self)
        scale_placement(self, self.placement_scale())
        self.events.reset_arm_grasp_bank.params["alpha_min"] = 0.0
        self.curriculum.grow_approach = None


@configclass
class TrossenBoardPickDistillEnvCfg_PLAY(TrossenBoardPickDistillEnvCfg):
    """Evaluation as on the rig: no recorded starts, and the task's own placement errors (the probes scale them)."""

    def placement_scale(self) -> float:
        return 1.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.events.reset_held_start.params["fraction"] = 0.0
        if getattr(self.actions.arm_action, "cmd_brake", False):
            self.events.reset_arm_grasp_bank.params["bank_fraction"] = 1.0
            self.events.reset_arm_grasp_bank.params["alpha_min"] = 1.0
