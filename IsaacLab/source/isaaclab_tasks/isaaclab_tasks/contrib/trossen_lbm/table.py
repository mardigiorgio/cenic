# SPDX-License-Identifier: BSD-3-Clause
"""Geometry used by the bin and utensil tasks. All frame transforms use XYZW."""

from functools import cache

import numpy as np
import torch
from scipy.spatial import ConvexHull

from pxr import Usd, UsdGeom

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ..trossen_mug_lift import mdp
from ..trossen_mug_lift.trossen_plant_cfg import RimPickRewardsCfg, TrossenMugLiftPlantEnvCfg
from ..trossen_mug_slide.trossen_sim2real_cfg import apply_rig_gripper
from ..trossen_mug_tree.standard_hang import command_observation
from .common import ASSETS, TABLE, axis, norm, pose, setup, speed

BIN_HEIGHT = 0.092
BIN_Z = TABLE + 0.051
QUARTER_TURN = (0.0, 0.0, 2**-0.5, 2**-0.5)


def pads(env):
    """World centres of the two gripping surfaces at the distal pads."""
    robot = env.scene["robot"]
    if not hasattr(env, "_lbm_pads"):
        ids = [robot.find_bodies(name)[0][0] for name in mdp._PAD_BODIES]
        env._lbm_pads = (
            ids,
            torch.tensor([[0.06105, -0.02297, -0.0014], [0.06105, 0.02297, -0.0014]], device=env.device),
        )
    ids, offsets = env._lbm_pads
    p = robot.data.body_pos_w.torch[:, ids]
    return p + quat_apply(robot.data.body_quat_w.torch[:, ids], offsets.expand_as(p))


def finger_axis(env):
    """Direction from the palm towards the ends of the fingers."""
    if not hasattr(env, "_lbm_pads"):
        pads(env)
    return axis(env.scene["robot"].data.body_quat_w.torch[:, env._lbm_pads[0][0]], 0)


def jaw(points):
    across = points[:, 0] - points[:, 1]
    return across / norm(across).clamp_min(1e-7)[:, None]


def clamp(env, name, points):
    forces = env.scene.sensors[name].data.force_matrix_w.torch.sum(dim=2)
    pressure = (forces * jaw(points)[:, None]).sum(dim=-1)
    aligned = pressure.abs() > 0.5 * norm(forces)
    return (pressure.prod(dim=1) < 0) & (aligned & (pressure.abs() > 0.04)).all(dim=1)


def release_quality(env, free):
    grip = env.action_manager.get_term("gripper_action")
    request = grip.raw_actions.mean(dim=1) / grip.cfg.binary_latch
    return torch.where(~grip._closed[:, 0], 0.75 + 0.25 * free, 0.55 * torch.sigmoid(4 * request - 1))


def bin_stands(env, name):
    pos, rot = pose(env, name)
    return (
        (axis(rot)[:, 2] > 0.98)
        & (speed(env, name) < 0.04)
        & ((pos[:, 2] - env.scene.env_origins[:, 2] - TABLE - 0.05).abs() < 0.008)
    )


@cache
def vertices(name, device):
    """Extreme points suffice for testing containment in a convex receptacle."""
    stage = Usd.Stage.Open(str(ASSETS / f"{name}.usda"))
    points = np.concatenate(
        [np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    )
    return torch.as_tensor(points[ConvexHull(points).vertices], dtype=torch.float32, device=device)


def in_bin(env, item_name, mesh_name, bin_name):
    """Exact vertex test against TRI Amuse's four tilted walls, floor and lip.

    Returns every hull vertex inside, and the lowest height in the bin frame.
    The allowance is for finite contact compliance at walls and floor.
    """
    xyz = vertices(mesh_name, env.device)
    obj, q = pose(env, item_name)
    origin, bq = pose(env, bin_name)
    rows = torch.stack([quat_apply_inverse(bq, axis(q, i)) for i in range(3)], dim=1)
    offset = quat_apply_inverse(bq, obj - origin)
    relative = xyz @ rows + offset[:, None, :]
    x, y, z = relative.unbind(dim=-1)
    inside = (x.abs() <= 0.114 + 0.05004 * z) & (y.abs() <= 0.073 + 0.05004 * z) & (z >= -0.0415) & (z < 0.042)
    return inside.all(dim=1), z.amin(dim=1)


@configclass
class TableEnvCfg(TrossenMugLiftPlantEnvCfg):
    """Identified plant with one binary driver and exactly one start, at home."""

    def configure(self, seconds, eye, lookat):
        self.actions.gripper_action.shared_gripper = False
        apply_rig_gripper(self)
        self.actions.gripper_action.binary_open = 0.021
        self.actions.arm_action.scale = {"follower_left_joint_[0-2]": 0.5, "follower_left_joint_[3-5]": 1.0}
        setup(self, seconds, eye, lookat)
        self.scene.pad_object_contact.track_contact_points = False
        self.scene.pad_left_contact = None
        self.scene.pad_right_contact = None
        self.scene.arm_body_contact = None  # Mug-only sensor for the original wall and base sectors.
        self.commands = {}
        policy = self.observations.policy
        policy.target_object_position = None
        policy.arm_anchor = None
        policy.grip_anchor = None
        policy.arm_command = ObservationTermCfg(func=command_observation)
        self.rewards = RimPickRewardsCfg()
        self.rewards.pickup = None
