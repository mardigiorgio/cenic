# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the plate tasks: the mug lift's set, verbatim.

The plate tasks are deliberately the same MDP on different geometry — the
rim-circle reach kernel, the grasp-gated ratchet, the success gate and the
containment terminations all read the scene through entity names and live
poses, none of them mug-specific. Anything plate-only added later lives here.
"""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_tasks.contrib.trossen_mug_lift.mdp import *  # noqa: F401,F403
from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _finite


def slab_top_edge_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    half_length: float,
    half_height: float,
    clearance: float = 0.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reach shaping on the TCP's distance to a line ``clearance`` above a standing slab's top edge: the segment along
    the slab's body x at body z = half_height + clearance. The TCP is the fingers' root at the palm, so the target
    holds the palm just clear of the edge with the fingers down both faces, the pinch across the slab's thickness.

    The slab's center sits inside the rack between the wires, where a root pull drags the fingers into them;
    every point of the top edge stands above the wires and is reachable. Read in the slab's live frame, so the
    target follows the slab if it leans in its slot."""
    obj = env.scene[object_cfg.name]
    tcp = env.scene[ee_frame_cfg.name].data.target_pos_w.torch[..., 0, :]
    local = quat_apply_inverse(obj.data.root_quat_w.torch, tcp - obj.data.root_pos_w.torch)
    nearest = torch.stack(
        [
            torch.clamp(local[:, 0], -half_length, half_length),
            torch.zeros_like(local[:, 0]),
            torch.full_like(local[:, 0], half_height + clearance),
        ],
        dim=-1,
    )
    distance = torch.linalg.vector_norm(local - nearest, dim=-1)
    return _finite(1.0 - torch.tanh(distance / std))


def slab_pinch_point_distance(
    env: ManagerBasedRLEnv,
    std: float,
    point_b: tuple[float, float, float],
    pad_offset: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reach shaping on the distance from the pads' midpoint (``pad_offset`` along the fingers from the TCP, which is
    their root at the palm) to ``point_b`` in the slab's frame: the point of its mid-plane the pads pinch. That point
    lies inside the slab, so the pads' midpoint reaches it only with the fingers down both faces. A two-pad pinch is
    a pivot about the pads' axis: placed above the centre of mass the slab hangs level, anywhere else along the edge
    it swings to hang below the pinch."""
    obj = env.scene[object_cfg.name]
    frame = env.scene[ee_frame_cfg.name].data
    tcp = frame.target_pos_w.torch[..., 0, :]
    axis = quat_apply(
        frame.target_quat_w.torch[..., 0, :], torch.tensor([1.0, 0.0, 0.0], device=tcp.device).expand_as(tcp)
    )
    local = quat_apply_inverse(obj.data.root_quat_w.torch, tcp + pad_offset * axis - obj.data.root_pos_w.torch)
    distance = torch.linalg.vector_norm(local - torch.tensor(point_b, device=tcp.device, dtype=local.dtype), dim=-1)
    return _finite(1.0 - torch.tanh(distance / std))


# The shared success machinery lives with the platform (mug-lift mdp); the
# star import above already re-exports it. Kept names for the task cfgs:
# ObjectPoseSuccessCommand, SUCCESS_POS_THRESHOLD, SUCCESS_TILT_THRESHOLD.
