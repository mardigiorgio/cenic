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
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_inv, quat_mul

from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
from isaaclab_tasks.contrib.trossen_mug_lift.mdp import *  # noqa: F401,F403
from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _PAD_BODIES, _finite, opposed_grasp


def board_pad_geometry(env, board_size):
    """Worst pad edge clearance, centre depth, face skew and face gap in metres.

    In stationary_ai.usd the inner surfaces within 1 mm of the two gripping faces
    span x = 52.5..69.6 mm and z = -11.2..8.4 mm in the respective finger frames.
    Project each bounding rectangle onto the board. Coverage estimates the available
    contact area geometrically. The sensors report net forces, not a pressure map.
    """
    robot, board = env.scene["robot"], env.scene["object"].data
    if not hasattr(env, "_board_pad_frames"):
        ids = [robot.find_bodies(name)[0][0] for name in _PAD_BODIES]
        offsets = torch.tensor([[0.06105, -0.02297, -0.0014], [0.06105, 0.02297, -0.0014]], device=env.device)
        env._board_pad_frames = ids, offsets
    ids, offsets = env._board_pad_frames
    q = board.root_quat_w.torch[:, None, :].expand(-1, 2, -1)
    pos = quat_apply_inverse(q, robot.data.body_pos_w.torch[:, ids] - board.root_pos_w.torch[:, None, :])
    axes = matrix_from_quat(quat_mul(quat_inv(q), robot.data.body_quat_w.torch[:, ids]))
    center = pos + (axes * offsets[:, None, :]).sum(dim=-1)
    extent = 0.00855 * axes[..., 0].abs() + 0.0098 * axes[..., 2].abs()
    side = board_size[0] / 2 - center[..., 0].abs() - extent[..., 0]
    depth = board_size[2] / 2 - center[..., 2].abs()
    clearance = torch.minimum(side, depth - extent[..., 2]).amin(dim=1)
    skew = 2 * extent[..., 1].amax(dim=1)
    # Check the two opposite faces, including when the board is yawed by 180 degrees.
    left = center[..., 1].amax(dim=1) - board_size[1] / 2
    right = -center[..., 1].amin(dim=1) - board_size[1] / 2
    gap = torch.maximum(left.abs(), right.abs())
    return clearance, depth.amin(dim=1), skew, gap, torch.minimum(left, right)


def board_pad_grip(env, board_size, held, sensor_name, max_force):
    """Give continuous feedback while approaching. Require both pad faces on the board to deliver."""
    clearance, _, skew, gap, straddle = board_pad_geometry(env, board_size)
    # The nominal deep holds have 12-23 mm to spare. Allow 5 mm to accommodate
    # movement in the grip. A corner contact with a tilted pad cannot pass on depth alone.
    depth = _finite(((clearance + 0.012) / 0.024).clamp(0, 1))
    aligned = _finite((1 - skew / 0.010).clamp(0, 1))
    approach = depth * aligned * (straddle >= -0.001)
    contact = held & (skew < 0.002) & (gap < 0.001) & opposed_grasp(env, sensor_name, 5.0, max_force)
    return approach, depth.square() * contact, contact & (clearance >= 0.005)


class board_grasp(std.held_at_goal):
    """Score the approach and the first firm grasp. Recheck the grip throughout the carry."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._clamped = torch.zeros_like(self._stable)
        self._firm = torch.zeros_like(self._stable)
        self._extracted = torch.zeros_like(self._stable)
        self._visited = torch.zeros_like(self._stable)
        self._seeded_at_goal = torch.zeros_like(self._stable)
        self._closed = torch.zeros_like(self._stable)
        self._close_margin = torch.zeros_like(self._count, dtype=torch.float)
        self._best_approach = torch.full_like(self._close_margin, -1.0)
        self.quality = torch.zeros_like(self._close_margin)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._clamped[ids] = False
        self._firm[ids] = False
        self._extracted[ids] = False
        self._visited[ids] = False
        self._seeded_at_goal[ids] = False
        self._closed[ids] = False
        self._close_margin[ids] = 0.0
        self._best_approach[ids] = -1.0
        self.quality[ids] = 0.0

    def __call__(self, env, sensor_name, board_size, extract_height, threshold=0.01, gate="clamp"):
        command = env.command_manager.get_term("object_pose")
        held = std.object_held(env, sensor_name, threshold, gate).bool()
        approach, quality, firm = board_pad_grip(env, board_size, held, sensor_name, command.cfg.hold_force_range[1])
        self.quality[:] = quality
        inside = command._compute_success(*command._compute_error())
        self._track(inside & firm & ~env.reset_terminated)
        practice = getattr(env, "_held_started", False)
        first = self._best_approach < 0
        self._seeded_at_goal |= first & inside & practice
        gain = torch.where(first, 0.0, (approach - self._best_approach).clamp_min(0))
        self._best_approach[:] = torch.maximum(self._best_approach, approach)
        first_pick = firm & ~self._firm
        self._firm |= firm
        self._clamped |= held
        self._extracted |= held & std.object_lifted(env, extract_height).bool()
        self._visited |= held & inside & ~env.reset_terminated
        # Both success fields now require a bounded two-pad force throughout the hold.
        command.record_delivery(
            self._stable,
            success_rate_physical=self._stable,
            board_clamped=self._clamped,
            board_full_pad_grasp=self._firm,
            board_full_pad_at_end=firm & ~env.reset_terminated,
            board_extracted=self._extracted,
            board_reached_goal=self._visited,
        )
        # An isolated exploration sample can latch the gripper. Reward a margin at
        # closure only once, and only if that closure produces a full-pad grasp.
        grip = env.action_manager.get_term("gripper_action")
        closed = grip._closed.reshape(-1)
        margin = (-grip.raw_actions.mean(dim=1) - grip.cfg.binary_latch_close) / 0.15
        self._close_margin[:] = torch.where(closed & ~self._closed, _finite(margin).clamp(0, 1), self._close_margin)
        self._closed[:] = closed
        pickup = torch.where(
            first_pick & closed & ~(practice | env.reset_terminated), 0.5 + 0.5 * self._close_margin, 0.0
        )
        return torch.where(env.reset_terminated, 0.0, gain + pickup) / env.step_dt


def board_hold(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Only an uninterrupted, full-pad hold at the carry goal pays per second."""
    grasp = env.reward_manager.get_term_cfg("grasp").func
    return (grasp._stable & ~grasp._seeded_at_goal).float()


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
