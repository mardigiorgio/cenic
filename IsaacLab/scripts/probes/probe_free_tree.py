# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The FREE mug tree of the hardware world, checked before any training hour is spent.
Kitless. Builds the tree distillation task (rigid tree, tree placement DR, tree-relative
goal, nominal student goal) and asserts, over N envs:

1. placement: every tree stands inside the placement brackets, upright, and the draws
   actually spread;
2. rest: two seconds of zero action leave every tree where it was (no drift, no sink);
3. frame: the live goal-branch frame equals an independent rigid-transform of the
   authored constants by each tree's own displacement;
4. gate: the mug teleported to the LIVE goal threads the branch in every env, and at the
   NOMINAL goal it does not in the envs whose tree moved appreciably;
5. hang: a mug released on the live branch stays threaded for two seconds and the tree
   neither tips nor slides;
6. views: the teacher's goal varies with the tree while the student's stays constant.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_free_tree.py physics=newton \\
      env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Distill-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--settle_steps", type=int, default=60)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")  # the rig with rails, the trained world

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_tree import mdp  # noqa: E402
from isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg import (  # noqa: E402
    GOAL_BRANCH_AXIS_ENV,
    GOAL_BRANCH_BASE_ENV,
    TREE_POS,
    TREE_YAW_DEG,
)
from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import TREE_SHIFT_M, TREE_YAW_SHIFT_RAD  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[free-tree] {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def tree_state(u):
    tree = u.scene["tree"]
    p = tree.data.root_pos_w.torch - u.scene.env_origins
    q = tree.data.root_quat_w.torch
    return p.clone(), q.clone()


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def teleport_object(u, pos_w: torch.Tensor, quat_w: torch.Tensor) -> None:
    obj = u.scene["object"]
    obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos_w, quat_w], dim=-1))
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(u.num_envs, 6, device=u.device))
    u.scene.write_data_to_sim()
    u.sim.step()
    u.scene.update(u.physics_dt)


def goal_world(u, cmd_b: torch.Tensor):
    robot = u.scene["robot"]
    return combine_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, cmd_b[:, :3], cmd_b[:, 3:]
    )


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 7
    apply_solver_choice(env_cfg, args_cli.solver)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    n = u.num_envs
    env.reset()
    zero = torch.zeros(n, u.action_manager.total_action_dim, device=u.device)

    # 1. placement inside the brackets, upright, spread
    p0, q0 = tree_state(u)
    dxy = p0[:, :2] - torch.tensor(TREE_POS[:2], device=u.device)
    dyaw = wrap(yaw_of(q0) - math.radians(TREE_YAW_DEG))
    tilt = mdp.tree_tilt(u)
    check(
        "placement inside brackets",
        bool((dxy.abs() <= TREE_SHIFT_M + 1e-4).all() and (dyaw.abs() <= TREE_YAW_SHIFT_RAD + 1e-3).all()),
        f"max |dx,dy| {dxy.abs().max():.4f} m, max |dyaw| {dyaw.abs().max():.3f} rad",
    )
    check("placement upright", bool((tilt < 0.01).all()), f"max tilt {tilt.max():.4f} rad")
    check(
        "placement draws spread",
        bool(dxy[:, 0].std() > 0.3 * TREE_SHIFT_M and dyaw.std() > 0.3 * TREE_YAW_SHIFT_RAD),
        f"std dx {dxy[:, 0].std():.4f} m, std dyaw {dyaw.std():.3f} rad",
    )

    # 2. rest under gravity
    for _ in range(args_cli.settle_steps):
        env.step(zero)
    p1, q1 = tree_state(u)
    drift = (p1 - p0).abs().max(dim=0).values
    check(
        "rest: no drift or sink",
        bool((drift < 1e-3).all() and (mdp.tree_tilt(u) < 0.01).all()),
        f"max drift xyz {[f'{d:.4f}' for d in drift.tolist()]} m, max tilt {mdp.tree_tilt(u).max():.4f} rad",
    )

    # 3. live branch frame vs an independent rigid transform of the constants
    R_live = matrix_from_quat(q1).double()
    yaw_n = math.radians(TREE_YAW_DEG)
    R_nom = torch.tensor(
        [[math.cos(yaw_n), -math.sin(yaw_n), 0.0], [math.sin(yaw_n), math.cos(yaw_n), 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=u.device,
    )
    R_delta = R_live @ R_nom.T.expand(n, 3, 3)
    t_delta = p1.double() - (R_delta @ torch.tensor(TREE_POS, dtype=torch.float64, device=u.device)).squeeze(-1)
    b0_ref = (R_delta @ torch.tensor(GOAL_BRANCH_BASE_ENV, dtype=torch.float64, device=u.device)) + t_delta
    ax_ref = R_delta @ torch.tensor(GOAL_BRANCH_AXIS_ENV, dtype=torch.float64, device=u.device)
    b0, ax = mdp.branch_frame(u, GOAL_BRANCH_BASE_ENV, GOAL_BRANCH_AXIS_ENV, p1)
    err = max(float((b0.double() - b0_ref).abs().max()), float((ax.double() - ax_ref).abs().max()))
    check("frame matches independent transform", err < 1e-5, f"max abs error {err:.2e}")
    # The loop slides freely along the branch axis (10 cm of usable branch), so only the
    # horizontal shift PERPENDICULAR to the branch can unthread a mug left at the nominal
    # goal; the loop is ~2 cm wide and the hung mug pitches ~38 deg, so a horizontal
    # shift projects onto the loop width by ~0.8: 1.6 cm of perpendicular shift must fail.
    axis_h = torch.tensor(GOAL_BRANCH_AXIS_ENV[:2], device=u.device)
    axis_h = axis_h / axis_h.norm()
    perp = (dxy - (dxy @ axis_h).unsqueeze(-1) * axis_h).norm(dim=-1)
    moved = perp > 0.016
    check(
        "frame moves with the tree",
        bool((b0 - torch.tensor(GOAL_BRANCH_BASE_ENV, device=u.device)).norm(dim=-1)[moved].min() > 0.005),
        f"{int(moved.sum())} envs shifted > 1.6 cm across the branch",
    )

    # 4. threading gate at the live goal and at the nominal goal
    term = u.command_manager.get_term("object_pose")
    live_pos, live_quat = goal_world(u, term.command)
    teleport_object(u, live_pos, live_quat)
    threaded_live = mdp.branch_through_handle(u, GOAL_BRANCH_BASE_ENV, GOAL_BRANCH_AXIS_ENV)
    check(
        "gate: mug at the live goal threads",
        float(threaded_live.float().mean()) >= 0.95,
        f"{int(threaded_live.sum())}/{n} threaded",
    )
    nom_pos, nom_quat = goal_world(u, term.nominal_command_b)
    teleport_object(u, nom_pos, nom_quat)
    threaded_nom = mdp.branch_through_handle(u, GOAL_BRANCH_BASE_ENV, GOAL_BRANCH_AXIS_ENV)
    frac_moved_threaded = float(threaded_nom[moved].float().mean()) if bool(moved.any()) else 0.0
    check(
        "gate: mug at the nominal goal fails where the tree moved across the branch",
        frac_moved_threaded <= 0.2,
        f"{int(threaded_nom[moved].sum())}/{int(moved.sum())} shifted envs still read threaded",
    )

    # 5. hang stability: release on the live branch, two seconds of zero action
    teleport_object(u, live_pos, live_quat)
    p_before, _ = tree_state(u)
    for _ in range(args_cli.settle_steps):
        env.step(zero)
    threaded_after = mdp.branch_through_handle(u, GOAL_BRANCH_BASE_ENV, GOAL_BRANCH_AXIS_ENV)
    p_after, _ = tree_state(u)
    slide = (p_after[:, :2] - p_before[:, :2]).norm(dim=-1)
    check(
        "hang: mug stays threaded",
        float(threaded_after.float().mean()) >= 0.9,
        f"{int(threaded_after.sum())}/{n} still threaded after {args_cli.settle_steps} steps",
    )
    check(
        "hang: tree neither tips nor slides",
        bool((mdp.tree_tilt(u) < 0.035).all() and (slide < 0.005).all() and not mdp.tree_toppled(u).any()),
        f"max tilt {mdp.tree_tilt(u).max():.4f} rad, max slide {slide.max():.4f} m",
    )

    # 6. teacher goal follows the tree, student goal is constant
    teacher_goal = mdp.generated_commands(u, "object_pose")
    student_goal = mdp.nominal_object_pose(u, "object_pose")
    check(
        "views: teacher goal varies, student goal constant",
        bool(teacher_goal[:, :2].std(dim=0).max() > 0.003 and (student_goal - student_goal[0]).abs().max() < 1e-6),
        f"teacher xy std {teacher_goal[:, :2].std(dim=0).max():.4f} m, "
        f"student spread {(student_goal - student_goal[0]).abs().max():.1e}",
    )

    env.close()
    print(f"[free-tree] {'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
