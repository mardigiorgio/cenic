# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The hang's near-goal held starts through the training config, every randomization on.

The rig-standard hang (IsaacContrib-MugHang-Trossen-Std-v0) with ``reset_held_start`` selecting every env and sampling
all levels of the start file (the shipped one, or ``--starts``; its curriculum off). After the reset, per env: the
start records (held start set, pre-grasp bank start cleared), the level (the start whose mug position and arm pose
are nearest), the tree's distance from its authored spot (with ``--tree_real_weight`` the tree weighs what it does at
the end of its schedule and no limit on it ends an episode, so what each start does to it by itself is read: how far
it slides from where the reset put it and the mug's force on it, at its peak and at the end of the hold). Then
``--hold_s`` of zero arm action (which holds the start pose) with the binary gripper commanded closed (open in the
starts below level 0, where the mug hangs released), recording any env that terminates and, over the first
``--pop_steps`` steps, the mug's peak speed and peak rise (a start written in penetration is pushed out at once); at
the end, per level: the clamp gate of the grasp term, the branch threading, whether the hang stands, the tree's tilt
and shift, the arm's drift from the start pose, the mug's displacement from its start pose. Last, the level-0 envs
open the gripper with the arm still for ``--release_s`` and the hung latch of the hang's success term is read.

    ./isaaclab.sh -p scripts/probes/probe_hang_held_reset.py --solver icf-adaptive physics=newton
    ./isaaclab.sh -p scripts/probes/probe_hang_held_reset.py --starts <starts.json> --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=96)
parser.add_argument("--hold_s", type=float, default=1.5)
parser.add_argument("--release_s", type=float, default=4.0)
parser.add_argument("--out", type=str, default="")
parser.add_argument("--starts", type=str, default="", help="start-state file; default: the task's own")
parser.add_argument("--pop_steps", type=int, default=6, help="steps after the reset over which the mug's pop is read")
parser.add_argument(
    "--tree_real_weight",
    action="store_true",
    help="draw the tree's mass from the end of its schedule and lift its limits, so what a start does to it is read",
)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_slide.mdp import _sensor_force_mag
    from isaaclab_tasks.contrib.trossen_mug_tree.mdp import branch_through_handle, tree_tilt
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg import (
        GOAL_BRANCH_AXIS_ENV,
        GOAL_BRANCH_BASE_ENV,
    )
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import HANG_HELD_STARTS_PATH
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with open(args_cli.starts or HANG_HELD_STARTS_PATH) as f:
        starts = json.load(f)
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum.grow_held = None
        env_cfg.events.reset_held_start.params["fraction"] = 1.0
        env_cfg.events.reset_held_start.params["trajectory"] = starts
        env_cfg.episode_length_s = 600.0
        if args_cli.tree_real_weight:
            mass_params = env_cfg.events.tree_mass.params
            mass_params["start_range"] = tuple(mass_params["end_range"])
            if env_cfg.terminations.tree_toppled is not None:
                env_cfg.terminations.tree_toppled.params.update(max_tilt=1.0e3, max_shift=1.0e3)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        print("[held-reset] reset event order:", u.event_manager.active_terms["reset"], flush=True)
        robot, obj, tree = u.scene["robot"], u.scene["object"], u.scene["tree"]
        origins = u.scene.env_origins
        am = u.action_manager
        arm_term = am.get_term("arm_action")
        arm_ids = robot.find_joints(list(arm_term._joint_names), preserve_order=True)[0]
        names = list(am.active_terms)
        dims = am.action_term_dim
        grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
        gate = {"branch_base_env": GOAL_BRANCH_BASE_ENV, "branch_axis_env": GOAL_BRANCH_AXIS_ENV}

        env.reset()
        obj_p = (obj.data.root_pos_w.torch - origins).clone()
        q0 = robot.data.joint_pos.torch[:, arm_ids].clone()
        # a start is told by its mug position and its arm pose together: the starts of the return home share one mug
        start_p = torch.tensor([st["object_pose"][:3] for st in starts], device=dev)
        start_q = torch.tensor([[st["pose"][name] for name in arm_term._joint_names] for st in starts], device=dev)
        which = torch.cdist(torch.cat([obj_p, q0], dim=1), torch.cat([start_p, start_q], dim=1)).argmin(dim=1)
        level = torch.tensor([st["level"] for st in starts], device=dev)[which]
        mug_err = torch.linalg.vector_norm(obj_p - start_p[which], dim=-1)
        tree_p0 = torch.linalg.vector_norm(
            tree.data.root_pos_w.torch[:, :2] - origins[:, :2] - tree.data.default_root_state.torch[:, :2], dim=-1
        )
        held_flag = getattr(u, "_held_started")
        bank_flag = getattr(u, "_bank_started", torch.zeros_like(held_flag))
        out = {
            "held_started_all": bool(held_flag.all()),
            "bank_started_any": bool(bank_flag.any()),
            "mug_to_start_max_m": float(mug_err.max()),
            "arm_to_start_max_rad": float((q0 - start_q[which]).abs().max()),
            "tree_from_authored_max_m": float(tree_p0.max()),
        }
        print("[held-reset] after reset:", out, flush=True)

        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, grip_cols] = -1.0
        # a start below level 0 is the mug hanging with the hand open: its hand stays open
        act[level < 0, grip_cols] = 1.0
        died = torch.zeros(n, dtype=torch.bool, device=dev)
        pop_speed = torch.zeros(n, device=dev)
        pop_rise = torch.zeros(n, device=dev)
        # what the start does to the tree with the arm still: the mug's force on it, at its peak and at the end
        hold_steps = int(round(args_cli.hold_s / u.step_dt))
        tree_force_peak = torch.zeros(n, device=dev)
        tree_force_end = torch.zeros(n, device=dev)
        tree_p_reset = tree.data.root_pos_w.torch[:, :2].clone()
        for k in range(hold_steps):
            _, _, term, trunc, _ = env.step(act)
            died |= term | trunc
            tree_force = _sensor_force_mag(u, "object_tree_contact")
            tree_force_peak = torch.maximum(tree_force_peak, tree_force)
            if k >= hold_steps - 10:
                tree_force_end += tree_force / 10.0
            if k < args_cli.pop_steps:
                pop_speed = torch.maximum(pop_speed, torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1))
                pop_rise = torch.maximum(pop_rise, obj.data.root_pos_w.torch[:, 2] - origins[:, 2] - obj_p[:, 2])
        mug_move = torch.linalg.vector_norm(obj.data.root_pos_w.torch - origins - obj_p, dim=-1)
        held = std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5
        threaded = branch_through_handle(u, **gate)
        tilt = tree_tilt(u)
        shift = torch.linalg.vector_norm(
            tree.data.root_pos_w.torch[:, :2] - origins[:, :2] - tree.data.default_root_state.torch[:, :2], dim=-1
        )
        slid = torch.linalg.vector_norm(tree.data.root_pos_w.torch[:, :2] - tree_p_reset, dim=-1)
        drift = (robot.data.joint_pos.torch[:, arm_ids] - q0).abs().max(dim=1).values
        hung_term = u.reward_manager.get_term_cfg("hung").func
        stands = hung_term._succeeded & hung_term._holds
        per_level = {}
        for lv in sorted(set(level.tolist())):
            m = (level == lv) & ~died
            per_level[lv] = {
                "envs": int((level == lv).sum()),
                "terminated": int(((level == lv) & died).sum()),
                "held": int((held & m).sum()),
                "threaded": int((threaded & m).sum()),
                "hang_stands": int((stands & m).sum()),
                "tree_tilt_max": float(tilt[m].max()) if m.any() else None,
                "tree_shift_max": float(shift[m].max()) if m.any() else None,
                "tree_slid_from_reset_mm_median_max": [
                    round(float(slid[m].median()) * 1e3, 2),
                    round(float(slid[m].max()) * 1e3, 2),
                ]
                if m.any()
                else None,
                "mug_on_tree_peak_n_median_max": [
                    round(float(tree_force_peak[m].median()), 2),
                    round(float(tree_force_peak[m].max()), 2),
                ]
                if m.any()
                else None,
                "mug_on_tree_end_n_median_max": [
                    round(float(tree_force_end[m].median()), 2),
                    round(float(tree_force_end[m].max()), 2),
                ]
                if m.any()
                else None,
                "arm_drift_max_rad": float(drift[m].max()) if m.any() else None,
                "mug_move_max_m": float(mug_move[m].max()) if m.any() else None,
                "mug_pop_speed_max_m_s": float(pop_speed[level == lv].max()),
                "mug_pop_rise_max_m": float(pop_rise[level == lv].max()),
            }
            print(f"[held-reset] L{lv}: {per_level[lv]}", flush=True)
        out["hold"] = per_level

        l0 = (level == 0) & ~died
        act[:, grip_cols] = 1.0
        for _ in range(int(round(args_cli.release_s / u.step_dt))):
            env.step(act)
        latched = u.reward_manager.get_term_cfg("hung").func._succeeded
        out["release_level0"] = {"envs": int(l0.sum()), "hung_latched": int((latched & l0).sum())}
        print("[held-reset] level-0 release, arm still:", out["release_level0"], flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(out, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
