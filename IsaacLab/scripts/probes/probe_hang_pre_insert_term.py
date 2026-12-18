# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The hang's pre-insertion carry target, tested without computing it.

The rig-standard hang with every env reset to a held start (all levels of the shipped file, the tree at its authored
pose). The staged carry-and-insert term (``standard_hang.hang_carry_insert``), read after the gripper has clamped, must
rise level by level toward the branch, read more than 1 (the carry's most) at the level the pre-insertion pose was taken
from and 2 at the held depth on the branch. ``standard_hang.pre_insert_keypoint_distance`` must then read:
1. about zero in the envs started at the level the target pose was taken from, and more the further the level is
   from it, in the order of the levels' back-off;
2. the same value after the tree and the mug of every env are moved together by one rigid transform (a yaw about the
   tree's root and a shift), applied here with scipy rotations, independently of the term's own frame algebra;
3. a larger value, by about the shift, after the tree alone is shifted by a further distance.
Last, the staged value (``standard_hang.carry_insert_value``) with the mug placed by hand:
4. along the line from before the pre-insertion level's pose to the held depth's (the recorded insertion, not the
   term's branch axis) it must rise at every step, with no level stretch to park on;
5. across that line it must fall as the handle loop leaves the branch axis, to less than the carry's most.
6. With discovery enabled a mug seeded on the branch earns no insertion or success just for being released.
   The original profile tests the income following release.
7. From an unthreaded clamp, a scripted slow insertion followed by a release can earn a stable hang.

    ./isaaclab.sh -p scripts/probes/probe_hang_pre_insert_term.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=48)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import gymnasium as gym
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation as Rot

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_tree import standard_hang as hang
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (
        _HANG_HELD_STARTS,
        HANG_MUG_KEYPOINTS,
        HANG_PRE_INSERT_LEVEL,
        HANG_PRE_INSERT_POSE,
        HangStdRewardsCfg,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    starts = [st for st in _HANG_HELD_STARTS if 0 <= st["level"] <= 5]
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.events.reset_held_start.params["fraction"] = 1.0
        env_cfg.events.reset_held_start.params["trajectory"] = starts
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        obj, tree = u.scene["object"], u.scene["tree"]
        origins = u.scene.env_origins
        env.reset()
        obj_p = obj.data.root_pos_w.torch - origins
        start_p = torch.tensor([st["object_pose"][:3] for st in starts], device=dev)
        level = torch.tensor([st["level"] for st in starts], device=dev)[torch.cdist(obj_p, start_p).argmin(dim=1)]

        def dist():
            return hang.pre_insert_keypoint_distance(u, HANG_PRE_INSERT_POSE, HANG_MUG_KEYPOINTS)

        # 0. the staged carry-and-insert term over the held levels: it must rise level by level toward the branch,
        # read more than the carry's most at the pre-insertion level and 2 at the held depth on the branch
        am = u.action_manager
        names = list(am.active_terms)
        g0 = sum(am.action_term_dim[: names.index("gripper_action")])
        g1 = g0 + am.action_term_dim[names.index("gripper_action")]
        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, g0:g1] = -1.0
        for _ in range(10):
            env.step(act)
        params = u.reward_manager.get_term_cfg("carry_insert").params
        if "alignment_reward" in params:
            # This diagnostic compares the historical keypoint score across recorded poses.
            # The teacher now uses retained_carry, tested directly in test_hang_discovery.py.
            legacy = HangStdRewardsCfg().carry_insert.params
            gate = u.reward_manager.get_term_cfg("progress").params
            legacy.update(branch_radius=params["branch_radius"], tip=gate["s_range"][1])
            params = legacy
        staged = hang.hang_carry_insert(u, **params)
        sm = {lv: float(staged[level == lv].mean()) for lv in sorted(set(level.tolist()))}
        print("[pre-insert] 0. staged term by level:", {k: round(v, 3) for k, v in sm.items()}, flush=True)
        p0 = all(sm[a] > sm[b] for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)))
        p0 &= 1.05 < sm[HANG_PRE_INSERT_LEVEL] < 1.5 and abs(sm[0] - 2.0) < 0.1
        print(
            f"[pre-insert] 0. rises toward the branch, past 1 at the pre-insertion level, 2 on the branch:"
            f" {'PASS' if p0 else 'FAIL'}",
            flush=True,
        )
        env.reset()
        obj_p = obj.data.root_pos_w.torch - origins
        level = torch.tensor([st["level"] for st in starts], device=dev)[torch.cdist(obj_p, start_p).argmin(dim=1)]
        d0 = dist()
        ok = True
        means = {}
        for lv in sorted(set(level.tolist())):
            means[lv] = float(d0[level == lv].mean())
            print(
                f"[pre-insert] level {lv}: distance mean {means[lv]:.4f} m max {float(d0[level == lv].max()):.4f} m",
                flush=True,
            )
        ok &= means[HANG_PRE_INSERT_LEVEL] < 0.003
        ok &= all(means[lv] > means[HANG_PRE_INSERT_LEVEL] + 0.005 for lv in means if lv != HANG_PRE_INSERT_LEVEL)
        ok &= means[5] > means[4] > means[HANG_PRE_INSERT_LEVEL]
        print(f"[pre-insert] 1. zero at its own level, growing away from it: {'PASS' if ok else 'FAIL'}", flush=True)
        ok &= p0

        # 2. one rigid transform on tree and mug: a yaw about the tree's root, then a shift
        yaw, shift = 0.15, np.array([0.02, -0.015, 0.0])
        Rz = Rot.from_euler("z", yaw)
        tp = (tree.data.root_pos_w.torch - origins).cpu().numpy().astype(np.float64)
        tq = tree.data.root_quat_w.torch.cpu().numpy().astype(np.float64)
        mp = (obj.data.root_pos_w.torch - origins).cpu().numpy().astype(np.float64)
        mq = obj.data.root_quat_w.torch.cpu().numpy().astype(np.float64)
        tp2 = tp + shift
        tq2 = (Rz * Rot.from_quat(tq)).as_quat()
        mp2 = tp + Rz.apply(mp - tp) + shift
        mq2 = (Rz * Rot.from_quat(mq)).as_quat()

        def write(asset, p, q):
            pose = torch.tensor(np.concatenate([p, q], axis=1), device=dev, dtype=torch.float32)
            pose[:, :3] += origins
            asset.write_root_pose_to_sim_index(root_pose=pose)
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))

        write(tree, tp2, tq2)
        write(obj, mp2, mq2)
        d1 = dist()
        err = float((d1 - d0).abs().max())
        p2 = err < 1e-3
        print(
            f"[pre-insert] 2. tree and mug moved together: largest change {err:.5f} m: {'PASS' if p2 else 'FAIL'}",
            flush=True,
        )

        # 3. the tree alone, shifted further
        extra = np.array([0.03, 0.0, 0.0])
        write(tree, tp2 + extra, tq2)
        d2 = dist()
        sel = level == HANG_PRE_INSERT_LEVEL
        grown = float(d2[sel].mean() - d1[sel].mean())
        p3 = abs(grown - 0.03) < 0.003
        print(
            f"[pre-insert] 3. tree alone shifted 0.030 m: distance at the target level grew {grown:.4f} m: {'PASS' if p3 else 'FAIL'}",
            flush=True,
        )
        # 4. and 5. the staged value with the mug placed by hand on and beside the recorded insertion line
        env.reset()
        skip = ("minimal_height", "sensor_name", "threshold", "gate")
        value_params = {k: v for k, v in params.items() if k not in skip}
        pose = {st["level"]: np.array(st["object_pose"], dtype=np.float64) for st in starts}
        station = pose[HANG_PRE_INSERT_LEVEL]
        line = pose[0][:3] - station[:3]
        span = float(np.linalg.norm(line))
        line /= span
        ts = np.linspace(-0.04, span, n)
        write(obj, station[None, :3] + ts[:, None] * line[None], np.repeat(station[None, 3:], n, axis=0))
        v = hang.carry_insert_value(u, **value_params).cpu().numpy()
        steps = np.diff(v)
        p4 = bool((steps > 1e-3).all()) and v[0] < 1.0 and v[-1] > 1.9
        print(
            f"[pre-insert] 4. along the insertion line, {ts[0]:+.3f} to {ts[-1]:+.3f} m from the station: value"
            f" {v[0]:.3f} to {v[-1]:.3f}, smallest step {steps.min():+.4f} per {1000 * (ts[1] - ts[0]):.1f} mm:"
            f" {'PASS' if p4 else 'FAIL'}",
            flush=True,
        )
        side = np.cross(line, np.array([0.0, 0.0, 1.0]))
        side /= np.linalg.norm(side)
        offsets = np.array([0.0, 0.016, 0.030])
        across = station[None, :3] + 0.5 * span * line[None] + np.repeat(offsets, n // 3 + 1)[:n, None] * side[None]
        write(obj, across, np.repeat(station[None, 3:], n, axis=0))
        w = hang.carry_insert_value(u, **value_params).cpu().numpy()
        w = [float(w[np.repeat(offsets, n // 3 + 1)[:n] == o].mean()) for o in offsets]
        p5 = w[0] > w[1] > w[2] and w[0] > 1.0 and w[2] < 1.0
        print(
            f"[pre-insert] 5. halfway in, the loop 0, 16 and 30 mm off the line: value {w[0]:.3f}, {w[1]:.3f},"
            f" {w[2]:.3f}: {'PASS' if p5 else 'FAIL'}",
            flush=True,
        )
        # 6. the stages after the threading: with the hand opened on a threaded, clamped mug and the arm held still,
        # the income of the stage terms must not fall while the mug stays on the branch, and the hang must add to it
        env.reset()
        act[:] = 0.0
        act[:, g0:g1] = -1.0
        for _ in range(10):
            env.step(act)
        rm = u.reward_manager
        stage_terms = ("reach", "reach_coarse", "grasp", "lifted", "carry_insert", "released", "hung")
        cols = [rm.active_terms.index(name) for name in stage_terms]
        gate = u.reward_manager.get_term_cfg("hung").params
        hung_term = u.reward_manager.get_term_cfg("hung").func

        def on_branch():
            return hang.branch_through_handle(u, gate["branch_base_env"], gate["branch_axis_env"], gate["s_range"])

        def clamped():
            return std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5

        sel = on_branch() & clamped()
        if gate.get("require_entry"):
            progress = rm.get_term_cfg("progress").func
            eligible = sel.clone()
            leaked = torch.zeros_like(sel)
            act[:, g0:g1] = 1.0
            for _ in range(60):
                _, _, failed, timed_out, _ = env.step(act)
                eligible &= ~failed & ~timed_out & on_branch()
                leaked |= eligible & (progress.inserted | hung_term._succeeded | hung_term._holds)
            released = eligible & ~clamped()
            p6 = bool(released.any()) and not bool(leaked.any())
            print(f"[pre-insert] 6. seeded releases on branch {int(released.sum())}, credited {int(leaked.sum())}")
            # Positive control. Follow recorded arm positions from level 3 to level 0 using the
            # normal action manager. Leave the gripper open for more than the full hold window.
            states = {st["level"]: st for st in starts}
            u.event_manager.get_term_cfg("reset_held_start").params["trajectory"] = [states[3]]
            env.reset()
            arm = am.get_term("arm_action")
            targets = torch.tensor(
                [[states[i]["pose"][joint] for joint in arm._joint_names] for i in (3, 2, 1, 0)], device=dev
            )
            alive = ~on_branch()
            entered = torch.zeros_like(alive)
            for step in range(190):
                t = max(0.0, min(3.0, (step - 9) / 32))
                i = min(2, int(t))
                q = torch.lerp(targets[i], targets[i + 1], t - i)
                act[:, :g0] = (q - arm._offset) / arm._scale
                act[:, g0:g1] = -1.0 if step < 119 else 1.0
                _, _, failed, timed_out, _ = env.step(act)
                entered |= alive & progress.entered_now
                alive &= ~failed & ~timed_out
            stable = alive & hung_term._stable
            p7 = bool(stable.any()) and not bool((stable & ~entered).any())
            print(f"[pre-insert] 7. scripted entries {int(entered.sum())}/{n}, stable after release {int(stable.sum())}")
            passed = ok and p2 and p3 and p4 and p5 and p6 and p7
            print(f"[pre-insert] {'ALL PASS' if passed else 'FAILED'}", flush=True)
            env.close()
            return 0 if passed else 1
        before = rm._step_reward[:, cols].sum(dim=1).clone()
        low = torch.full((n,), float("inf"), device=dev)
        stayed = sel.clone()
        act[:, g0:g1] = 1.0
        for _ in range(60):
            env.step(act)
            income = rm._step_reward[:, cols].sum(dim=1)
            stayed &= on_branch()
            let_go = stayed & ~clamped()
            low = torch.where(let_go, torch.minimum(low, income), low)
        counted = stayed & torch.isfinite(low)
        hung_now = counted & hung_term._holds
        income = rm._step_reward[:, cols].sum(dim=1)
        worst = float((low - before)[counted].min()) if counted.any() else float("nan")
        gain = float((income - low)[hung_now].min()) if hung_now.any() else float("nan")
        p6 = int(counted.sum()) >= max(1, int(sel.sum()) // 2) and worst > -0.5 and hung_now.any() and gain > 30.0
        print(
            f"[pre-insert] 6. hand opened on {int(sel.sum())} threaded mugs, {int(counted.sum())} stayed on the branch:"
            f" income before {float(before[sel].median()):.1f}/s, lowest after letting go minus before {worst:+.1f}/s,"
            f" {int(hung_now.sum())} hang at the end with at least {gain:+.1f}/s more: {'PASS' if p6 else 'FAIL'}",
            flush=True,
        )
        print(f"[pre-insert] {'ALL PASS' if ok and p2 and p3 and p4 and p5 and p6 else 'FAILED'}", flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
