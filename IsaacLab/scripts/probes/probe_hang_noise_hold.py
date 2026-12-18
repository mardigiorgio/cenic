# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What the exploration noise alone does to a mug held still near the branch.

The rig-standard hang (IsaacContrib-MugHang-Trossen-Std-v0) reset to the held starts of ``--levels`` (the carry poses
before the branch; the task's start file). For each std in ``--noise_stds`` the env is reset and ``--hold_s`` of arm
action drawn anew every control step from N(0, std) is applied (zero mean, which commands the start pose; the gripper
commanded closed): the action a Gaussian policy samples when its mean asks the arm to stay where it is. Per std and
level, over the worlds still holding the mug at the end:

- how far the handle loop's centre strays from where it started [mm] and how fast it moves [m/s] (finite differences
  of its position over the control step);
- how far the arm joints stray [rad];
- in how many worlds the mug touched the tree, and how many dropped it.

Checks, none of which computes the expected wander:

- the instrument's zero: with std 0 the loop centre stays within ``--zero_tol_mm`` and below ``--zero_tol_speed``;
- the noise reaches the arm as the action term scales it: the std of each joint's raw target about the start pose is
  the noise std times that joint's action scale, within ``--target_tol``;
- more noise never moves the mug less: the median wander does not fall as the std rises.

    ./isaaclab.sh -p scripts/probes/probe_hang_noise_hold.py --solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=192)
parser.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5], help="held starts to hold at")
parser.add_argument("--noise_stds", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.15, 0.3])
parser.add_argument("--hold_s", type=float, default=3.0)
parser.add_argument("--zero_tol_mm", type=float, default=5.0)
parser.add_argument("--zero_tol_speed", type=float, default=0.02, help="[m/s] median speed of the loop at std 0")
parser.add_argument("--target_tol", type=float, default=0.1, help="relative tolerance on the raw target's std")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="")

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

    from isaaclab.utils.math import quat_apply

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_slide.mdp import _sensor_force_mag
    from isaaclab_tasks.contrib.trossen_mug_tree import standard_hang as hang
    from isaaclab_tasks.contrib.trossen_mug_tree.mdp import _LOOP_CENTER_B, branch_frame
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (
        _STD_GATE,
        HANG_APPROACH_SPEED_CAP,
        HANG_APPROACH_SPEED_FLOOR,
        HANG_APPROACH_TIME_S,
        HANG_HELD_STARTS_PATH,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with open(HANG_HELD_STARTS_PATH) as f:
        starts = [st for st in json.load(f) if st["level"] in args_cli.levels]
    assert sorted({st["level"] for st in starts}) == sorted(args_cli.levels), "a requested level is not in the file"
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum.grow_held = None
        env_cfg.events.reset_held_start.params["fraction"] = 1.0
        env_cfg.events.reset_held_start.params["trajectory"] = starts
        env_cfg.episode_length_s = 600.0
        # the tree at its end-of-schedule weight and no limit on it: a mug the noise knocks into it is counted, not cut
        mass_params = env_cfg.events.tree_mass.params
        mass_params["start_range"] = tuple(mass_params["end_range"])
        if env_cfg.terminations.tree_toppled is not None:
            env_cfg.terminations.tree_toppled.params.update(max_tilt=1.0e3, max_shift=1.0e3)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        torch.manual_seed(args_cli.seed)
        robot, obj, tree = u.scene["robot"], u.scene["object"], u.scene["tree"]
        origins = u.scene.env_origins
        am = u.action_manager
        arm_term = am.get_term("arm_action")
        arm_ids = robot.find_joints(list(arm_term._joint_names), preserve_order=True)[0]
        names = list(am.active_terms)
        dims = am.action_term_dim
        arm_cols = slice(sum(dims[: names.index("arm_action")]), sum(dims[: names.index("arm_action") + 1]))
        grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
        scale = torch.as_tensor(arm_term._scale, device=dev, dtype=torch.float32).reshape(-1, len(arm_ids))[0]
        start_p = torch.tensor([st["object_pose"][:3] for st in starts], device=dev)
        start_q = torch.tensor([[st["pose"][name] for name in arm_term._joint_names] for st in starts], device=dev)
        start_level = torch.tensor([st["level"] for st in starts], device=dev)
        loop_b = torch.tensor(_LOOP_CENTER_B, device=dev, dtype=torch.float32)
        steps = int(round(args_cli.hold_s / u.step_dt))

        def loop_centre() -> torch.Tensor:
            p = obj.data.root_pos_w.torch - origins
            return p + quat_apply(obj.data.root_quat_w.torch, loop_b.expand_as(p))

        def q_stats(x: torch.Tensor) -> list[float]:
            return [round(float(v), 4) for v in torch.quantile(x, torch.tensor([0.5, 0.9], device=x.device))]

        rows = []
        for sigma in args_cli.noise_stds:
            env.reset()
            obj_p = obj.data.root_pos_w.torch - origins
            q0 = robot.data.joint_pos.torch[:, arm_ids].clone()
            which = torch.cdist(torch.cat([obj_p, q0], dim=1), torch.cat([start_p, start_q], dim=1)).argmin(dim=1)
            level = start_level[which]
            p0 = loop_centre().clone()
            p_prev = p0.clone()
            tree_p0 = tree.data.root_pos_w.torch[:, :2].clone()
            died = torch.zeros(n, dtype=torch.bool, device=dev)
            wander = torch.zeros(n, device=dev)
            speed_sq = torch.zeros(n, device=dev)
            speed_peak = torch.zeros(n, device=dev)
            over_sum = torch.zeros(n, device=dev)
            b0, ax = branch_frame(u, _STD_GATE["branch_base_env"], _STD_GATE["branch_axis_env"], p0)
            along = ((p0 - b0) * ax).sum(dim=-1).clamp(*_STD_GATE["s_range"])
            branch_dist0 = torch.linalg.vector_norm(p0 - (b0 + along.unsqueeze(-1) * ax), dim=-1)
            joint_sq = torch.zeros(n, len(arm_ids), device=dev)
            target_sum = torch.zeros(n, len(arm_ids), device=dev)
            target_sq = torch.zeros(n, len(arm_ids), device=dev)
            tree_force_peak = torch.zeros(n, device=dev)
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, grip_cols] = -1.0
            for _ in range(steps):
                act[:, arm_cols] = sigma * torch.randn(n, arm_cols.stop - arm_cols.start, device=dev)
                _, _, term, trunc, _ = env.step(act)
                died |= term | trunc
                p = loop_centre()
                wander = torch.maximum(wander, torch.linalg.vector_norm(p - p0, dim=-1))
                v = torch.linalg.vector_norm(p - p_prev, dim=-1) / u.step_dt
                speed_sq += v.square()
                speed_peak = torch.maximum(speed_peak, v)
                # the loop's speed above what the approach-speed rule allows at its distance to the branch
                b0, ax = branch_frame(u, _STD_GATE["branch_base_env"], _STD_GATE["branch_axis_env"], p)
                over_sum += hang.approach_overspeed(
                    p_prev,
                    p,
                    b0,
                    ax,
                    _STD_GATE["s_range"],
                    HANG_APPROACH_SPEED_FLOOR,
                    HANG_APPROACH_TIME_S,
                    u.step_dt,
                    HANG_APPROACH_SPEED_CAP,
                )
                p_prev = p.clone()
                joint_sq += (robot.data.joint_pos.torch[:, arm_ids] - q0).square()
                # the target the action term derives from the raw action, about the pose the start commands
                target = arm_term.raw_actions * arm_term._scale
                target_sum += target
                target_sq += target.square()
                tree_force_peak = torch.maximum(tree_force_peak, _sensor_force_mag(u, "object_tree_contact"))
            held = (std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5) & ~died
            target_std = (target_sq / steps - (target_sum / steps).square()).clamp(min=0.0).sqrt().mean(dim=0)
            tree_slid = torch.linalg.vector_norm(tree.data.root_pos_w.torch[:, :2] - tree_p0, dim=-1)
            for lv in sorted(set(level.tolist())) + ["all"]:
                at = torch.ones(n, dtype=torch.bool, device=dev) if lv == "all" else level == lv
                m = at & held
                row = {
                    "noise_std": sigma,
                    "level": lv,
                    "worlds": int(at.sum()),
                    "still_held": int(m.sum()),
                    "terminated": int((at & died).sum()),
                    "touched_tree": int((at & (tree_force_peak > 1.0)).sum()),
                    "tree_slid_mm_p50_p90": [round(1e3 * x, 2) for x in q_stats(tree_slid[at])],
                }
                if m.any():
                    row.update(
                        {
                            "loop_wander_mm_p50_p90": [round(1e3 * x, 1) for x in q_stats(wander[m])],
                            "loop_speed_rms_m_s_p50_p90": q_stats((speed_sq[m] / steps).sqrt()),
                            "loop_speed_peak_m_s_p50_p90": q_stats(speed_peak[m]),
                            "loop_to_branch_at_start_m_p50_p90": q_stats(branch_dist0[m]),
                            "speed_above_the_approach_rule_m_s_mean_p50_p90": q_stats(over_sum[m] / steps),
                            "joint_rms_rad_median": [
                                round(float(x), 4) for x in (joint_sq[m] / steps).sqrt().median(dim=0).values
                            ],
                        }
                    )
                if lv == "all":
                    row["raw_target_std_rad"] = [round(float(x), 4) for x in target_std]
                    row["expected_target_std_rad"] = [round(float(x), 4) for x in sigma * scale]
                rows.append(row)
                print(f"[noise-hold] std {sigma}: L{lv}: {row}", flush=True)

        allrows = [r for r in rows if r["level"] == "all"]
        zero = next((r for r in allrows if r["noise_std"] == 0.0), None)
        checks = {}
        if zero is not None:
            checks["zero_std_holds_still"] = bool(
                zero["still_held"] == zero["worlds"]
                and zero["loop_wander_mm_p50_p90"][1] <= args_cli.zero_tol_mm
                and zero["loop_speed_rms_m_s_p50_p90"][0] <= args_cli.zero_tol_speed
            )
        checks["noise_reaches_the_arm_at_the_action_scale"] = all(
            abs(got - want) <= args_cli.target_tol * want + 1e-6
            for r in allrows
            for got, want in zip(r["raw_target_std_rad"], r["expected_target_std_rad"])
        )
        med = [r["loop_wander_mm_p50_p90"][0] for r in sorted(allrows, key=lambda r: r["noise_std"])]
        checks["more_noise_never_moves_the_mug_less"] = all(b >= a for a, b in zip(med, med[1:])) and med[-1] > med[0]
        out = {"step_dt": float(u.step_dt), "hold_s": args_cli.hold_s, "action_scale": scale.tolist(), "rows": rows}
        out["checks"] = checks
        out["pass"] = all(checks.values())
        print("[noise-hold] checks:", checks, "ALL PASS" if out["pass"] else "FAIL", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(out, f, indent=1)
        env.close()
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
