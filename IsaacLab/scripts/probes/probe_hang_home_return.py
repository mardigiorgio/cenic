# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The hang's return-home reward: where it pays, and whether a plain retreat home keeps the mug on the branch.

The rig-standard hang (IsaacContrib-MugHang-Trossen-Std-v0), every world from the recorded start with the handle on
the branch and the mug still in the hand. Three scripted phases: hold (the mug is held, no hang can stand), release
(the hand opens with the arm still, then the sweep the recorded release uses), retreat (the arm is commanded to its
authored home through the command limiter). Checked without computing the reward by hand:

* the two home terms are zero in every world and step where the hang has not latched or does not stand;
* they stay within [0, 1] (unweighted);
* in the worlds whose hang stands through the retreat, each term ends above where the retreat began, and the narrow
  term ends above ``1 - tanh(tol / std)`` for the reported final joint distance bound ``tol``;
* Metrics/hung_and_home counts exactly the worlds that end hung with the arm inside the home tolerance;
* the limit term (``beyond_limits``) is zero on every in-range command of the three phases, reads 1 rad^2 when one
  joint's target is sent 1 rad past its upper clip, and the target the arm receives stays at the clip.

Reported besides: how many worlds hang after the release, how many still hang with the arm home, how the others end.

    ./isaaclab.sh -p scripts/probes/probe_hang_home_return.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--hold_s", type=float, default=0.5)
parser.add_argument("--release_s", type=float, default=3.0)
parser.add_argument("--retreat_s", type=float, default=7.0)
parser.add_argument(
    "--sweep_rad", type=float, default=0.12, help="base-joint sweep away from the handle after the hand opens"
)
parser.add_argument(
    "--record_retreat_starts",
    type=str,
    default="",
    help="write start entries for the return home from one world whose hang stands at the end: its resting mug with the arm at home (level -1), at each of --retreat_marks seconds into the retreat, and at the release pose (the deepest level)",
)
parser.add_argument("--retreat_marks", type=float, nargs="+", default=[0.4, 0.8])
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import math

    import gymnasium as gym
    import torch

    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import _HANG_HELD_STARTS
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        env_cfg.events.reset_held_start.params["fraction"] = 1.0
        env_cfg.events.reset_held_start.params["trajectory"] = [st for st in _HANG_HELD_STARTS if st["level"] == 0]
        env_cfg.events.reset_held_start.params["skip_env_ids"] = ()
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        rm = u.reward_manager
        hung = rm.get_term_cfg("hung").func
        home_cfgs = {name: rm.get_term_cfg(name) for name in ("home_coarse", "home")}
        arm = u.action_manager.get_term("arm_action")
        robot = u.scene["robot"]
        q_home = robot.data.default_joint_pos.torch[:, arm._joint_ids].clone()
        dims = [u.action_manager.get_term(name).action_dim for name in u.action_manager.active_terms]
        i_arm = sum(dims[: list(u.action_manager.active_terms).index("arm_action")])
        i_grip = sum(dims[: list(u.action_manager.active_terms).index("gripper_action")])
        grip_term = u.action_manager.get_term("gripper_action")
        env.reset()
        closed = getattr(grip_term, "_closed", None)
        opening = robot.data.joint_pos.torch[:, grip_term._joint_ids].mean(dim=1)
        print(
            f"[home-return] recorded start: gripper latch closed in {int(closed.sum()) if closed is not None else -1}/{n} worlds,"
            f" carriage opening min {float(opening.min()):.4f} max {float(opening.max()):.4f} m, open goal {grip_term.cfg.binary_open:.4f} m",
            flush=True,
        )

        def joint_dist():
            return torch.linalg.vector_norm(robot.data.joint_pos.torch[:, arm._joint_ids] - q_home, dim=-1)

        def home_values():
            # the unweighted value of each home term on the step just taken
            out = {}
            for name, cfg in home_cfgs.items():
                idx = rm.active_terms.index(name)
                out[name] = rm._step_reward[:, idx] / cfg.weight
            return out

        def act(arm_target_abs: torch.Tensor, grip: float) -> torch.Tensor:
            a = torch.zeros(n, sum(dims), device=dev)
            a[:, i_arm : i_arm + arm.action_dim] = (arm_target_abs - arm._offset) / arm._scale
            a[:, i_grip : i_grip + grip_term.action_dim] = grip
            return a

        q_start = robot.data.joint_pos.torch[:, arm._joint_ids].clone()
        q_sweep = q_start.clone()
        q_sweep[:, 0] += args_cli.sweep_rad
        viol_zero = 0
        viol_range = 0
        beyond_viol = 0
        done_any = torch.zeros(n, dtype=torch.bool, device=dev)
        first = {}
        stands_all = torch.ones(n, dtype=torch.bool, device=dev)
        phases = (
            ("hold", args_cli.hold_s, lambda: act(q_start, -1.0)),
            ("release", args_cli.release_s / 2.0, lambda: act(q_start, 1.0)),
            ("sweep", args_cli.release_s / 2.0, lambda: act(q_sweep, 1.0)),
            ("retreat", args_cli.retreat_s, lambda: act(q_home, 1.0)),
        )
        summary = {}
        obj, tree = u.scene["object"], u.scene["tree"]
        mark_steps = {int(round(t / u.step_dt)) for t in args_cli.retreat_marks}
        snaps = []

        def snapshot():
            # the state a start entry needs, and whether the hang's condition holds in it
            snaps.append(
                {
                    "q": robot.data.joint_pos.torch.clone(),
                    "mug": torch.cat(
                        [obj.data.root_pos_w.torch - u.scene.env_origins, obj.data.root_quat_w.torch], dim=-1
                    ).clone(),
                    "holds": (hung._holds & ~done_any).clone(),
                    "to_home": joint_dist().clone(),
                }
            )

        for name, seconds, fn in phases:
            for k in range(int(round(seconds / u.step_dt))):
                with torch.inference_mode():
                    _, _, term, trunc, _ = env.step(fn())
                done_any |= term | trunc
                vals = home_values()
                gate = hung._succeeded & hung._holds
                beyond_viol += int((rm._step_reward[:, rm.active_terms.index("beyond_limits")].abs() > 1e-9).sum())
                for v in vals.values():
                    viol_zero += int(((v.abs() > 1e-9) & ~gate & ~done_any).sum())
                    viol_range += int((((v < -1e-6) | (v > 1.0 + 1e-6)) & ~done_any).sum())
                if name == "retreat" and (k + 1) in mark_steps:
                    snapshot()
                if name == "retreat":
                    if k == 0:
                        first = {kk: v.clone() for kk, v in vals.items()}
                        d_first = joint_dist().clone()
                        stands_all = gate.clone()
                    stands_all &= gate
            summary[name] = {
                "hang_latched": int((hung._succeeded & ~done_any).sum()),
                "hang_stands": int((hung._succeeded & hung._holds & ~done_any).sum()),
                "terminated": int(done_any.sum()),
            }
            print(f"[home-return] after {name}: {json.dumps(summary[name])}", flush=True)
            if name in ("sweep", "retreat"):
                snapshot()
        if args_cli.record_retreat_starts:
            # While the arm is still at the release pose the open hand props the mug; it swings to rest once the hand
            # has gone. The entries pair that resting mug with the arm's poses along the retreat, the nearest home
            # first: each is a mug hanging free with the open hand somewhere on the way home.
            stands = hung._succeeded & hung._holds & ~done_any
            cand = torch.nonzero(stands).flatten()
            mug_end = snaps[-1]["mug"]
            near = torch.linalg.vector_norm(mug_end[cand, :3] - mug_end[cand, :3].median(dim=0).values, dim=-1)
            w = int(cand[near.argmin()])
            entries = [
                {
                    "level": -(i + 1),
                    "pose": {k: float(sn["q"][w, robot.joint_names.index(k)]) for k in _HANG_HELD_STARTS[0]["pose"]},
                    "object_pose": [float(x) for x in mug_end[w]],
                }
                for i, sn in enumerate(reversed(snaps))
            ]
            with open(args_cli.record_retreat_starts, "w") as f:
                json.dump(entries, f, indent=1)
            tree_off = (
                tree.data.root_pos_w.torch[w] - u.scene.env_origins[w] - tree.data.default_root_state.torch[w, :3]
            )
            print(
                f"[home-return] recorded world {w} of {len(cand)} standing hangs: arm to home by level"
                f" {[round(float(sn['to_home'][w]), 3) for sn in reversed(snaps)]} rad, resting mug"
                f" {[round(float(x), 4) for x in mug_end[w, :3]]} ({float(near.min()):.4f} m from the median), it moved"
                f" {float(torch.linalg.vector_norm(mug_end[w, :3] - snaps[0]['mug'][w, :3])):.4f} m after the hand left,"
                f" tree {float(torch.linalg.vector_norm(tree_off)):.5f} m from its authored spot",
                flush=True,
            )
        vals = home_values()
        d_end = joint_dist()
        ok = stands_all & ~done_any
        # the limit term: zero on every in-range command above, and the known excess squared when one joint's target
        # is sent a known distance past its upper clip
        beyond_idx = rm.active_terms.index("beyond_limits")
        beyond_w = rm.get_term_cfg("beyond_limits").weight
        j_test = 2
        past = 1.0
        q_past = q_home.clone()
        q_past[:, j_test] = arm._clip[:, j_test, 1] + past
        with torch.inference_mode():
            env.step(act(q_past, 1.0))
        beyond_val = rm._step_reward[:, beyond_idx] / beyond_w
        target_now = robot.data.joint_pos_target.torch[:, arm._joint_ids][:, j_test]
        res = {"worlds": n, "phases": summary, "nonzero_outside_gate": viol_zero, "outside_unit_range": viol_range}
        res["beyond_limits"] = {
            "nonzero_on_in_range_commands": beyond_viol,
            "value_for_1_rad_past_min_max": [round(float(beyond_val.min()), 4), round(float(beyond_val.max()), 4)],
            "commanded_target_past_clip_max_rad": round(float((target_now - arm._clip[:, j_test, 1]).max()), 5),
        }
        res["hang_stood_through_retreat"] = int(ok.sum())
        if ok.any():
            tol = float(d_end[ok].max())
            res["joint_distance_to_home_rad"] = {
                "retreat_start_median": round(float(d_first[ok].median()), 3),
                "end_max": round(tol, 4),
            }
            for name, cfg in home_cfgs.items():
                std = cfg.params["std"]
                res[name] = {
                    "rose_in_worlds": int((vals[name][ok] > first[name][ok]).sum()),
                    "start_median": round(float(first[name][ok].median()), 4),
                    "end_min": round(float(vals[name][ok].min()), 4),
                    "floor_from_distance_bound": round(1.0 - math.tanh(tol / std), 4),
                }
            home_term = home_cfgs["home"].func
            res["metric_flag_matches"] = bool(
                (
                    home_term._home
                    == (hung._succeeded & hung._holds & (d_end < home_cfgs["home"].params.get("home_tol", 0.1)))
                ).all()
            )
            res["hung_and_home_worlds"] = int((home_term._home & ~done_any).sum())
        checks = [viol_zero == 0, viol_range == 0, bool(ok.any())]
        checks += [
            beyond_viol == 0,
            abs(res["beyond_limits"]["value_for_1_rad_past_min_max"][0] - past**2) < 1e-3,
            abs(res["beyond_limits"]["value_for_1_rad_past_min_max"][1] - past**2) < 1e-3,
            res["beyond_limits"]["commanded_target_past_clip_max_rad"] <= 1e-5,
        ]
        if ok.any():
            for name in home_cfgs:
                checks.append(res[name]["rose_in_worlds"] == int(ok.sum()))
                checks.append(res[name]["end_min"] >= res[name]["floor_from_distance_bound"] - 1e-4)
            checks.append(res["metric_flag_matches"])
        res["pass"] = all(checks)
        print(f"[home-return] RESULT {json.dumps(res)}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(res, f, indent=1)
        env.close()
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
