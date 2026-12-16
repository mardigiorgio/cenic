# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Where the bodies of a rig-standard task stand, in the arm's base frame: the layout to tape on the rig's table.

Boots the task with every placement randomization at zero and reads, for each body: its root pose from the
simulation, and the corners of its bounding box (aligned with the body's own axes) from the USD stage, both
expressed in the frame of the arm's base link (+x ahead of the arm, +y to its left, +z up). For the tree task it adds
the branch the mug goes on (base point and direction) and the direction of the mug's handle; for the board task
the goal of the board's pinch point. Checks hold the two sources to each other: the simulation's root must rest
where the stage authored the body, and the bodies that stand on the table must stand at the same height (within
``--tol``).

  ./isaaclab.sh -p scripts/probes/probe_rig_layout.py --task tree --out ../runlogs/rig_standard/eval/layout_tree.json physics=newton
"""

from __future__ import annotations

import argparse
import json
import math
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", choices=("board", "tree"), required=True)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--settle_s", type=float, default=1.0, help="seconds the bodies rest before they are read")
parser.add_argument("--tol", type=float, default=0.006, help="m: heights that must agree do so within this")
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

TASKS = {
    "board": ("IsaacContrib-BoardPick-Trossen-Distill-Play-v0", {"object": "cutting board", "rack": "dish rack"}),
    "tree": ("IsaacContrib-MugHang-Trossen-Std-Distill-Play-v0", {"object": "mug", "tree": "mug tree"}),
}


def main() -> int:
    import gymnasium as gym
    import torch

    from pxr import Usd, UsdGeom

    from isaaclab.sim.utils.stage import get_current_stage
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    task_id, names = TASKS[args_cli.task]
    env_cfg, _ = resolve_task_config(task_id, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = 2
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        # the arm at home, away from every body, and every body on its mark
        env_cfg.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        env_cfg.events.reset_held_start.params["fraction"] = 0.0
        zeroed = []
        for ev_name in dir(env_cfg.events):
            ev = getattr(env_cfg.events, ev_name, None)
            params = getattr(ev, "params", None)
            if not isinstance(params, dict) or getattr(ev, "mode", "") != "reset":
                continue
            for key in ("pose_range", "shift_m", "yaw_rad"):
                if key in params:
                    params[key] = {k: (0.0, 0.0) for k in params[key]} if isinstance(params[key], dict) else 0.0
                    zeroed.append(f"{ev_name}.{key}")
        print(f"[layout] placement ranges set to zero: {zeroed}", flush=True)
        env = gym.make(task_id, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        u.reset()
        am = u.action_manager
        arm = am.get_term("arm_action")
        robot = u.scene["robot"]
        act = torch.zeros(u.num_envs, am.total_action_dim, device=dev)
        terms = list(am.active_terms)
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        hold = (robot.data.joint_pos.torch[:, arm._joint_ids] - arm._offset) / arm._scale
        act[:, a0 : a0 + arm.action_dim] = hold
        for _ in range(int(round(args_cli.settle_s / u.step_dt))):
            u.step(act)

        # the arm's own base link, the frame the rig's driver reports the tool point in
        from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import BASE_LINK

        base_id = robot.body_names.index(BASE_LINK)
        base_p = robot.data.body_pos_w.torch[0, base_id]
        base_q = robot.data.body_quat_w.torch[0, base_id]

        def to_base(p_w: torch.Tensor) -> list[float]:
            return [round(float(v), 4) for v in quat_apply_inverse(base_q, p_w - base_p)]

        def dir_to_base(v_w: torch.Tensor) -> list[float]:
            return [round(float(v), 4) for v in quat_apply_inverse(base_q, v_w)]

        def yaw_deg(v_base: list[float]) -> float:
            return round(math.degrees(math.atan2(v_base[1], v_base[0])), 1)

        stage = get_current_stage()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

        def box_corners(prim_path: str) -> list[list[float]]:
            prim = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                raise RuntimeError(f"no prim at {prim_path}")
            bound = cache.ComputeWorldBound(prim)
            rng, mat = bound.GetRange(), bound.GetMatrix()
            out = []
            for i in range(8):
                c = mat.Transform(rng.GetCorner(i))
                out.append(to_base(torch.tensor([c[0], c[1], c[2]], device=dev, dtype=base_p.dtype)))
            return out

        report = {
            "task": task_id,
            "frame": f"the arm's base link ({BASE_LINK}): +x ahead of the arm, +y to its left, +z up",
            "arm_base_in_env": {
                "pos": [round(float(v), 4) for v in (base_p - u.scene.env_origins[0])],
                "x_axis": [round(float(v), 4) for v in quat_apply(base_q, torch.tensor([1.0, 0.0, 0.0], device=dev))],
            },
            "home_joint_pos": [round(float(v), 4) for v in robot.data.default_joint_pos.torch[0]],
            "bodies": {},
        }
        checks = []
        for key, label in names.items():
            body = u.scene[key]
            p_w, q_w = body.data.root_pos_w.torch[0], body.data.root_quat_w.torch[0]
            root = to_base(p_w)
            x_axis = dir_to_base(quat_apply(q_w, torch.tensor([1.0, 0.0, 0.0], device=dev)))
            path = body.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
            corners = box_corners(path)
            m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = m.ExtractTranslation()
            authored = to_base(torch.tensor([t[0], t[1], t[2]], device=dev, dtype=base_p.dtype))
            lo = [min(c[i] for c in corners) for i in range(3)]
            hi = [max(c[i] for c in corners) for i in range(3)]
            # the four corners of the box's footprint: the lower half of the corners by height
            foot = sorted(corners, key=lambda c: c[2])[:4]
            row = {
                "label": label,
                "root_pos": root,
                "body_x_axis_yaw_deg": yaw_deg(x_axis),
                "box_min": [round(v, 4) for v in lo],
                "box_max": [round(v, 4) for v in hi],
                "box_center_xy": [round(0.5 * (lo[0] + hi[0]), 4), round(0.5 * (lo[1] + hi[1]), 4)],
                "footprint_corners_xy": [[c[0], c[1]] for c in foot],
                "height": round(hi[2] - lo[2], 4),
            }
            report["bodies"][key] = row
            # the stage's box is where the body was authored; the simulation's root is where it rests after the reset
            same = (
                max(abs(authored[0] - root[0]), abs(authored[1] - root[1])) <= 0.003
                and abs(authored[2] - root[2]) <= args_cli.tol
            )
            checks.append(
                (
                    f"{label}: the simulation's root rests where the stage authored it",
                    same,
                    f"sim {root}, stage {authored}",
                )
            )
        lows = {key: report["bodies"][key]["box_min"][2] for key in names}
        if args_cli.task == "tree":
            # the mug and the tree stand on the same table top
            stands = abs(lows["object"] - lows["tree"]) <= args_cli.tol
            checks.append(("mug and tree stand at the same height", stands, f"lowest corners {lows}"))
        report["table_top_height"] = round(min(lows.values()), 4)

        if args_cli.task == "tree":
            from isaaclab_tasks.contrib.trossen_mug_tree.mdp import _LOOP_CENTER_B, branch_frame
            from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import _STD_GATE

            like = u.scene["object"].data.root_pos_w.torch
            b0, ax = branch_frame(u, _STD_GATE["branch_base_env"], _STD_GATE["branch_axis_env"], like)
            base_w = b0[0] + u.scene.env_origins[0]
            report["goal_branch"] = {
                "base_pos": to_base(base_w),
                "direction": dir_to_base(ax[0]),
                "direction_yaw_deg": yaw_deg(dir_to_base(ax[0])),
            }
            mug = u.scene["object"]
            loop_w = mug.data.root_pos_w.torch[0] + quat_apply(
                mug.data.root_quat_w.torch[0], torch.tensor(_LOOP_CENTER_B, device=dev, dtype=like.dtype)
            )
            loop = to_base(loop_w)
            root = report["bodies"]["object"]["root_pos"]
            report["mug_handle"] = {
                "loop_center_pos": loop,
                "direction_from_the_mug_axis_yaw_deg": yaw_deg([loop[0] - root[0], loop[1] - root[1]]),
            }
            # the handle's loop sits beside the mug's wall, inside the mug's bounding box
            box = report["bodies"]["object"]
            inside = all(box["box_min"][i] - 1e-3 <= loop[i] <= box["box_max"][i] + 1e-3 for i in range(3))
            checks.append(("mug: handle loop center inside the mug's bounding box", inside, f"loop {loop}"))
        else:
            from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import (
                BOARD_GOAL,
                BOARD_PINCH_POINT,
            )

            goal_w = torch.tensor(BOARD_GOAL, device=dev, dtype=base_p.dtype) + u.scene.env_origins[0]
            report["board_goal_of_the_pinch_point"] = to_base(goal_w)
            board = u.scene["object"]
            pinch_w = board.data.root_pos_w.torch[0] + quat_apply(
                board.data.root_quat_w.torch[0], torch.tensor(BOARD_PINCH_POINT, device=dev, dtype=base_p.dtype)
            )
            report["board_pinch_point_at_the_start"] = to_base(pinch_w)
            # the board stands in the rack: its footprint lies inside the rack's
            rk, bd = report["bodies"]["rack"], report["bodies"]["object"]
            inside = all(rk["box_min"][i] - 0.02 <= bd["box_center_xy"][i] <= rk["box_max"][i] + 0.02 for i in range(2))
            checks.append(
                ("board: its center stands within the rack's footprint", inside, f"board {bd['box_center_xy']}")
            )

        print(f"[layout] {json.dumps(report, indent=1)}", flush=True)
        ok = True
        for name, passed, detail in checks:
            ok &= bool(passed)
            print(f"[layout] {'PASS' if passed else 'FAIL'}  {name}  ({detail})", flush=True)
        report["checks"] = [{"name": c[0], "pass": bool(c[1]), "detail": c[2]} for c in checks]
        print(f"[layout] {'ALL PASS' if ok else 'FAILED'}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
