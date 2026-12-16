# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A limited move from home to the pre-grasp, with no policy: does it arrive, and what does it touch on the way.

A rig-standard task (``--task``) with every env starting at home, its arm targets anchored at the pre-grasp pose of the
task's start bank (``home_offset_pose``), the recorded-start event off. A zero arm action with the gripper commanded
open is then the command limiter carrying the arm to that pose (``--nominal_placement`` puts the object and the free
bodies at their authored spots, so the path is judged without the placement randomization; ``--path_q`` sends the arm
along joint-space lines through waypoints and then to the pre-grasp). Over ``--seconds``, per world: the largest displacement
of the task object from where it stood after the reset, the largest tilt and shift of each free body named in
``--bodies``, and at the end the arm's largest joint distance from the pre-grasp and the gripper's opening.

    ./isaaclab.sh -p scripts/probes/probe_anchor_transit.py --task IsaacContrib-MugHang-Trossen-Std-v0 --bodies tree --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--seconds", type=float, default=6.0)
parser.add_argument("--bodies", type=str, nargs="*", default=[], help="free bodies of the scene to watch")
parser.add_argument(
    "--alpha", type=float, default=None, help="start on the home-to-pre-grasp line at this fraction instead of at home"
)
parser.add_argument(
    "--nominal_placement", action="store_true", help="the object and the free bodies at their authored spots"
)
parser.add_argument(
    "--path_q",
    type=float,
    nargs="+",
    default=None,
    help="arm joints of the waypoints the move passes through, six per waypoint",
)
parser.add_argument(
    "--path_s",
    type=float,
    nargs="+",
    default=None,
    help="time of the joint-space line to each waypoint from the one before (the first from home)",
)
parser.add_argument(
    "--descend_s", type=float, default=1.5, help="time of the joint-space line from the last waypoint to the pre-grasp"
)
parser.add_argument(
    "--anchor_q",
    type=float,
    nargs=6,
    default=None,
    help="arm joints of the far end of the start line (the bank's anchor_pose) in place of home; the gripper joints keep the pre-grasp's opening",
)
parser.add_argument(
    "--gripper_open",
    type=float,
    default=None,
    help="the pre-grasp's carriage opening and the binary gripper's open goal [m per carriage]",
)
parser.add_argument(
    "--pregrasp_q", type=float, nargs=6, default=None, help="arm joints of the pre-grasp in place of the task's"
)
parser.add_argument(
    "--hold_start",
    action="store_true",
    help="command each arm to stay at its start pose instead of moving to the pre-grasp: is the start state itself free of contact",
)
parser.add_argument(
    "--no_track",
    action="store_true",
    help="the arm's start does not follow the object's randomized placement (a move that does not know where the object stands)",
)
parser.add_argument(
    "--nominal_shift",
    type=float,
    nargs=2,
    default=None,
    help="with tracking: the arm is placed as if the object stood this far [m, env x y] from where it does",
)
parser.add_argument(
    "--object_range",
    type=float,
    default=None,
    help="the object's placement randomized over +- this far in x and y [m] in place of the task's range",
)
parser.add_argument(
    "--per_env_out",
    type=str,
    default="",
    help="write per-world results here: the object's offset from the spot the arm expects, how far it moved and tilted, the pad forces",
)
parser.add_argument(
    "--offset_at_target",
    action="store_true",
    help="arm targets anchored at each env's own pre-grasp (the bank's offset_at_target) instead of the nominal one",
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

    from isaaclab.utils.math import quat_apply

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.episode_length_s = 600.0
        bank = env_cfg.events.reset_arm_grasp_bank
        if args_cli.pregrasp_q is not None:
            bank.params["pose"] = dict(bank.params["pose"])
            bank.params["pose"].update({f"follower_left_joint_{i}": q for i, q in enumerate(args_cli.pregrasp_q)})
        bank.params["home_offset_pose"] = dict(bank.params["pose"])
        bank.params["offset_pose"] = dict(bank.params["pose"])
        if args_cli.offset_at_target:
            bank.params["offset_pose"] = None
            bank.params["offset_at_target"] = True
        if args_cli.anchor_q is not None:
            arm_names = [f"follower_left_joint_{i}" for i in range(6)]
            far = dict(bank.params["pose"])
            far.update(dict(zip(arm_names, args_cli.anchor_q)))
            bank.params["anchor_pose"] = far
        if args_cli.gripper_open is not None:
            for name in list(bank.params["pose"]):
                if "carriage" in name:
                    bank.params["pose"][name] = args_cli.gripper_open
                    if bank.params.get("anchor_pose"):
                        bank.params["anchor_pose"][name] = args_cli.gripper_open
            if getattr(env_cfg.actions.gripper_action, "binary", False):
                env_cfg.actions.gripper_action.binary_open = args_cli.gripper_open
        nominal_xy = tuple(bank.params.get("nominal_object_pos") or (0.0, 0.0))
        if args_cli.nominal_shift is not None:
            bank.params["nominal_object_pos"] = (
                nominal_xy[0] - args_cli.nominal_shift[0],
                nominal_xy[1] - args_cli.nominal_shift[1],
            )
        if args_cli.no_track:
            bank.params["track_object_xy"] = None
        bank.params["bank_fraction"] = 0.0
        if args_cli.alpha is not None:
            bank.params["bank_fraction"] = 1.0
            bank.params["alpha_min"] = args_cli.alpha
            bank.params["alpha_max"] = args_cli.alpha
        if getattr(env_cfg.events, "reset_held_start", None) is not None:
            env_cfg.events.reset_held_start.params["fraction"] = 0.0
        if args_cli.nominal_placement:
            for name in ("reset_object_position", "reset_tree_pose"):
                term = getattr(env_cfg.events, name, None)
                if term is not None and "pose_range" in term.params:
                    term.params["pose_range"] = {k: (0.0, 0.0) for k in term.params["pose_range"]}
        if args_cli.object_range is not None:
            rng = dict(env_cfg.events.reset_object_position.params["pose_range"])
            rng["x"] = (-args_cli.object_range, args_cli.object_range)
            rng["y"] = (-args_cli.object_range, args_cli.object_range)
            env_cfg.events.reset_object_position.params["pose_range"] = rng
            print(f"[anchor-transit] object placement range {rng}", flush=True)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        robot, obj = u.scene["robot"], u.scene["object"]
        origins = u.scene.env_origins
        am = u.action_manager
        arm, grip = am.get_term("arm_action"), am.get_term("gripper_action")
        names = list(am.active_terms)
        dims = am.action_term_dim
        g0 = sum(dims[: names.index("gripper_action")])
        g1 = g0 + dims[names.index("gripper_action")]
        ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
        env.reset()
        p0 = (obj.data.root_pos_w.torch - origins).clone()
        moved = torch.zeros(n, device=dev)
        tilted = torch.zeros(n, device=dev)
        q_start = robot.data.joint_pos.torch[:, arm._joint_ids].clone()
        start_to_anchor = (q_start - arm._offset).abs().max(dim=1).values
        watch = {b: {"tilt": torch.zeros(n, device=dev), "shift": torch.zeros(n, device=dev)} for b in args_cli.bodies}
        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, g0:g1] = 2.0
        died = torch.zeros(n, dtype=torch.bool, device=dev)
        knots, times = None, None
        if args_cli.path_q is not None:
            pts = torch.tensor(args_cli.path_q, device=dev, dtype=torch.float32).reshape(-1, 6)
            assert args_cli.path_s is not None and len(args_cli.path_s) == pts.shape[0], "one time per waypoint"
            start = robot.data.joint_pos.torch[:, arm._joint_ids].clone()
            knots = [start] + [pts[i].expand(n, 6) for i in range(pts.shape[0])] + [arm._offset.clone()]
            times = [0.0]
            for t in list(args_cli.path_s) + [args_cli.descend_s]:
                times.append(times[-1] + t)
            a0 = sum(dims[: names.index("arm_action")])
            a1 = a0 + dims[names.index("arm_action")]
        if args_cli.hold_start:
            h0 = sum(dims[: names.index("arm_action")])
            h1 = h0 + dims[names.index("arm_action")]
            act[:, h0:h1] = (q_start - arm._offset) / arm._scale
        for step in range(int(round(args_cli.seconds / u.step_dt))):
            if knots is not None:
                # joint-space lines through the waypoints to the anchor, then the anchor itself
                t = (step + 1) * float(u.step_dt)
                seg = max(0, min(len(times) - 2, sum(t > tk for tk in times[1:])))
                frac = min(1.0, max(0.0, (t - times[seg]) / max(times[seg + 1] - times[seg], 1e-6)))
                target = knots[seg] + (knots[seg + 1] - knots[seg]) * frac
                act[:, a0:a1] = (target - arm._offset) / arm._scale
            _, _, term, trunc, _ = env.step(act)
            died |= term | trunc
            moved = torch.maximum(moved, torch.linalg.vector_norm(obj.data.root_pos_w.torch - origins - p0, dim=-1))
            tilted = torch.maximum(
                tilted, torch.acos(quat_apply(obj.data.root_quat_w.torch, ez)[:, 2].clamp(-1.0, 1.0))
            )
            for b, w in watch.items():
                body = u.scene[b]
                up = quat_apply(body.data.root_quat_w.torch, ez)
                w["tilt"] = torch.maximum(w["tilt"], torch.acos(up[:, 2].clamp(-1.0, 1.0)))
                rp = body.data.root_pos_w.torch - origins
                w["shift"] = torch.maximum(
                    w["shift"], torch.linalg.vector_norm(rp[:, :2] - body.data.default_root_state.torch[:, :2], dim=-1)
                )
        q = robot.data.joint_pos.torch[:, arm._joint_ids]
        qg = robot.data.joint_pos.torch[:, grip._joint_ids]
        pad_names, pad_share, pad_force = [], [], []
        sensor = u.scene.sensors.get("pad_object_contact") if hasattr(u.scene, "sensors") else None
        if sensor is not None:
            from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags  # noqa: PLC0415

            f = _pad_force_mags(u, "pad_object_contact")
            pad_names = list(getattr(sensor, "body_names", [])) or [f"pad_{i}" for i in range(f.shape[1])]
            pad_share = [round(float((f[:, i] > 0.01).float().mean()), 3) for i in range(f.shape[1])]
            pad_force = [round(float(f[:, i].median()), 3) for i in range(f.shape[1])]
        qs = lambda v: [
            round(float(x), 4) for x in torch.quantile(v.float(), torch.tensor([0.5, 0.9, 1.0], device=dev))
        ]  # noqa: E731
        out = {
            "task": args_cli.task,
            "terminated_worlds": int(died.sum()),
            "arm_to_pregrasp_rad_median_p90_max": qs((q - arm._offset).abs().max(dim=1).values),
            "gripper_opening_m_median_p90_max": qs(qg.mean(dim=1)),
            "object_moved_m_median_p90_max": qs(moved),
            "object_tilt_rad_median_p90_max": qs(tilted),
            "pads": pad_names,
            "pad_touching_share_at_the_end": pad_share,
            "pad_force_n_median_at_the_end": pad_force,
            "start_to_pregrasp_rad_median_p90_max": qs(start_to_anchor),
        }
        for b, w in watch.items():
            out[f"{b}_tilt_rad_median_p90_max"] = qs(w["tilt"])
            out[f"{b}_shift_m_median_p90_max"] = qs(w["shift"])
        print("[anchor-transit]", json.dumps(out), flush=True)
        if args_cli.per_env_out:
            expected = torch.tensor(nominal_xy, device=dev)
            shift = torch.tensor(args_cli.nominal_shift or (0.0, 0.0), device=dev)
            # where the object stood relative to the spot the arm's start pose was made for
            rel = (p0[:, :2] - expected) if args_cli.no_track else shift.expand(n, 2)
            per_env = {
                "object_offset_from_expected_xy_m": rel.tolist(),
                "object_yaw_rad": (
                    2.0 * torch.atan2(obj.data.root_quat_w.torch[:, 2], obj.data.root_quat_w.torch[:, 3])
                ).tolist(),
                "object_moved_m": moved.tolist(),
                "object_tilt_rad": tilted.tolist(),
                "pad_force_n": (f.tolist() if sensor is not None else []),
                "pads": pad_names,
            }
            with open(args_cli.per_env_out, "w") as fh:
                json.dump(per_env, fh)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
