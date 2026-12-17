# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How a trained board-pick policy moves the board: straight up, or tilted about the pinch.

The board pick (IsaacContrib-BoardPick-Trossen-v0) with the PPO mean action by default, observation noise off,
every world from the pre-grasp start (``--bank 1``), from home (``--bank 0``) or from one level of the held-start file
(``--held_level``). At ``--times`` seconds of the first
episode, per world: the board root's rise above its spawn height, the board's in-plane tilt (rotation about its
thickness axis, the free axis of a two-pad pinch), the TCP's position along the board's length in the board frame (0 =
above the centre of mass), whether both pads clamp, the rack's tilt and horizontal shift, the board pinch point's offset
from the goal, the arm's distance from the pose a zero action commands, and the size of the policy's last action. At
the end: how many worlds latched the task's success and when, and how many ended early by each termination, with how
many of those had already succeeded. Printed as medians and
quantiles over the worlds whose first episode is still running; the count that ended early is reported.
The success_at_end count requires a live first episode with the board clamped at the goal for the final 30
policy steps. The slow profile requires both pad footprints to be on the board with force on each side.
It includes a final measurement one step before timeout by default.

A root rise with no tilt is a lift; a root rise equal to (pinch height above the root) x (1 - cos tilt) is a rotation
about the pinch with no lift.

    ./isaaclab.sh -p scripts/probes/probe_board_policy_extract.py --checkpoint <model.pt> --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from pose_feed import add_pose_feed_args, pose_feed_from_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-BoardPick-Trossen-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--checkpoint", type=str, default="")
parser.add_argument(
    "--runtime_bundle",
    type=str,
    default=None,
    help="an exported rig bundle (export_vision_student.py --rig_standard): the rig runtime acts, one per world, fed the joint positions only; the handover is the bundle's, and every step the runtime's raw action is held to this probe's own (the handover's zero action, then the checkpoint policy on the sim's observations)",
)
parser.add_argument(
    "--policy",
    choices=("own", "teacher"),
    default="own",
    help="with a distillation task: own = the student the checkpoint holds, teacher = the teacher tower (a teacher's checkpoint loads into it), acting in the student's world",
)
parser.add_argument(
    "--zero_policy", action="store_true", help="zero arm action and an open gripper instead of a checkpoint"
)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--stochastic", action="store_true", help="sample the PPO teacher's exploration distribution")
parser.add_argument("--bank", type=float, default=1.0, help="share of worlds starting at the pre-grasp")
parser.add_argument(
    "--times", type=float, nargs="+", help="measurement times in seconds including handover (overrides all defaults)"
)
parser.add_argument(
    "--held_level", type=int, nargs="+", default=None, help="worlds start from these levels of the held-start file"
)
parser.add_argument(
    "--home_anchor_pregrasp",
    action="store_true",
    help="home starts take the pre-grasp pose as their action anchor: a zero action then carries the arm there",
)
parser.add_argument(
    "--handover_s",
    type=float,
    default=0.0,
    help="for this long the arm gets a zero action and an open gripper (a limited move to its action anchor), then the checkpoint's policy takes over",
)
parser.add_argument(
    "--rack_shift_m",
    type=float,
    default=None,
    help="override the task's rack placement error: up to this far off the mark along each table axis [m] (0 with --rack_yaw_rad 0: on the mark)",
)
parser.add_argument(
    "--rack_yaw_rad", type=float, default=None, help="override the task's rack placement turn about the vertical [rad]"
)
parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="the env's seed (default: the task's own); another seed draws the placements, the plant and the noise anew",
)
parser.add_argument(
    "--placement_scale",
    type=float,
    default=None,
    help="the placement errors of the bodies (object, tree, rack: shifts and turns) as this fraction of the task's own ranges; 0: all on their marks",
)
parser.add_argument(
    "--teacher_labels",
    action="store_true",
    help="with --policy teacher: the env is stepped with the student's targets the task makes of the teacher's actions (the cfg's teacher_adapter)",
)
parser.add_argument("--out", type=str, default="")
add_pose_feed_args(parser)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import time

    import gymnasium as gym
    import numpy as np
    import torch

    bundle_spec = None
    if args_cli.runtime_bundle:
        # the evaluation follows the bundle's handover: a limited move to the action anchor with the gripper open
        with open(os.path.join(args_cli.runtime_bundle, "spec.json")) as f:
            bundle_spec = json.load(f)
        ho = bundle_spec.get("handover") or {}
        if ho.get("waypoints_arm_q") or ho.get("fresh") or float(ho.get("gripper_raw", 2.0)) != 2.0:
            raise SystemExit("this probe's handover is a zero arm action with the gripper's raw action 2.0, not fresh")
        args_cli.handover_s = float(ho.get("seconds", 0.0))
    import warp as wp
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags
    from isaaclab_tasks.contrib.trossen_plate_rack.mdp import board_pad_geometry, board_pad_grip
    from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import (
        BOARD_EXTRACTED_RISE,
        BOARD_GOAL,
        BOARD_HELD_STARTS_PATH,
        BOARD_PINCH_POINT,
        BOARD_SIZE,
        BOARD_SPAWN,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    if args_cli.stochastic and (args_cli.runtime_bundle or args_cli.zero_policy or args_cli.policy == "teacher"):
        parser.error("--stochastic is for PPO checkpoints only")
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    if args_cli.stochastic and agent_cfg.class_name == "DistillationRunner":
        parser.error("--stochastic requires a PPO checkpoint")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        if bundle_spec is not None:
            # the runtime reads the joints as they are; the sim's student must too for the two to be compared
            env_cfg.observations.student.enable_corruption = False
        env_cfg.curriculum = None
        bank = env_cfg.events.reset_arm_grasp_bank
        bank.params["bank_fraction"] = args_cli.bank
        bank.params["alpha_min"] = 1.0
        if args_cli.home_anchor_pregrasp:
            bank.params["home_offset_pose"] = dict(bank.params["pose"])
        if getattr(env_cfg.events, "reset_held_start", None) is not None:
            env_cfg.events.reset_held_start.params["fraction"] = 0.0
            if args_cli.held_level is not None:
                with open(BOARD_HELD_STARTS_PATH) as f:
                    level = [st for st in json.load(f) if st["level"] in args_cli.held_level]
                env_cfg.events.reset_held_start.params["fraction"] = 1.0
                env_cfg.events.reset_held_start.params["trajectory"] = level
        place = env_cfg.events.reset_rack_placement.params
        if args_cli.rack_shift_m is not None:
            place["shift_m"] = args_cli.rack_shift_m
        if args_cli.rack_yaw_rad is not None:
            place["yaw_rad"] = args_cli.rack_yaw_rad
        # the bodies' placement errors as a fraction of the task's own ranges; without the option, the fraction the
        # task's cfg runs under
        from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import placement_fraction  # noqa: PLC0415

        placement_frac, scaled = placement_fraction(env_cfg, args_cli.placement_scale)
        print(f"[board-extract] placement errors at {placement_frac} of the task's own; rescaled: {scaled}", flush=True)
        if args_cli.seed is not None:
            env_cfg.seed = args_cli.seed
        braked = bool(getattr(env_cfg.actions.arm_action, "cmd_brake", False))
        from isaaclab_tasks.utils.rig_motion import check_training_motion

        if not args_cli.zero_policy:
            check_training_motion(env_cfg, args_cli.checkpoint)
        if braked and args_cli.runtime_bundle:
            torch.backends.cuda.matmul.allow_tf32 = False
            for action in (env_cfg.actions.arm_action, env_cfg.actions.gripper_action):
                action.goal_time_periods = (3.0, 3.0)
        slow = os.environ.get("S2R_RIG_PROFILE") == "slow"
        if slow and args_cli.handover_s > 0.0:
            # Leave the full training horizon for the policy after the approach from home.
            env_cfg.episode_length_s += args_cli.handover_s
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        env_w = RslRlVecEnvWrapper(env)
        teacher_adapter = None
        feed = None
        if args_cli.zero_policy:
            am0 = u.action_manager
            names0 = list(am0.active_terms)
            g0 = sum(am0.action_term_dim[: names0.index("gripper_action")])
            g1 = g0 + am0.action_term_dim[names0.index("gripper_action")]

            def policy(_obs):
                act = torch.zeros(n, am0.total_action_dim, device=dev)
                act[:, g0:g1] = 2.0
                return act

        else:
            # a distilled student loads through its own runner; its inference policy reads the student group
            distilled = agent_cfg.class_name == "DistillationRunner"
            if distilled:
                from rsl_rl.runners import DistillationRunner  # noqa: PLC0415
            runner_cls = DistillationRunner if distilled else OnPolicyRunner
            runner = runner_cls(env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=dev)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=dev)
            if args_cli.policy == "teacher":
                assert distilled, "--policy teacher takes a distillation task"
                policy = runner.alg.teacher
                if args_cli.teacher_labels:
                    teacher_tower, teacher_adapter = policy, u.cfg.teacher_adapter(u)

                    def policy(o, **kw):
                        return teacher_adapter(teacher_tower, o)

            print(
                f"[board-extract] acting: {'the teacher tower' if args_cli.policy == 'teacher' else 'the checkpoint policy'} of a {runner_cls.__name__}",
                flush=True,
            )
            feed = pose_feed_from_args(args_cli, u)
            if feed is not None:
                policy = feed.wrap(policy)
        obj, rack = u.scene["object"], u.scene["rack"]
        origins = u.scene.env_origins
        ex = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
        ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)

        def measure() -> dict:
            p = obj.data.root_pos_w.torch - origins
            q = obj.data.root_quat_w.torch
            length_w = quat_apply(q, ex)
            tcp = u.scene["ee_frame"].data.target_pos_w.torch[..., 0, :]
            local = quat_apply_inverse(q, tcp - obj.data.root_pos_w.torch)
            rp = rack.data.root_pos_w.torch - origins
            r0 = rack.data.default_root_state.torch[:, :3]
            rack_up = quat_apply(rack.data.root_quat_w.torch, ez)
            arm = u.action_manager.get_term("arm_action")
            grip = u.action_manager.get_term("gripper_action")
            q_arm = u.scene["robot"].data.joint_pos.torch[:, arm._joint_ids]
            # the goal is measured at the board's pinch point, as the task's success is
            pinch = p + quat_apply(q, torch.tensor(BOARD_PINCH_POINT, device=dev).expand(n, 3))
            clearance, depth, skew, gap, _ = board_pad_geometry(u, BOARD_SIZE)
            return {
                "pad_edge_clearance_mm": 1000 * clearance,
                "pad_center_depth_mm": 1000 * depth,
                "pad_face_skew_mm": 1000 * skew,
                "pad_face_gap_mm": 1000 * gap,
                "weaker_pad_force_N": _pad_force_mags(u, "pad_object_contact").amin(dim=1),
                "board_moved_m": torch.linalg.vector_norm(p - torch.tensor(BOARD_SPAWN, device=dev), dim=-1),
                "goal_distance_m": torch.linalg.vector_norm(pinch - torch.tensor(BOARD_GOAL, device=dev), dim=-1),
                "goal_offset_x_m": pinch[:, 0] - BOARD_GOAL[0],
                "goal_offset_y_m": pinch[:, 1] - BOARD_GOAL[1],
                "goal_offset_z_m": pinch[:, 2] - BOARD_GOAL[2],
                # how far the arm sits from the pose a zero action commands, and what the last action asked for
                "arm_from_anchor_max_rad": (q_arm - arm._offset).abs().max(dim=1).values,
                "arm_action_abs_max": arm.raw_actions.abs().max(dim=1).values,
                "gripper_action_mean": grip.raw_actions.mean(dim=1),
                "rise_m": p[:, 2] - BOARD_SPAWN[2],
                # the board's length axis is horizontal when it stands straight in the slot
                "tilt_rad": torch.asin(length_w[:, 2].clamp(-1.0, 1.0)).abs(),
                "tcp_along_length_m": local[:, 0],
                "tcp_above_root_m": local[:, 2],
                "held": std.object_held(u, "pad_object_contact", 0.01, "clamp"),
                "rack_tilt_rad": torch.acos(rack_up[:, 2].clamp(-1.0, 1.0)),
                "rack_shift_m": torch.linalg.vector_norm(rp[:, :2] - r0[:, :2], dim=-1),
                "rack_rise_m": rp[:, 2] - r0[:, 2],
                "rack_from_placed_m": torch.linalg.vector_norm(rp[:, :2] - placed, dim=-1),
            }

        # where this episode placed the rack, and the board in it, against the authored spot
        r_def, b_def = rack.data.default_root_state.torch, obj.data.default_root_state.torch
        rp0, rq0 = rack.data.root_pos_w.torch.clone() - origins, rack.data.root_quat_w.torch.clone()
        bp0 = obj.data.root_pos_w.torch.clone() - origins
        placed = rp0[:, :2].clone()
        dxy = placed - r_def[:, :2]
        heading = quat_apply(rq0, ex)
        heading_def = quat_apply(r_def[:, 3:7], ex)
        turn = torch.atan2(heading[:, 1], heading[:, 0]) - torch.atan2(heading_def[:, 1], heading_def[:, 0])
        turn = torch.atan2(torch.sin(turn), torch.cos(turn))
        # the board's seat: its position in the rack's frame, against the authored one
        seat = quat_apply_inverse(rq0, bp0 - rp0)
        seat_def = quat_apply_inverse(r_def[:, 3:7], b_def[:, :3] - r_def[:, :3])
        limit_p0 = u.termination_manager.get_term_cfg("rack_toppled").func._p0 - origins[:, :2]
        report_place = {
            "fraction_of_the_tasks_own": placement_frac,
            "shift_m": place["shift_m"],
            "yaw_rad": place["yaw_rad"],
            "rack_offset_x_m_min_max": [round(float(dxy[:, 0].min()), 4), round(float(dxy[:, 0].max()), 4)],
            "rack_offset_y_m_min_max": [round(float(dxy[:, 1].min()), 4), round(float(dxy[:, 1].max()), 4)],
            "rack_turn_rad_min_max": [round(float(turn.min()), 4), round(float(turn.max()), 4)],
            "rack_height_change_m_max": float((rp0[:, 2] - r_def[:, 2]).abs().max()),
            "board_seat_error_m_max": float(torch.linalg.vector_norm(seat - seat_def, dim=-1).max()),
            "topple_limit_reference_error_m_max": float(torch.linalg.vector_norm(limit_p0 - placed, dim=-1).max()),
        }
        print(f"[board-extract] placement at the reset: {json.dumps(report_place)}", flush=True)
        # the rack's path, integrated from its positions, against what the push charge billed
        rm = u.reward_manager
        push_idx = rm.active_terms.index("rack_push")
        push_weight = rm.get_term_cfg("rack_push").weight
        billed = torch.zeros(n, device=dev)
        path_lin = torch.zeros(n, device=dev)
        path_ang = torch.zeros(n, device=dev)
        prev_p, prev_q = rack.data.root_pos_w.torch.clone(), rack.data.root_quat_w.torch.clone()
        # the same split by its two parts, read from the rack's velocities, and what was billed before the arm
        # reached the board (the handover, when nothing touches the rack)
        vel_lin = torch.zeros(n, device=dev)
        vel_ang = torch.zeros(n, device=dev)
        billed_handover = torch.zeros(n, device=dev)
        runtimes, rt_worst = None, {"handover": 0.0, "policy": 0.0}
        if bundle_spec is not None:
            # the module the rig runs: the bundle's own copy, as the rig's script loads it
            import importlib.util  # noqa: PLC0415

            rt_path = os.path.join(args_cli.runtime_bundle, "vision_student_runtime.py")
            if not os.path.exists(rt_path):
                raise SystemExit(f"{args_cli.runtime_bundle} holds no vision_student_runtime.py")
            rt_module_spec = importlib.util.spec_from_file_location("bundle_vision_student_runtime", rt_path)
            rt_module = importlib.util.module_from_spec(rt_module_spec)
            rt_module_spec.loader.exec_module(rt_module)
            VisionStudentRuntime = rt_module.VisionStudentRuntime

            rt_kwargs = {"profiled": True} if braked else {}
            runtimes = [VisionStudentRuntime(args_cli.runtime_bundle, device="cpu", **rt_kwargs) for _ in range(n)]
            rt_joint_ids = [u.scene["robot"].joint_names.index(name) for name in bundle_spec["joints"]["names"]]
            rt_zero_vel = [0.0] * len(rt_joint_ids)
        obs = env_w.get_observations()
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        # the level each world started from: the recorded start nearest in board position and gripper opening
        group = torch.zeros(n, dtype=torch.long, device=dev)
        if args_cli.held_level is not None:
            grip0 = (
                u.scene["robot"]
                .data.joint_pos.torch[:, u.action_manager.get_term("gripper_action")._joint_ids]
                .mean(dim=1)
            )
            key = torch.cat([obj.data.root_pos_w.torch - origins, grip0.unsqueeze(1)], dim=1)
            ref = torch.tensor(
                [
                    st["object_pose"][:3] + [sum(v for k, v in st["pose"].items() if "carriage" in k) / 2.0]
                    for st in level
                ],
                device=dev,
            )
            group = torch.tensor([st["level"] for st in level], device=dev)[torch.cdist(key, ref).argmin(dim=1)]
        times = args_cli.times if args_cli.times is not None else [1.0, 2.0, 3.0, 5.0, 7.0, 9.5]
        marks = {int(round(t / u.step_dt)): t for t in times}
        if slow and args_cli.times is None:
            # A timeout would replace the final state with a new episode.
            last_step = u.max_episode_length - 1
            marks = {k: t for k, t in marks.items() if k < last_step}
            marks[last_step] = round(last_step * float(u.step_dt), 6)
        steps = max(marks)
        if steps < 1:
            parser.error("--times must include at least one policy step")
        report = {"checkpoint": args_cli.checkpoint, "bank": args_cli.bank, "num_envs": n, "times": {}}
        arm_term = u.action_manager.get_term("arm_action")
        report["physics"] = {
            "solver": args_cli.solver,
            "physics_dt_s": round(float(u.physics_dt), 6),
            "substeps_per_control_step": int(u.cfg.decimation),
            "command_delay_substeps": int(arm_term._delay_substeps),
            "command_delay_s": round(int(arm_term._delay_substeps) * float(u.physics_dt), 5),
            "command_delay_range_substeps": None
            if getattr(arm_term, "_delay_env", None) is None
            else [int(arm_term._delay_lo), int(arm_term._delay_hi)],
            "limiter_acc_from_motion": bool(getattr(arm_term.cfg, "cmd_acc_from_motion", False)),
        }
        print(f"[board-extract] physics: {json.dumps(report['physics'])}", flush=True)
        # the command delay each world's first episode runs under, when the task draws one per episode
        delay0 = None if getattr(arm_term, "_delay_env", None) is None else arm_term._delay_env.squeeze(1).clone()
        object_pose = u.command_manager.get_term("object_pose")
        success = object_pose._succeeded
        ever_success = torch.zeros(n, dtype=torch.bool, device=dev)
        clamped = torch.zeros_like(alive)
        full_pad = torch.zeros_like(alive)
        extracted = torch.zeros_like(alive)
        reached = torch.zeros_like(alive)
        closest = torch.full((n,), float("inf"), device=dev)
        # how each world's first episode ended before the last mark, and whether it had already latched a success
        tm = u.termination_manager
        causes = [name for name in tm.active_terms if name != "time_out"]
        ended_by = {name: torch.zeros(n, dtype=torch.bool, device=dev) for name in causes}
        success_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        handover = int(round(args_cli.handover_s / u.step_dt))
        am1 = u.action_manager
        names1 = list(am1.active_terms)
        h0 = sum(am1.action_term_dim[: names1.index("gripper_action")])
        h1 = h0 + am1.action_term_dim[names1.index("gripper_action")]
        # wall time of the simulation's control steps under the policy, with the device drained on both sides
        step_wall, step_count = 0.0, 0
        audit = None
        if braked:
            from rig_motion_audit import MotionAudit

            audit = MotionAudit(u)
        # A run with fewer than 30 policy steps cannot demonstrate sustained success.
        success_at_end = torch.full_like(alive, steps - handover >= 30)
        for step in range(1, steps + 1):
            with torch.inference_mode():
                if teacher_adapter is not None and step == handover + 1:
                    # what drove the episode up to the policy's first step is the teacher's own past
                    teacher_adapter.resync()
                act = policy(obs, stochastic_output=True) if args_cli.stochastic else policy(obs)
                if step <= handover:
                    act = torch.zeros_like(act)
                    act[:, h0:h1] = 2.0
                targets = None
                if runtimes is not None:
                    jp = u.scene["robot"].data.joint_pos.torch[:, rt_joint_ids].cpu().numpy()
                    if step == 1:
                        # the rig loop starts the runtime at the bundle's default pose (its home)
                        rt_start = float(np.abs(jp - np.asarray(bundle_spec["joints"]["default_pos"])).max())
                        rt_worst_world = int(
                            np.abs(jp - np.asarray(bundle_spec["joints"]["default_pos"])).max(axis=1).argmax()
                        )
                        print(
                            f"[board-extract] runtime in the loop: the worlds start within {rt_start:.4f} of the bundle's default pose [rad, m];"
                            f" the farthest world's joints {[round(float(v), 4) for v in jp[rt_worst_world]]}",
                            flush=True,
                        )
                    raw = np.zeros(tuple(act.shape), dtype=np.float32)
                    if braked:
                        targets = np.zeros((n, 6), dtype=np.float32)
                    # The bundle keeps its own controller state. Never advance it across an automatic reset.
                    for i in np.flatnonzero(alive.cpu().numpy()):
                        output = runtimes[i].step({}, jp[i], rt_zero_vel)
                        raw[i] = output["raw_action"]
                        if braked:
                            targets[i] = output["arm_targets"]
                    act_rt = torch.as_tensor(raw, device=dev)
                    if bool(alive.any()):
                        key = "handover" if step <= handover else "policy"
                        rt_worst[key] = max(rt_worst[key], float((act_rt - act)[alive].abs().max()))
                    # a world past its first episode is not tallied; the runtime does not know about its reset
                    act = torch.where(alive.unsqueeze(-1), act_rt, act)
                wp.synchronize()
                t_step = time.perf_counter()
                obs, _, dones, _ = env_w.step(act)
                wp.synchronize()
                if step > handover:
                    step_wall += time.perf_counter() - t_step
                    step_count += 1
                if audit is not None:
                    audit.observe(alive, targets)
            now_p, now_q = rack.data.root_pos_w.torch.clone(), rack.data.root_quat_w.torch.clone()
            moved_lin = torch.linalg.vector_norm(now_p - prev_p, dim=-1)
            q_sign = torch.where((now_q * prev_q).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
            moved_ang = 4.0 * torch.asin(
                (torch.linalg.vector_norm(now_q - q_sign * prev_q, dim=-1) / 2.0).clamp(max=1.0)
            )
            zero_n = torch.zeros_like(moved_lin)
            # the step that ends a world's episode is left out: after it the rack's state is the next episode's
            live = alive & ~dones.bool()
            held = std.object_held(u, "pad_object_contact", 0.01, "clamp").bool() & live
            clear = held & std.object_lifted(u, BOARD_EXTRACTED_RISE).bool()
            distance, tilt = object_pose._compute_error()
            inside = held & object_pose._compute_success(distance, tilt)
            _, _, firm = board_pad_grip(u, BOARD_SIZE, held, "pad_object_contact", object_pose.cfg.hold_force_range[1])
            full_pad |= firm
            clamped |= held
            extracted |= clear
            reached |= inside
            closest = torch.where(held, torch.minimum(closest, distance), closest)
            if step > steps - 30:
                success_at_end &= (inside & firm) if slow else inside
            path_lin += torch.where(live, moved_lin, zero_n)
            path_ang += torch.where(live, moved_ang, zero_n)
            step_bill = torch.where(live, rm._step_reward[:, push_idx] * u.step_dt / push_weight, zero_n)
            billed += step_bill
            if step <= handover:
                billed_handover += step_bill
            vel_lin += torch.where(
                live, torch.linalg.vector_norm(rack.data.root_lin_vel_w.torch, dim=-1) * u.step_dt, zero_n
            )
            vel_ang += torch.where(
                live, torch.linalg.vector_norm(rack.data.root_ang_vel_w.torch, dim=-1) * u.step_dt, zero_n
            )
            if step == steps:
                sums_at_end = {
                    name: rm._episode_sums[name][live].mean().item() for name in rm.active_terms if live.any()
                }
            prev_p, prev_q = now_p, now_q
            newly = success & live & ~ever_success
            success_step[newly] = step
            ever_success |= success & live
            for name in causes:
                ended_by[name] |= tm.get_term(name) & alive
            alive &= ~dones.bool()
            if step in marks:
                m = measure()
                for g in sorted(set(group.tolist())):
                    sel = alive & (group == g)
                    row = {"level": g, "alive": int(sel.sum())}
                    for key, val in m.items():
                        v = val[sel].float()
                        if v.numel() == 0:
                            continue
                        qs = torch.quantile(v, torch.tensor([0.1, 0.5, 0.9], device=dev))
                        row[key] = [round(float(x), 4) for x in qs]
                    report["times"].setdefault(str(marks[step]), []).append(row)
                    print(f"[board-extract] t={marks[step]:.1f}s {json.dumps(row)}", flush=True)
        report["policy_steps"] = step_count
        if slow and steps - handover >= 30:
            stable = rm.get_term_cfg("grasp").func._stable
            if not torch.equal(success_at_end, alive & stable):
                raise RuntimeError("Board training and independent final-hold evaluation disagree")
        report["stochastic"] = args_cli.stochastic
        report["practice"] = args_cli.held_level is not None
        report["ever_clamped"] = int(clamped.sum())
        report["ever_full_pad_grasp"] = int(full_pad.sum())
        report["full_pad_at_end"] = int(firm.sum())
        report["ever_extracted"] = int(extracted.sum())
        report["ever_clamped_at_goal"] = int(reached.sum())
        report["closest_clamped_median_m"] = float(closest[clamped].median()) if clamped.any() else None
        print(
            f"[board-extract] clamped {int(clamped.sum())}, full pad {int(full_pad.sum())},"
            f" extracted {int(extracted.sum())}, reached {int(reached.sum())}, held to end {int(success_at_end.sum())}",
            flush=True,
        )
        report["success_at_end"] = int(success_at_end.sum())
        report["motion"] = audit.report() if audit is not None else {}
        print(f"[board-extract] success at end: {report['success_at_end']}/{n}, motion: {report['motion']}", flush=True)
        report["success_latched"] = {
            int(g): [int((ever_success & (group == g)).sum()), int((group == g).sum())]
            for g in sorted(set(group.tolist()))
        }
        print(f"[board-extract] earlier pose hold per start level [n, of]: {report['success_latched']}", flush=True)
        delivered = success_at_end if slow else ever_success
        if delay0 is not None:
            report["success_by_command_delay_substeps"] = {
                int(d): [int((delivered & (delay0 == d)).sum()), int((delay0 == d).sum())]
                for d in sorted(set(delay0.tolist()))
            }
            print(
                f"[board-extract] success by command delay in substeps [n, of]: {report['success_by_command_delay_substeps']}",
                flush=True,
            )
        report["placement"] = report_place
        if place["shift_m"] > 0.0:
            off = torch.linalg.vector_norm(dxy, dim=-1)
            report["placement"]["success_by_offset"] = {}
            for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5)):
                sel = (off >= lo * place["shift_m"]) & (off < hi * place["shift_m"])
                report["placement"]["success_by_offset"][
                    f"{lo * place['shift_m']:.3f}-{hi * place['shift_m']:.3f} m"
                ] = [
                    int((delivered & sel).sum()),
                    int(sel.sum()),
                ]
        print(f"[board-extract] rack placement: {json.dumps(report['placement'])}", flush=True)
        # the push charge: per world, the path it billed [m] against the path the rack's positions give
        seen = path_lin + 0.1 * path_ang
        still = seen < 1e-4
        moved = seen > 2e-3
        ratio = (billed / seen.clamp(min=1e-9))[moved]
        report["push_charge"] = {
            "weight": push_weight,
            "worlds_rack_still": int(still.sum()),
            "billed_path_in_still_worlds_m_max": float(billed[still].max()) if still.any() else None,
            "worlds_rack_moved_over_2mm": int(moved.sum()),
            "billed_over_seen_path_p10_median_p90": [
                round(float(x), 3) for x in torch.quantile(ratio, torch.tensor([0.1, 0.5, 0.9], device=dev))
            ]
            if moved.any()
            else None,
            "seen_path_m_p10_median_p90": [
                round(float(x), 4) for x in torch.quantile(seen, torch.tensor([0.1, 0.5, 0.9], device=dev))
            ],
            "billed_path_m_p10_median_p90": [
                round(float(x), 4) for x in torch.quantile(billed, torch.tensor([0.1, 0.5, 0.9], device=dev))
            ],
            "billed_negative_worlds": int((billed < -1e-9).sum()),
            "billed_during_the_handover_m_median_p90_p99_max": [
                round(float(x), 5)
                for x in torch.quantile(billed_handover, torch.tensor([0.5, 0.9, 0.99, 1.0], device=dev))
            ],
            "episode_reward_by_term_mean_over_unended_worlds": {k: round(v, 2) for k, v in sums_at_end.items()},
            "episode_reward_total_mean": round(sum(sums_at_end.values()), 1),
            "linear_path_from_velocity_m_p10_median_p90": [
                round(float(x), 4) for x in torch.quantile(vel_lin, torch.tensor([0.1, 0.5, 0.9], device=dev))
            ],
            "linear_path_from_positions_m_p10_median_p90": [
                round(float(x), 4) for x in torch.quantile(path_lin, torch.tensor([0.1, 0.5, 0.9], device=dev))
            ],
            "angular_path_from_velocity_rad_p10_median_p90": [
                round(float(x), 4) for x in torch.quantile(vel_ang, torch.tensor([0.1, 0.5, 0.9], device=dev))
            ],
            "angular_path_from_positions_rad_p10_median_p90": [
                round(float(x), 4) for x in torch.quantile(path_ang, torch.tensor([0.1, 0.5, 0.9], device=dev))
            ],
            "net_displacement_over_the_bill_worlds": int(
                (
                    torch.linalg.vector_norm((rack.data.root_pos_w.torch - origins)[:, :2] - placed, dim=-1)[alive]
                    > billed[alive] + 1e-5
                ).sum()
            ),
        }
        print(f"[board-extract] push charge: {json.dumps(report['push_charge'])}", flush=True)
        report["ended_early"] = {
            name: {"worlds": int(flag.sum()), "after_success": int((flag & ever_success).sum())}
            for name, flag in ended_by.items()
        }
        done_t = success_step[ever_success].float() * float(u.step_dt)
        if done_t.numel():
            qs = torch.quantile(done_t, torch.tensor([0.1, 0.5, 0.9], device=dev))
            report["seconds_to_success_p10_median_p90"] = [round(float(x), 2) for x in qs]
        report["control_step_wall_ms_under_the_policy"] = round(1000.0 * step_wall / max(step_count, 1), 3)
        step_ms = report["control_step_wall_ms_under_the_policy"]
        print(
            f"[board-extract] control step wall time under the policy: {step_ms} ms, {step_count} steps, {n} worlds",
            flush=True,
        )
        print(f"[board-extract] ended early by cause: {report['ended_early']}", flush=True)
        print(f"[board-extract] seconds to success: {report.get('seconds_to_success_p10_median_p90')}", flush=True)
        if feed is not None:
            report["pose_feed"] = feed.report()
            print(f"[board-extract] pose feed: {json.dumps(report['pose_feed'])}", flush=True)
        if runtimes is not None:
            report["runtime_bundle"] = {
                "bundle": args_cli.runtime_bundle,
                "start_from_the_bundle_default_pose_max_abs": rt_start,
                "max_abs_raw_action_vs_the_handover": rt_worst["handover"],
                "max_abs_raw_action_vs_the_checkpoint_policy_on_sim_observations": rt_worst["policy"],
            }
            print(f"[board-extract] runtime in the loop: {json.dumps(report['runtime_bundle'])}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
