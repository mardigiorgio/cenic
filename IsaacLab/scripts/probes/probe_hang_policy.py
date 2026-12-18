# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What a trained hang policy does, noise off: how far along the hang each world gets, and how it ends.

The rig-standard hang (IsaacContrib-MugHang-Trossen-Std-v0) with a checkpoint's deterministic policy, observation noise
off, every world from the task's table start (the default; ``--approach_alpha`` puts every world at one point of
the descent line) or from chosen levels of the recorded-start file (``--held_level``).
Over the first episode, per world: whether the mug was ever clamped, ever lifted clear of the table, the smallest
keypoint distance it came to the pre-insertion pose, whether the branch ever threaded the handle, whether the hang's
success latched and when, and which termination, if any, ended the episode. At the end each world that did not succeed
is put in the first class that fits: never clamped; tree toppled; mug threaded but still clamped (not released);
released and threaded but not at rest on the tree; mug clamped and not threaded (carried, not hung); mug neither clamped
nor threaded (dropped or left). For the worlds that latched a hang: how many still hang at the end of the run with no
pad on the mug, the mug's height, its speed, the wrist's distance from it, the tree's tilt, and how far the tree slid
and turned on the table since the start. With ``--handover_s`` the worlds start at home and a limited move brings the
open hand to the pre-grasp before the policy takes over (the deploy sequence), straight or through the joint-space
waypoints of ``--approach_q``, with the gripper commanded closed over its last ``--handover_close_s``; how far the move
pushed the mug before the close is reported, and the state at the handover. For the worlds that end
carrying the mug unhung: where the handle loop sits against
the branch (station along its axis, distance from it, how face-on), the keypoint distance to the pre-insertion pose,
and each arm joint's margin to its command limit. Printed per start level.
The standard and Outcome tasks also report success_at_end, the number of first episodes in which the mug stayed
hung and the arm stayed home for the final 30 policy steps. The slow profile evaluates through the step before
timeout and gives the approach from home its own time.
With discovery enabled, thread_attempt counts new entries, thread_then_topple counts those followed
by a tree-limit excursion, and stable_hang_at_end requires a final sustained hang. With --train_cfg
the practice starts are reported separately from the table starts.

    ./isaaclab.sh -p scripts/probes/probe_hang_policy.py --checkpoint <model.pt> --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from pose_feed import add_pose_feed_args, pose_feed_from_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--actor_only", action="store_true", help="load the checkpoint's actor and leave its critic out")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument(
    "--held_level", type=float, nargs="+", default=None, help="recorded or practice levels, e.g. 2.35 2.4 2.5 2.75 3"
)
parser.add_argument(
    "--seconds", type=float, help="total seconds including handover (default: full slow episode or 15.5 s)"
)
parser.add_argument(
    "--mug_yaw_offset_deg", type=float, default=0.0, help="turn the mug on its mark by this much from its authored yaw"
)
parser.add_argument(
    "--handover_s",
    type=float,
    default=0.0,
    help="worlds start at home with the pre-grasp as their action anchor; for this long the arm gets a zero action and an open gripper (a limited move to the pre-grasp), then the checkpoint's policy takes over",
)
parser.add_argument(
    "--handover_gripper",
    type=float,
    default=0.0,
    help="gripper action during the handover; 0 keeps the latch's state (open at these starts)",
)
parser.add_argument(
    "--stochastic",
    action="store_true",
    help="sample the actions with the policy's trained exploration noise instead of taking their mean",
)
parser.add_argument(
    "--noise_scale",
    type=float,
    default=1.0,
    help="with --stochastic: scale the sampled action's deviation from the mean (the exploration noise at another level)",
)
parser.add_argument(
    "--tree_mass_kg",
    type=float,
    nargs=2,
    default=None,
    help="the tree's mass bracket in kg, in place of the training schedule's (the asset is authored at TREE_MASS_KG)",
)
parser.add_argument(
    "--tree_mass",
    type=str,
    default="start",
    choices=("start", "end"),
    help="the tree's mass bracket: the start of its training schedule (heavy) or the end (the real tree's bracket)",
)
parser.add_argument(
    "--train_cfg",
    action="store_true",
    help="leave the observation noise, the curricula and the recorded starts as the training run has them",
)
parser.add_argument(
    "--label_error",
    action="store_true",
    help="with --multi_episode_s and a distilled student: the squared error of the student's mean action against the distillation's target at every step of the student's own rollout, by start, second of the episode and action part",
)
parser.add_argument(
    "--multi_episode_s",
    type=float,
    default=0.0,
    help="run this long through resets and tally every finished episode by its start, its number in the world, its success latch and its termination",
)
parser.add_argument("--gripper_open", type=float, default=None, help="override the binary gripper's open goal [m]")
parser.add_argument("--no_viz", action="store_true", help="drop every visualizer the task config asks for")
parser.add_argument(
    "--handover_close_s",
    type=float,
    default=0.0,
    help="the gripper is commanded closed over this last part of the handover (a scripted grasp)",
)
parser.add_argument(
    "--approach_q",
    type=float,
    nargs="+",
    default=None,
    help="arm joints of the waypoints the handover's move passes through, six per waypoint",
)
parser.add_argument(
    "--approach_s",
    type=float,
    nargs="+",
    default=None,
    help="time of the joint-space line to each waypoint from the one before (the first from the start), then to the pre-grasp",
)
parser.add_argument(
    "--bank",
    type=float,
    default=None,
    help="share of worlds starting at the pre-grasp; default 0 with --handover_s, else 1",
)
parser.add_argument(
    "--shift_from_placement",
    action="store_true",
    help="the tree's slide limit is measured from where the episode placed it (mdp.tree_moved), not from the nominal spot",
)
parser.add_argument(
    "--no_track",
    action="store_true",
    help="the pre-grasp start does not follow the mug's randomized position: every arm starts at the nominal pre-grasp, as a move without a mug tracker delivers it",
)
parser.add_argument(
    "--runtime_bundle",
    type=str,
    default=None,
    help="an exported rig bundle (export_vision_student.py --rig_standard): the rig runtime acts, one per world, fed the joint positions only; the handover is the bundle's, and every step the runtime's raw action is held to this probe's own (the scripted handover, then the checkpoint policy on the sim's observations)",
)
parser.add_argument(
    "--policy",
    choices=("own", "teacher"),
    default="own",
    help="with a distillation task: own = the student the checkpoint holds, teacher = the teacher tower (a teacher's checkpoint loads into it), acting in the student's world",
)
parser.add_argument(
    "--handover_from_anchor",
    action="store_true",
    help="with --handover_s: start the worlds at the anchor of the task's start line (the handover pose) instead of the arm's home",
)
parser.add_argument(
    "--fresh_handover",
    action="store_true",
    help="the policy takes over as at an episode start: its last-action input zero and its observation history refilled with the handover's observation (a deploy loop that starts the policy after its own move)",
)
parser.add_argument(
    "--dump_obs",
    action="store_true",
    help="print the policy's newest observation, term by term, at its first own step (median and spread over the worlds)",
)
parser.add_argument(
    "--approach_alpha",
    type=float,
    default=None,
    help="every pre-grasp start at this point of the descent line: 0 the handover pose above the rim, 1 the pre-grasp",
)
parser.add_argument(
    "--per_env_out",
    type=str,
    default="",
    help="write each world's outcome, start conditions and the mug's pose in the hand (at the first lift and on its last clamped step) to this file",
)
parser.add_argument(
    "--series_out",
    type=str,
    default="",
    help="write an npz of per-step geometry, contact, rewards and actions in each world, including tip minus loop in"
    " the mug frame, mean raw gripper action and available rate-limited arm commands and velocities",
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
    import gymnasium as gym
    import numpy as np
    import torch
    from rsl_rl.runners import OnPolicyRunner

    bundle_spec = None
    if args_cli.runtime_bundle:
        # the evaluation follows the bundle's handover, number for number
        with open(os.path.join(args_cli.runtime_bundle, "spec.json")) as f:
            bundle_spec = json.load(f)
        ho = bundle_spec.get("handover") or {}
        args_cli.handover_s = float(ho.get("seconds", 0.0))
        pts = [x for w in ho.get("waypoints_arm_q", []) for x in w]
        args_cli.approach_q = pts or None
        args_cli.approach_s = list(ho.get("segment_seconds", [])) or None
        args_cli.handover_gripper = float(ho.get("gripper_raw", 0.0))
        args_cli.fresh_handover = bool(ho.get("fresh", False))

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags  # noqa: PLC0415
    from isaaclab_tasks.contrib.trossen_mug_tree import standard_hang as hang
    from isaaclab_tasks.contrib.trossen_mug_tree.mdp import _LOOP_CENTER_B, branch_through_handle, tree_tilt
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (  # noqa: PLC0415
        _HANG_HELD_STARTS,
        _STD_GATE,
        _approach_starts,
        HANG_APPROACH_SPEED_CAP,
        HANG_APPROACH_SPEED_FLOOR,
        HANG_APPROACH_TIME_S,
        HANG_HANDOVER_ARM_Q,
        HANG_HOME_TOL,
        HANG_MUG_KEYPOINTS,
        HANG_PRE_INSERT_POSE,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        if bundle_spec is not None:
            # the runtime reads the joints as they are; the sim's student must too for the two to be compared
            env_cfg.observations.student.enable_corruption = False
        if not args_cli.train_cfg:
            env_cfg.observations.policy.enable_corruption = False
            env_cfg.curriculum = None
            # Preserve the configured table start and action offset. The slow teacher starts at home.
            env_cfg.events.reset_held_start.params["fraction"] = 0.0
        # the bodies' placement errors as a fraction of the task's own ranges; without the option, the fraction the
        # task's cfg runs under
        from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import placement_fraction  # noqa: PLC0415

        placement_frac, scaled = placement_fraction(env_cfg, args_cli.placement_scale)
        print(f"[hang-policy] placement errors at {placement_frac} of the task's own; rescaled: {scaled}", flush=True)
        bank = env_cfg.events.reset_arm_grasp_bank
        bank_pose = dict(bank.params["pose"])
        if args_cli.gripper_open is not None:
            env_cfg.actions.gripper_action.binary_open = args_cli.gripper_open
        if args_cli.no_viz:
            env_cfg.sim.visualizer_cfgs = []
        if args_cli.approach_alpha is not None:
            # An explicit diagnostic can still start on the historical descent line.
            bank.params.update(
                bank_fraction=1.0,
                anchor_pose={
                    **bank_pose,
                    **{f"follower_left_joint_{i}": q for i, q in enumerate(HANG_HANDOVER_ARM_Q)},
                },
                offset_at_target=True,
            )
            bank.params["alpha_min"] = args_cli.approach_alpha
            bank.params["alpha_max"] = args_cli.approach_alpha
        if args_cli.no_track:
            bank.params["track_object_xy"] = None
        if args_cli.shift_from_placement:
            from isaaclab_tasks.contrib.trossen_mug_tree import mdp as _tree_mdp  # noqa: PLC0415

            if env_cfg.terminations.tree_toppled is None:
                env_cfg.rewards.progress.params["shift_from_placement"] = True
            else:
                env_cfg.terminations.tree_toppled.func = _tree_mdp.tree_moved
        if args_cli.tree_mass == "end":
            env_cfg.events.tree_mass.params["start_range"] = tuple(env_cfg.events.tree_mass.params["end_range"])
        if args_cli.tree_mass_kg is not None:
            from isaaclab_tasks.contrib.trossen_mug_tree.assets import TREE_MASS_KG

            env_cfg.events.tree_mass.params["start_range"] = tuple(m / TREE_MASS_KG for m in args_cli.tree_mass_kg)
            env_cfg.events.tree_mass.params["end_range"] = env_cfg.events.tree_mass.params["start_range"]
        # a charge that training ramps in on success is measured at its full weight here
        if getattr(env_cfg.rewards, "mug_slip", None) is not None:
            from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import HANG_SLIP_COST

            env_cfg.rewards.mug_slip.weight = -HANG_SLIP_COST
        print(
            f"[hang-policy] tree mass scale drawn from {tuple(env_cfg.events.tree_mass.params['start_range'])}, actions {'sampled' if args_cli.stochastic else 'mean'}",
            flush=True,
        )
        if args_cli.handover_s > 0.0:
            bank.params["bank_fraction"] = 0.0 if args_cli.bank is None else args_cli.bank
            bank.params["home_offset_pose"] = dict(bank_pose)
            if bank.params["bank_fraction"] == 0.0 and not args_cli.handover_from_anchor:
                # the worlds start at the arm's authored home, where the rig's loop starts; the task's own start line
                # is anchored at the handover pose, which would start them there
                bank.params["anchor_pose"] = None
        if args_cli.mug_yaw_offset_deg:
            import math

            # the authored rotation is a yaw (x, y, z, w); the offset is one more turn about the vertical
            rot = list(env_cfg.scene.object.init_state.rot)
            yaw = 2.0 * math.atan2(rot[2], rot[3]) + math.radians(args_cli.mug_yaw_offset_deg)
            env_cfg.scene.object.init_state.rot = [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]
            bank = env_cfg.events.reset_arm_grasp_bank
            if bank.params.get("safe_yaw_range") is not None:
                a, b = bank.params["safe_yaw_range"]
                off = math.radians(args_cli.mug_yaw_offset_deg)
                bank.params["safe_yaw_range"] = (a + off, b + off)
        levels = None
        if args_cli.held_level is not None:
            starts = {st["level"]: st for st in _HANG_HELD_STARTS + _approach_starts()}
            levels = [starts[k] for k in args_cli.held_level]
            env_cfg.events.reset_held_start.params["fraction"] = 1.0
            env_cfg.events.reset_held_start.params["trajectory"] = levels
        from_home = bank.params["bank_fraction"] == 0.0 and bank.params.get("anchor_pose") is None
        table_start = "policy_home" if from_home and not args_cli.handover_s else "pre-grasp"
        if args_cli.seed is not None:
            env_cfg.seed = args_cli.seed
        braked = bool(getattr(env_cfg.actions.arm_action, "cmd_brake", False))
        from isaaclab_tasks.utils.rig_motion import check_training_motion

        check_training_motion(env_cfg, args_cli.checkpoint)
        if braked and args_cli.runtime_bundle:
            torch.backends.cuda.matmul.allow_tf32 = False
            for action in (env_cfg.actions.arm_action, env_cfg.actions.gripper_action):
                action.goal_time_periods = (3.0, 3.0)
        slow = os.environ.get("S2R_RIG_PROFILE") == "slow"
        if slow and args_cli.handover_s > 0.0 and not args_cli.multi_episode_s:
            # Leave the full training horizon for the policy after the approach from home.
            env_cfg.episode_length_s += args_cli.handover_s
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        env_w = RslRlVecEnvWrapper(env)
        teacher_adapter = None
        # a distilled student loads through its own runner; its inference policy reads the student group
        distilled = agent_cfg.class_name == "DistillationRunner"
        if distilled:
            from rsl_rl.runners import DistillationRunner  # noqa: PLC0415
        runner_cls = DistillationRunner if distilled else OnPolicyRunner
        runner = runner_cls(env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=dev)
        # --actor_only: the checkpoint's critic reads other groups than this task's (a policy trained on another reward
        # of the same task); the actor and its normalizer are all a rollout uses
        runner.load(args_cli.checkpoint, load_cfg={"actor": True} if args_cli.actor_only else None)
        policy = runner.get_inference_policy(device=dev)
        if args_cli.policy == "teacher":
            assert distilled, "--policy teacher takes a distillation task"
            policy = runner.alg.teacher
            if args_cli.teacher_labels:
                teacher_tower, teacher_adapter = policy, u.cfg.teacher_adapter(u)

                def policy(o, **kw):
                    return teacher_adapter(teacher_tower, o)

        print(
            f"[hang-policy] acting: {'the teacher tower' if args_cli.policy == 'teacher' else 'the checkpoint policy'} of a {runner_cls.__name__}",
            flush=True,
        )
        feed = pose_feed_from_args(args_cli, u)
        if feed is not None:
            policy = feed.wrap(policy)

        if feed is not None and args_cli.stochastic and args_cli.noise_scale != 1.0:
            # the scaled sample takes two policy calls a step and the feed keeps a history per call
            raise SystemExit("--noise_scale with --pose_feed is not supported")

        def act_of(o):
            # the mean action, or a sample whose deviation from the mean is scaled by --noise_scale
            if not args_cli.stochastic:
                return policy(o)
            if args_cli.noise_scale == 1.0:
                return policy(o, stochastic_output=True)
            mean = policy(o)
            return mean + args_cli.noise_scale * (policy(o, stochastic_output=True) - mean)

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
        obj, tree = u.scene["object"], u.scene["tree"]
        origins = u.scene.env_origins
        gate = {k: _STD_GATE[k] for k in ("branch_base_env", "branch_axis_env")}
        s_range = _STD_GATE["s_range"]
        hung_term = u.reward_manager.get_term_cfg("hung").func
        discovery = u.reward_manager.get_term_cfg("hung").params.get("require_entry", False)
        entry = u.reward_manager.get_term_cfg("progress").func if discovery else None
        carry = u.reward_manager.get_term_cfg("carry_insert").func if discovery else None
        insertion = (
            u.reward_manager.get_term_cfg("insertion").func if "insertion" in u.reward_manager.active_terms else None
        )

        print(
            f"[hang-policy] visualizers {[type(v).__name__ for v in u.sim.visualizers]}, continuous rendering {bool(u.sim.is_rendering)}, physics runs the decimation loop {bool(u._physics_handles_decimation)}, recorded-start skip {u.cfg.events.reset_held_start.params.get('skip_env_ids')}",
            flush=True,
        )
        obs = env_w.get_observations()
        if args_cli.multi_episode_s > 0.0:
            # every finished episode, as the training run counts it: the success latch on its last step, the
            # termination that ended it, whether it began from a recorded start, and its number in its world
            tmm = u.termination_manager
            names_t = list(tmm.active_terms)
            ep_no = torch.zeros(n, dtype=torch.long, device=dev)
            tally = {}
            latched_prev = hung_term._succeeded.clone()
            label_err = None
            if args_cli.label_error:
                assert distilled and args_cli.policy != "teacher", "--label_error takes a distilled student"
                # the target the distillation regresses the student onto, on the states the student itself visits
                am_le = u.action_manager
                k_le = list(am_le.active_terms).index("gripper_action")
                le_g0 = sum(am_le.action_term_dim[:k_le])
                le_g1 = le_g0 + am_le.action_term_dim[k_le]
                le_arm = [c for c in range(am_le.total_action_dim) if not le_g0 <= c < le_g1]
                le_bins = int(u.max_episode_length_s) + 1
                le_adapter = u.cfg.teacher_adapter(u) if hasattr(u.cfg, "teacher_adapter") else None
                label_err = {k: torch.zeros(2 * le_bins, device=dev) for k in ("n", "arm", "grip", "flip")}
            for step in range(int(round(args_cli.multi_episode_s / u.step_dt))):
                held_prev = getattr(u, "_held_started", torch.zeros(n, dtype=torch.bool, device=dev)).clone()
                len_prev = u.episode_length_buf.clone()
                with torch.inference_mode():
                    if label_err is not None:
                        lab = runner.alg.teacher(obs) if le_adapter is None else le_adapter(runner.alg.teacher, obs)
                        se = (policy(obs) - lab) ** 2
                        le_i = held_prev.long() * le_bins + (len_prev.float() * u.step_dt).long().clamp(max=le_bins - 1)
                        label_err["n"].index_add_(0, le_i, torch.ones(n, device=dev))
                        label_err["arm"].index_add_(0, le_i, se[:, le_arm].mean(dim=1))
                        label_err["grip"].index_add_(0, le_i, se[:, le_g0:le_g1].mean(dim=1))
                        label_err["flip"].index_add_(0, le_i, (se[:, le_g0:le_g1].mean(dim=1) > 1.0).float())
                    act = act_of(obs)
                    obs, _, dones, _ = env_w.step(act)
                done = dones.bool()
                if done.any():
                    cause = torch.full((n,), -1, dtype=torch.long, device=dev)
                    for i, name in enumerate(names_t):
                        cause[tmm.get_term(name) & (cause < 0)] = i
                    for e in torch.nonzero(done).flatten().tolist():
                        key = (
                            "recorded start" if bool(held_prev[e]) else f"{table_start} start",
                            "first episode" if int(ep_no[e]) == 0 else "later episodes",
                        )
                        row = tally.setdefault(key, {"episodes": 0, "hung": 0})
                        row["episodes"] += 1
                        if discovery:
                            _, _, attempt, fell, stable, home, outside, recovered = hung_term.finished[e].tolist()
                            row["tree_limit_exceeded"] = row.get("tree_limit_exceeded", 0) + int(outside)
                            row["tree_recovered"] = row.get("tree_recovered", 0) + int(recovered)
                            row["thread_attempt"] = row.get("thread_attempt", 0) + int(attempt)
                            row["thread_then_topple"] = row.get("thread_then_topple", 0) + int(fell)
                            row["hung"] += int(stable)
                            row["hung_and_home"] = row.get("hung_and_home", 0) + int(home)
                        else:
                            row["hung"] += int(latched_prev[e])
                        nm = names_t[int(cause[e])] if int(cause[e]) >= 0 else "unknown"
                        row[nm] = row.get(nm, 0) + 1
                        if nm == "tree_toppled":
                            row.setdefault("topple_at_s", []).append(round(float(len_prev[e]) * u.step_dt, 2))
                    ep_no[done] += 1
                latched_prev = hung_term._succeeded.clone()
            for row in tally.values():
                at = sorted(row.pop("topple_at_s", []))
                if at:
                    row["topple_at_s_p10_median_p90"] = [
                        at[int(0.1 * (len(at) - 1))],
                        at[len(at) // 2],
                        at[int(0.9 * (len(at) - 1))],
                    ]
            for key in sorted(tally):
                print(f"[hang-policy] {key[0]}, {key[1]}: {json.dumps(tally[key])}", flush=True)
            if label_err is not None:
                le = {k: v.view(2, le_bins).cpu() for k, v in label_err.items()}
                w_arm, w_grip = len(le_arm) / am_le.total_action_dim, (le_g1 - le_g0) / am_le.total_action_dim
                for kind, name in enumerate((f"{table_start} start", "recorded start")):
                    cnt = le["n"][kind].clamp(min=1.0)
                    total = float(le["n"][kind].sum().clamp(min=1.0))
                    arm_all, grip_all = float(le["arm"][kind].sum()) / total, float(le["grip"][kind].sum()) / total
                    print(
                        f"[hang-policy] label error, {name}: mean squared error over all action columns {w_arm * arm_all + w_grip * grip_all:.4f} "
                        f"(arm columns {arm_all:.5f}, gripper columns {grip_all:.4f}; gripper on the wrong side in {float(le['flip'][kind].sum()) / total:.4f} of the steps)",
                        flush=True,
                    )
                    rows = [
                        f"{b}s arm rms {float((le['arm'][kind][b] / cnt[b]).sqrt()):.3f} grip wrong {float(le['flip'][kind][b] / cnt[b]):.3f}"
                        for b in range(le_bins)
                        if float(le["n"][kind][b]) > 0
                    ]
                    print(
                        f"[hang-policy] label error, {name}, by second of the episode: " + "; ".join(rows), flush=True
                    )
            if args_cli.out:
                with open(args_cli.out, "w") as f:
                    json.dump({" / ".join(k): v for k, v in tally.items()}, f, indent=1)
            env.close()
            return 0
        # Use the same table reference as the reward. Practice episodes can start in mid-air.
        z0 = obj.data.default_root_state.torch[:, 2].clone()
        group = torch.full((n,), -1, dtype=torch.long, device=dev)
        if levels is None and args_cli.train_cfg and hasattr(u, "_held_started"):
            group[u._held_started] = -2
        if levels is not None:
            # Several return poses have the same mug pose and different arm configurations.
            arm = u.action_manager.get_term("arm_action")
            ref = torch.tensor(
                [st["object_pose"][:3] + [st["pose"][name] for name in arm._joint_names] for st in levels],
                device=dev,
            )
            key = torch.cat((obj.data.root_pos_w.torch - origins, u.scene["robot"].data.joint_pos.torch[:, arm._joint_ids]), dim=1)
            group = torch.tensor([st["level"] for st in levels], device=dev)[
                torch.cdist(key, ref).argmin(dim=1)
            ]
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        attempted = torch.zeros_like(alive)
        tree_exceeded = torch.zeros_like(alive)
        after_entry = torch.zeros_like(alive)
        tilt_after_entry = torch.zeros_like(alive)
        slide_after_entry = torch.zeros_like(alive)
        deep_entry = torch.zeros_like(alive)
        released_on_branch = torch.zeros_like(alive)
        ever = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("held", "lifted", "threaded", "hung")}
        hung_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        min_pre = torch.full((n,), float("inf"), device=dev)
        tm = u.termination_manager
        causes = [name for name in tm.active_terms if name != "time_out"]
        ended_by = {name: torch.zeros(n, dtype=torch.bool, device=dev) for name in causes}
        last = {}
        handover = int(round(args_cli.handover_s / u.step_dt))
        am = u.action_manager
        terms = list(am.active_terms)
        g0 = sum(am.action_term_dim[: terms.index("gripper_action")])
        g1 = g0 + am.action_term_dim[terms.index("gripper_action")]
        mug0 = obj.data.root_pos_w.torch.clone()
        tree0 = tree.data.root_pos_w.torch.clone()
        tree_q0 = tree.data.root_quat_w.torch.clone()
        # the first episode's tree, read before a reset can redraw it: mass, the friction of its colliders, and how far
        # its placement stands from the nominal spot the shift limit is measured from
        import warp as wp  # noqa: PLC0415
        from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

        from isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg import TREE_POS  # noqa: PLC0415

        tree_mass0 = tree.data.body_mass.torch.reshape(n, -1).sum(dim=1).clone()
        tree_mu = wp.to_torch(tree._root_view.get_attribute("shape_material_mu", NewtonManager.get_model())).reshape(
            n, -1
        )
        tree_mu0_min, tree_mu0_max = tree_mu.min(dim=1).values.clone(), tree_mu.max(dim=1).values.clone()
        tree_off0 = torch.linalg.vector_norm((tree0 - origins)[:, :2] - torch.tensor(TREE_POS[:2], device=dev), dim=-1)
        mug_shove = torch.zeros(n, device=dev)
        # each world's mug in the wrist's frame, at the first lift and on its last clamped step
        from isaaclab.utils.math import quat_apply as _qapply  # noqa: PLC0415
        from isaaclab.utils.math import quat_conjugate as _qconj  # noqa: PLC0415
        from isaaclab.utils.math import quat_mul as _qmul  # noqa: PLC0415

        robot_h = u.scene["robot"]
        wrist_h = robot_h.find_bodies("follower_left_link_6")[0][0]
        mug_q0 = obj.data.root_quat_w.torch.clone()
        mug_mu0 = (
            wp.to_torch(obj._root_view.get_attribute("shape_material_mu", NewtonManager.get_model()))
            .reshape(n, -1)
            .clone()
        )
        robot_mu0 = (
            wp.to_torch(robot_h._root_view.get_attribute("shape_material_mu", NewtonManager.get_model()))
            .reshape(n, -1)
            .clone()
        )
        from isaaclab_tasks.contrib.trossen_mug_tree.mdp import branch_frame as _branch_frame  # noqa: PLC0415

        series = []
        loop_prev_s = None
        near_cfg = getattr(env_cfg.rewards, "near_limits", None)
        near_margin = near_cfg.params["margin"] if near_cfg is not None else 0.15
        hand = {
            "lift_q": torch.zeros(n, 4, device=dev),
            "lift_p": torch.zeros(n, 3, device=dev),
            "last_q": torch.zeros(n, 4, device=dev),
            "last_p": torch.zeros(n, 3, device=dev),
            "lift_step": torch.full((n,), -1.0, device=dev),
            "last_held_step": torch.full((n,), -1.0, device=dev),
            "last_held_pre": torch.full((n,), -1.0, device=dev),
            "last_held_threaded": torch.zeros(n, dtype=torch.bool, device=dev),
        }
        close_steps = int(round(args_cli.handover_close_s / u.step_dt))
        arm_term = am.get_term("arm_action")
        # Only the braking profile records the actual command increment each period.
        record_cmd = getattr(arm_term.cfg, "cmd_vel_cap", 0.0) > 0 and hasattr(arm_term, "_cmd")
        record_cmd_vel = record_cmd and braked and hasattr(arm_term, "_cmd_move")
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        a1 = a0 + am.action_term_dim[terms.index("arm_action")]
        knots, times = None, None
        if args_cli.approach_q is not None:
            pts = torch.tensor(args_cli.approach_q, device=dev, dtype=torch.float32).reshape(-1, 6)
            assert args_cli.approach_s is not None and len(args_cli.approach_s) == pts.shape[0] + 1, (
                "one time per waypoint and one for the last line"
            )
            q_start = u.scene["robot"].data.joint_pos.torch[:, arm_term._joint_ids].clone()
            knots = [q_start] + [pts[i].expand(n, 6) for i in range(pts.shape[0])] + [arm_term._offset.clone()]
            times = [0.0]
            for seg_s in args_cli.approach_s:
                times.append(times[-1] + seg_s)
        # the gripper's latch and opening at the start, and the policy's gripper command over its first steps
        grip = am.get_term("gripper_action")
        q3g = torch.tensor([0.1, 0.5, 0.9], device=dev)

        def _opening():
            return [
                round(float(x), 4)
                for x in torch.quantile(u.scene["robot"].data.joint_pos.torch[:, grip._joint_ids].mean(dim=1), q3g)
            ]

        print(
            f"[hang-policy] after the reset: latch closed in {int(grip._closed.sum())}/{n} worlds, carriage opening {_opening()}",
            flush=True,
        )
        rm_ = u.reward_manager
        paid = torch.zeros(n, len(rm_.active_terms), device=dev)
        k_hung = rm_.active_terms.index("hung")
        k_push = rm_.active_terms.index("tree_push") if "tree_push" in rm_.active_terms else -1
        k_home_progress = rm_.active_terms.index("home_progress") if "home_progress" in rm_.active_terms else -1
        k_slip = rm_.active_terms.index("mug_slip") if "mug_slip" in rm_.active_terms else -1
        # the tree's path: from its poses at each control step, and from its velocity at the end of each
        tree_prev_p, tree_prev_q = tree.data.root_pos_w.torch.clone(), tree.data.root_quat_w.torch.clone()
        tree_path = torch.zeros(4, n, device=dev)
        # wall time of the simulation's control steps under the policy, with the device drained on both sides
        import time

        import warp as wp

        step_wall, step_count = 0.0, 0
        # the command delay each world's first episode runs under, when the task draws one per episode
        _arm = u.action_manager.get_term("arm_action")
        delay0 = None if getattr(_arm, "_delay_env", None) is None else _arm._delay_env.squeeze(1).clone()
        # A timeout would replace the final state with a new episode.
        steps = u.max_episode_length - 1 if slow else round(15.5 / u.step_dt)
        if args_cli.seconds is not None:
            steps = round(args_cli.seconds / u.step_dt)
        home_q = robot_h.data.default_joint_pos.torch[:, arm_term._joint_ids]
        audit = None
        if braked:
            from rig_motion_audit import MotionAudit

            audit = MotionAudit(u)
        # A run with fewer than 30 policy steps cannot demonstrate sustained success.
        success_at_end = torch.full_like(alive, steps - handover >= 30)
        for step in range(1, steps + 1):
            if args_cli.dump_obs and step == handover + 1:
                om = u.observation_manager
                for term_name, buf in om._group_obs_term_history_buffer["policy"].items():
                    hist = buf.buffer.reshape(n, buf.max_length, -1)
                    newest, oldest = hist[:, -1], hist[:, 0]
                    print(
                        f"[hang-policy] obs {term_name}: median {[round(float(x), 4) for x in newest.median(dim=0).values]}"
                        f" spread {[round(float(x), 4) for x in (newest.max(dim=0).values - newest.min(dim=0).values)]}"
                        f" newest-oldest median {[round(float(x), 4) for x in (newest - oldest).median(dim=0).values]}",
                        flush=True,
                    )
                print(
                    f"[hang-policy] arm anchor (offset) median {[round(float(x), 4) for x in arm_term._offset.median(dim=0).values]}, limiter command fresh {int(arm_term._cmd_fresh.sum())}/{n}, episode step median {int(u.episode_length_buf.median())}",
                    flush=True,
                )
            with torch.inference_mode():
                # a distilled student has no critic
                value_now = (
                    runner.alg.critic(obs).reshape(-1) if hasattr(runner.alg, "critic") else torch.zeros(n, device=dev)
                )
                if teacher_adapter is not None and step == handover + 1:
                    # what drove the episode up to the policy's first step is the teacher's own past
                    teacher_adapter.resync()
                act = act_of(obs)
                if step <= handover:
                    act = torch.zeros_like(act)
                    act[:, g0:g1] = -2.0 if step > handover - close_steps else args_cli.handover_gripper
                    if knots is not None:
                        # joint-space lines through the waypoints to the action anchor (the pre-grasp), then the anchor
                        t = step * float(u.step_dt)
                        seg = max(0, min(len(times) - 2, sum(t > tk for tk in times[1:])))
                        frac = min(1.0, max(0.0, (t - times[seg]) / max(times[seg + 1] - times[seg], 1e-6)))
                        target = knots[seg] + (knots[seg + 1] - knots[seg]) * frac
                        act[:, a0:a1] = (target - arm_term._offset) / arm_term._scale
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
                            f"[hang-policy] runtime in the loop: the worlds start within {rt_start:.4f} of the bundle's default pose [rad, m];"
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
            # what each reward term paid this step, in the worlds still in their first episode
            paid_now = rm_._step_reward * float(u.step_dt)
            # The reward buffer still holds the terminal step, but the scene already shows a new episode.
            live = alive & ~dones.bool()
            paid += torch.where(alive.unsqueeze(-1), paid_now, torch.zeros_like(paid_now))
            tree_now_p, tree_now_q = tree.data.root_pos_w.torch.clone(), tree.data.root_quat_w.torch.clone()
            q_sign = torch.where((tree_now_q * tree_prev_q).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
            moved = torch.stack(
                [
                    torch.linalg.vector_norm(tree_now_p - tree_prev_p, dim=-1),
                    4.0
                    * torch.asin(
                        (torch.linalg.vector_norm(tree_now_q - q_sign * tree_prev_q, dim=-1) / 2.0).clamp(max=1.0)
                    ),
                    torch.linalg.vector_norm(tree.data.root_lin_vel_w.torch, dim=-1) * float(u.step_dt),
                    torch.linalg.vector_norm(tree.data.root_ang_vel_w.torch, dim=-1) * float(u.step_dt),
                ],
                dim=0,
            )
            tree_path += torch.where((alive & ~dones.bool()).unsqueeze(0), moved, torch.zeros_like(moved))
            tree_prev_p, tree_prev_q = tree_now_p, tree_now_q
            if args_cli.fresh_handover and handover and step == handover:
                u.action_manager._action[:] = 0.0
                u.action_manager._prev_action[:] = 0.0
                u.observation_manager.reset()
                u.obs_buf = u.observation_manager.compute(update_history=True)
                obs = env_w.get_observations()
                if feed is not None:
                    feed.restart()
            if args_cli.dump_obs and 1 <= step - handover <= 14:
                q_arm = u.scene["robot"].data.joint_pos.torch[:, arm_term._joint_ids]
                print(
                    f"[hang-policy] policy step {step - handover}: arm minus anchor median {[round(float(x), 4) for x in (q_arm - arm_term._offset).median(dim=0).values[1:4]]},"
                    f" drive target minus anchor {[round(float(x), 4) for x in (arm_term._target - arm_term._offset).median(dim=0).values[1:4]]},"
                    f" limited command minus anchor {[round(float(x), 4) for x in (arm_term._cmd - arm_term._offset).median(dim=0).values[1:4]]},"
                    f" policy target minus anchor {[round(float(x), 4) for x in (act[:, a0:a1] * arm_term._scale).median(dim=0).values[1:4]]}",
                    flush=True,
                )
            if step - handover in (1, 2, 5, 10, 30, 90):
                ga = [round(float(x), 3) for x in torch.quantile(act[:, g0:g1].mean(dim=1), q3g)]
                print(
                    f"[hang-policy] policy step {step - handover}: gripper command {ga}, latch closed in {int(grip._closed.sum())}/{n}, carriage opening {_opening()}",
                    flush=True,
                )
            if handover and step == handover - close_steps:
                mug_shove = torch.linalg.vector_norm((obj.data.root_pos_w.torch - mug0)[:, :2], dim=-1)
            if step == handover:
                from isaaclab.utils.math import quat_apply as _qa

                from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags as _pf

                arm_t = u.action_manager.get_term("arm_action")
                q_now = u.scene["robot"].data.joint_pos.torch[:, arm_t._joint_ids]
                q_bank = torch.tensor([bank_pose[nm] for nm in arm_t._joint_names], device=dev)
                up = _qa(obj.data.root_quat_w.torch, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3))[:, 2]
                pads = (_pf(u, "pad_object_contact") > 0.01).sum(dim=1)
                q3h = torch.tensor([0.1, 0.5, 0.9], device=dev)
                handover_state = {
                    "arm_error_to_pre_grasp_rad_max_joint_p10_median_p90": [
                        round(float(x), 4) for x in torch.quantile((q_now - q_bank).abs().max(dim=1).values, q3h)
                    ],
                    "mug_tilt_rad_p10_median_p90": [
                        round(float(x), 4) for x in torch.quantile(torch.acos(up.clamp(-1.0, 1.0)), q3h)
                    ],
                    "mug_rise_m_p10_median_p90": [
                        round(float(x), 4) for x in torch.quantile((obj.data.root_pos_w.torch - mug0)[:, 2], q3h)
                    ],
                    "pads_touching_the_mug_0_1_2": [int((pads == k).sum()) for k in range(3)],
                    "clamped": int((std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5).sum()),
                    "worlds_alive": int(alive.sum()),
                }
                print(f"[hang-policy] at the handover: {json.dumps(handover_state)}", flush=True)
            held = std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5
            threaded = branch_through_handle(u, gate["branch_base_env"], gate["branch_axis_env"], s_range)
            rise = (obj.data.root_pos_w.torch - origins)[:, 2] - z0
            latched = hung_term._succeeded.clone()
            newly = latched & live & ~ever["hung"]
            hung_step[newly] = step
            ever["held"] |= held & live
            lifted = (hang.mug_clearance(u) >= 0.04) if discovery else (rise > 0.04)
            ever["lifted"] |= lifted & held & live
            if discovery:
                attempted |= entry.entered_now & alive
                tree_exceeded |= entry.tree_outside & alive
                after_entry |= attempted & entry.tree_outside & alive
                if entry._limit is not None:
                    tilt_after_entry |= attempted & entry.tree_leaned & alive
                    slide_after_entry |= attempted & entry.tree_slid & alive
                ever["threaded"] |= entry.threaded_now & alive
                if insertion is not None:
                    deep_entry |= live & (insertion._best[:, 1] >= 1.0)
                    released_on_branch |= live & (insertion._best[:, 2] >= 1.0)
                # Freeze each world's statistics before an automatic reset replaces its mug.
                for key, value in (
                    ("drop_after_lift", carry._dropped),
                    ("retreat_10cm_after_lift", carry._retreated),
                    ("handle_travel_m", carry._path),
                    ("closest_tip_m", carry._closest),
                ):
                    last[key] = torch.where(live, value, last.get(key, value))
            else:
                ever["threaded"] |= threaded & live
            ever["hung"] |= latched & live
            pre = hang.pre_insert_keypoint_distance(u, HANG_PRE_INSERT_POSE, HANG_MUG_KEYPOINTS)
            min_pre = torch.where(live & held, torch.minimum(min_pre, pre), min_pre)
            if args_cli.per_env_out or args_cli.series_out:
                # the mug's pose in the wrist link's frame: how it sits in the hand
                qw = robot_h.data.body_quat_w.torch[:, wrist_h]
                in_q = _qmul(_qconj(qw), obj.data.root_quat_w.torch)
                in_p = _qapply(_qconj(qw), obj.data.root_pos_w.torch - robot_h.data.body_pos_w.torch[:, wrist_h])
            if args_cli.per_env_out:
                first = lifted & held & live & (hand["lift_step"] < 0)
                hand["lift_q"][first], hand["lift_p"][first] = in_q[first], in_p[first]
                hand["lift_step"][first] = float(step)
                on = held & live
                hand["last_q"][on], hand["last_p"][on] = in_q[on], in_p[on]
                hand["last_held_step"][on] = float(step)
                hand["last_held_pre"][on] = pre[on]
                hand["last_held_threaded"][on] = threaded[on]
            if args_cli.series_out and step > handover:
                p_s = obj.data.root_pos_w.torch - origins
                qi_s = _qconj(obj.data.root_quat_w.torch)
                b0_s, ax_s = _branch_frame(u, gate["branch_base_env"], gate["branch_axis_env"], p_s)
                p0_s, d_s = _qapply(qi_s, b0_s - p_s), _qapply(qi_s, ax_s)
                dy_s = torch.where(d_s[:, 1].abs() < 1e-6, torch.full_like(d_s[:, 1], 1e-6), d_s[:, 1])
                st_s = -p0_s[:, 1] / dy_s
                c_s = p0_s + st_s.unsqueeze(-1) * d_s
                slide_s = torch.linalg.vector_norm((tree.data.root_pos_w.torch - tree0)[:, :2], dim=-1)
                tq_s = tree.data.root_quat_w.torch
                # the handle loop's centre: its speed over the step, its distance to the branch, and the speed above
                # what the approach rule allows at that distance (not gated on the grasp)
                loop_b_s = p_s.new_tensor(_LOOP_CENTER_B).expand_as(p_s)
                loop_s = p_s + _qapply(obj.data.root_quat_w.torch, loop_b_s)
                tip_minus_loop_s = p0_s + s_range[1] * d_s - loop_b_s
                if loop_prev_s is None:
                    loop_prev_s = loop_s.clone()
                along_s = ((loop_s - b0_s) * ax_s).sum(dim=-1).clamp(s_range[0], s_range[1])
                loop_d_s = torch.linalg.vector_norm(loop_s - (b0_s + along_s.unsqueeze(-1) * ax_s), dim=-1)
                loop_v_s = torch.linalg.vector_norm(loop_s - loop_prev_s, dim=-1) / float(u.step_dt)
                loop_over_s = hang.approach_overspeed(
                    loop_prev_s,
                    loop_s,
                    b0_s,
                    ax_s,
                    s_range,
                    HANG_APPROACH_SPEED_FLOOR,
                    HANG_APPROACH_TIME_S,
                    float(u.step_dt),
                    HANG_APPROACH_SPEED_CAP,
                )
                loop_prev_s = loop_s.clone()
                series.append(
                    torch.stack(
                        [
                            c_s[:, 0],
                            c_s[:, 2],
                            st_s,
                            slide_s,
                            held.float(),
                            threaded.float(),
                            grip._closed.reshape(-1).float(),
                            alive.float(),
                            rise,
                            pre,
                            d_s[:, 0],
                            d_s[:, 1],
                            d_s[:, 2],
                            paid_now.sum(dim=1),
                            paid_now[:, k_hung],
                            paid_now[:, k_push] if k_push >= 0 else torch.zeros_like(rise),
                            (dones.bool() & alive).float(),
                            ((entry.tree_outside if discovery else tm.get_term("tree_toppled")) & alive).float(),
                            value_now,
                            *u.scene["robot"].data.joint_pos.torch[:, arm_term._joint_ids].unbind(dim=1),
                            *(arm_term.raw_actions * arm_term._scale + arm_term._offset).unbind(dim=1),
                            *in_p.unbind(dim=1),
                            *in_q.unbind(dim=1),
                            _pad_force_mags(u, "pad_object_contact").sum(dim=1),
                            _pad_force_mags(u, "object_tree_contact").sum(dim=1),
                            std.arm_near_clip(u, "arm_action", near_margin),
                            std.action_beyond_clip(u, "arm_action"),
                            paid_now[:, k_home_progress] if k_home_progress >= 0 else torch.zeros_like(rise),
                            hung_term._succeeded.float(),
                            paid_now[:, k_slip] if k_slip >= 0 else torch.zeros_like(rise),
                            torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1),
                            torch.linalg.vector_norm(obj.data.root_ang_vel_w.torch, dim=-1),
                            std._tilt(u, "tree"),
                            *_qapply(_qconj(tq_s), obj.data.root_pos_w.torch - tree.data.root_pos_w.torch).unbind(
                                dim=1
                            ),
                            *_qmul(_qconj(tq_s), obj.data.root_quat_w.torch).unbind(dim=1),
                            *u.scene.sensors["object_tree_contact"]
                            .data.force_matrix_w.torch.sum(dim=2)[:, 0]
                            .nan_to_num(0.0)
                            .unbind(dim=1),
                            loop_v_s,
                            loop_d_s,
                            loop_over_s,
                            *tip_minus_loop_s.unbind(dim=1),
                            act[:, g0:g1].mean(dim=1),
                            *(arm_term._cmd.unbind(dim=1) if record_cmd else ()),
                            *((arm_term._cmd_move / float(u.step_dt)).unbind(dim=1) if record_cmd_vel else ()),
                        ],
                        dim=0,
                    ).cpu()
                )
            for name in causes:
                ended_by[name] |= tm.get_term(name) & alive
            # the state each world was in on its last live step
            tree_xy = (tree.data.root_pos_w.torch - origins)[:, :2]
            for key, val in (
                ("held", held),
                ("threaded", threaded),
                ("tilt", tree_tilt(u)),
                ("pre", pre),
                ("step", torch.full((n,), float(step - handover), device=dev)),
                ("shift_placed", torch.linalg.vector_norm(tree_xy - (tree0 - origins)[:, :2], dim=-1)),
                ("shift_nominal", torch.linalg.vector_norm(tree_xy - torch.tensor(TREE_POS[:2], device=dev), dim=-1)),
            ):
                prev = last.get(key, val.clone())
                # a world that ended on this step already shows its next episode: keep the step before
                last[key] = torch.where(alive & ~dones.bool(), val, prev)
            alive &= ~dones.bool()
            if discovery:
                success_at_end = alive & hung_term._home_stable & (steps - handover >= 30)
            elif step > steps - 30:
                q_now = robot_h.data.joint_pos.torch[:, arm_term._joint_ids]
                home = torch.linalg.vector_norm(q_now - home_q, dim=-1) < HANG_HOME_TOL
                success_at_end &= alive & hung_term._holds & home

        # the first episode's reward by term: over all worlds, and split by whether the hang latched
        latched_end = hung_term._succeeded & alive
        report_reward = {"by_term_mean": {}, "by_term_mean_hung": {}, "by_term_mean_not_hung": {}}
        for k, name in enumerate(rm_.active_terms):
            report_reward["by_term_mean"][name] = round(float(paid[:, k].mean()), 2)
            if latched_end.any():
                report_reward["by_term_mean_hung"][name] = round(float(paid[latched_end, k].mean()), 2)
            if (~latched_end).any():
                report_reward["by_term_mean_not_hung"][name] = round(float(paid[~latched_end, k].mean()), 2)
        report_reward["total_mean_hung"] = (
            round(float(paid[latched_end].sum(dim=1).mean()), 1) if latched_end.any() else None
        )
        report_reward["total_mean_not_hung"] = (
            round(float(paid[~latched_end].sum(dim=1).mean()), 1) if (~latched_end).any() else None
        )
        if "hang_bonus" in rm_.active_terms and rm_.get_term_cfg("hang_bonus").weight != 0.0:
            # the one-off bonus: its weight in every world whose hang latched while its episode ran, nothing elsewhere
            bonus = paid[:, rm_.active_terms.index("hang_bonus")]
            weight = rm_.get_term_cfg("hang_bonus").weight
            report_reward["hang_bonus"] = {
                "weight": weight,
                "latched_worlds": int(latched_end.sum()),
                "latched_worlds_paid_the_weight": int(((bonus - weight).abs() < 1e-3 * abs(weight))[latched_end].sum()),
                "other_running_worlds_paid_anything": int((bonus.abs() > 1e-6)[alive & ~latched_end].sum()),
                "largest_payment": float(bonus.max()),
            }
        # the tree's path over the episode, both ways of reading it, and what a per-meter charge on each comes to
        q3_ = torch.tensor([0.1, 0.5, 0.9], device=dev)
        report_reward["tree_path"] = {}
        for label_, sel_ in (("hung", latched_end), ("not_hung", alive & ~latched_end)):
            if not sel_.any():
                continue
            row_ = {}
            for key_, val_ in (
                ("from_poses_linear_m", tree_path[0]),
                ("from_poses_turn_rad", tree_path[1]),
                ("from_poses_linear_plus_tenth_turn_m", tree_path[0] + 0.1 * tree_path[1]),
                ("from_velocity_linear_m", tree_path[2]),
                ("from_velocity_turn_rad", tree_path[3]),
                ("from_velocity_linear_plus_tenth_turn_m", tree_path[2] + 0.1 * tree_path[3]),
                ("net_slide_m", torch.linalg.vector_norm((tree.data.root_pos_w.torch - tree0)[:, :2], dim=-1)),
            ):
                row_[key_ + "_p10_median_p90_mean"] = [round(float(x), 4) for x in torch.quantile(val_[sel_], q3_)] + [
                    round(float(val_[sel_].mean()), 4)
                ]
            report_reward["tree_path"][label_] = row_
        print(f"[hang-policy] first-episode reward: {json.dumps(report_reward)}", flush=True)
        # where the mug sits against the branch at the end, in the worlds still running: the handle loop's station along
        # the branch axis, its distance from the axis, how face-on it is; and how near the arm is to its command limits
        from isaaclab.utils.math import quat_apply

        from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import ARM_JOINT_CLIP
        from isaaclab_tasks.contrib.trossen_mug_tree.mdp import _LOOP_CENTER_B, branch_frame

        pm = obj.data.root_pos_w.torch - origins
        qm = obj.data.root_quat_w.torch
        loop = pm + quat_apply(qm, torch.tensor(_LOOP_CENTER_B, device=dev).expand(n, 3))
        b0, ax = branch_frame(u, gate["branch_base_env"], gate["branch_axis_env"], pm)
        along = ((loop - b0) * ax).sum(dim=-1)
        lateral = torch.linalg.vector_norm(loop - (b0 + along.unsqueeze(-1) * ax), dim=-1)
        face_on = (quat_apply(qm, torch.tensor([0.0, 1.0, 0.0], device=dev).expand(n, 3)) * ax).sum(dim=-1).abs()
        arm = u.action_manager.get_term("arm_action")
        q_arm = u.scene["robot"].data.joint_pos.torch[:, arm._joint_ids]
        lo = torch.tensor([ARM_JOINT_CLIP[nm][0] for nm in arm._joint_names], device=dev)
        hi = torch.tensor([ARM_JOINT_CLIP[nm][1] for nm in arm._joint_names], device=dev)
        margin = torch.minimum(q_arm - lo, hi - q_arm)
        end_pre = hang.pre_insert_keypoint_distance(u, HANG_PRE_INSERT_POSE, HANG_MUG_KEYPOINTS)
        end_state = {"along": along, "lateral": lateral, "face_on": face_on, "pre_insert": end_pre}
        # the worlds that latched a hang, at the end of the run: is the mug still hanging with the arm away from it

        robot = u.scene["robot"]
        wrist = robot.find_bodies("follower_left_link_6")[0][0]
        free_end = (_pad_force_mags(u, "pad_object_contact") < 0.01).all(dim=1)
        on_tree_end = (_pad_force_mags(u, "object_tree_contact") > 0.01).any(dim=1)
        still_hung = alive & last["threaded"] & free_end & on_tree_end & (last["tilt"] < 0.17)
        wrist_to_mug = torch.linalg.vector_norm(
            robot.data.body_pos_w.torch[:, wrist] - obj.data.root_pos_w.torch, dim=-1
        )
        arm_ids = u.action_manager.get_term("arm_action")._joint_ids
        arm_to_home = torch.linalg.vector_norm(
            robot.data.joint_pos.torch[:, arm_ids] - robot.data.default_joint_pos.torch[:, arm_ids], dim=-1
        )
        mug_speed = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1)
        tree_shift = torch.linalg.vector_norm((tree.data.root_pos_w.torch - tree0)[:, :2], dim=-1)

        def _yaw(q):
            return torch.atan2(2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2))

        tree_turn = (_yaw(tree.data.root_quat_w.torch) - _yaw(tree_q0) + torch.pi).remainder(2.0 * torch.pi) - torch.pi
        tree_turn = tree_turn.abs()
        ok = ever["hung"]
        toppled = ended_by.get("tree_toppled", torch.zeros_like(ok))
        if discovery:
            recovered = tree_exceeded & alive & ~entry.tree_outside
        cls = torch.full((n,), 5, dtype=torch.long, device=dev)  # neither clamped nor threaded
        cls[last["held"] & ~last["threaded"]] = 4  # carried, not hung
        cls[~last["held"] & last["threaded"]] = 3  # released and threaded, not at rest on the tree
        cls[last["held"] & last["threaded"]] = 2  # threaded, not released
        cls[toppled] = 1
        cls[~ever["held"]] = 0
        names = [
            "never clamped",
            "tree toppled",
            "threaded but not released",
            "released and threaded, not at rest",
            "carried, not hung",
            "dropped or left",
        ]
        if args_cli.series_out:
            import numpy as np  # noqa: PLC0415

            np.savez_compressed(
                args_cli.series_out,
                series=torch.stack(series).numpy(),
                fields=np.array(
                    [
                        "cross_x",
                        "cross_z",
                        "station",
                        "tree_slide",
                        "held",
                        "threaded",
                        "latch_closed",
                        "alive",
                        "rise",
                        "pre_insert",
                        "axis_x",
                        "axis_y",
                        "axis_z",
                        "reward",
                        "reward_hung",
                        "reward_tree_push",
                        "done",
                        "tree_toppled",
                        "value",
                        *[f"joint_{i}" for i in range(len(arm_term._joint_ids))],
                        *[f"asked_{i}" for i in range(len(arm_term._joint_ids))],
                        *[f"mug_in_wrist_p{c}" for c in "xyz"],
                        *[f"mug_in_wrist_q{c}" for c in "xyzw"],
                        "pad_force",
                        "mug_tree_force",
                        "near_clip",
                        "beyond_clip",
                        "reward_home_progress",
                        "hang_latched",
                        "reward_slip",
                        "mug_speed",
                        "mug_spin",
                        "tree_tilt",
                        *[f"mug_in_tree_p{c}" for c in "xyz"],
                        *[f"mug_in_tree_q{c}" for c in "xyzw"],
                        *[f"tree_on_mug_f{c}" for c in "xyz"],
                        "loop_speed",
                        "loop_distance",
                        "loop_overspeed",
                        *[f"tip_minus_loop_{c}" for c in "xyz"],
                        "gripper_raw_mean",
                        *[f"cmd_{i}" for i in range(len(arm_term._joint_ids)) if record_cmd],
                        *[f"cmd_vel_{i}" for i in range(len(arm_term._joint_ids)) if record_cmd_vel],
                    ]
                ),
                step_dt=float(u.step_dt),
                hung=ok.cpu().numpy(),
                outcome=cls.cpu().numpy(),
                outcome_names=np.array(names),
                tree_mass=tree_mass0.cpu().numpy(),
            )
        if args_cli.per_env_out:
            per_env = {
                "outcome_names": names,
                "handover_step": handover,
                "step_dt": float(u.step_dt),
                "outcome": cls,
                "hung": ok,
                "alive": alive,
                "mug_start_xy": (mug0 - origins)[:, :2],
                "mug_start_yaw": _yaw(mug_q0),
                "tree_start_xy": (tree0 - origins)[:, :2],
                "tree_start_yaw": _yaw(tree_q0),
                "tree_mass": tree_mass0,
                "tree_mu_min": tree_mu0_min,
                "mug_mu_mean": mug_mu0.mean(dim=1),
                "robot_mu_max": robot_mu0.max(dim=1).values,
                "joint_stiffness": robot.data.joint_stiffness.torch,
                "success_at_end": success_at_end,
                "joint_damping": robot.data.joint_damping.torch,
                "hung_step": hung_step,
                "min_pre": torch.where(torch.isfinite(min_pre), min_pre, torch.full_like(min_pre, -1.0)),
                "end_along": along,
                "end_lateral": lateral,
                "end_face_on": face_on,
                "end_pre": end_pre,
                "end_mug_pos": pm,
                "end_arm_q": q_arm,
                "end_margin": margin,
                **{f"hand_{k}": v for k, v in hand.items()},
            }
            if discovery:
                per_env.update(
                    thread_attempt=attempted,
                    thread_then_topple=after_entry,
                    tree_limit_exceeded=tree_exceeded,
                    tree_recovered=recovered,
                    stable_hang_at_end=alive & hung_term._stable,
                    drop_after_lift=last["drop_after_lift"],
                    retreat_10cm_after_lift=last["retreat_10cm_after_lift"],
                    handle_travel_m=last["handle_travel_m"],
                    closest_tip_m=torch.where(torch.isfinite(last["closest_tip_m"]), last["closest_tip_m"], -1.0),
                )
            if discovery and entry._limit is not None:
                per_env.update(tilt_limit_after_entry=tilt_after_entry, slide_limit_after_entry=slide_after_entry)
            if insertion is not None:
                per_env.update(deep_entry=deep_entry, released_on_branch=released_on_branch)
            with open(args_cli.per_env_out, "w") as f:
                json.dump({k: (v.tolist() if torch.is_tensor(v) else v) for k, v in per_env.items()}, f)
        scored = group != -2 if levels is None else torch.ones_like(alive)
        report = {
            "checkpoint": args_cli.checkpoint,
            "num_envs": n,
            "scored_worlds": int(scored.sum()),
            "policy_steps": step_count,
            "success_at_end": int((success_at_end & scored).sum()),
            "motion": audit.report() if audit is not None else {},
            "placement_fraction_of_the_tasks_own": placement_frac,
            "teacher_labels": bool(args_cli.teacher_labels),
            "levels": {},
        }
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
        print(f"[hang-policy] physics: {json.dumps(report['physics'])}", flush=True)
        if delay0 is not None:
            report["hung_by_command_delay_substeps"] = {
                int(d): [int((ok & (delay0 == d)).sum()), int((delay0 == d).sum())]
                for d in sorted(set(delay0.tolist()))
            }
            print(
                f"[hang-policy] hung by command delay in substeps [n, of]: {report['hung_by_command_delay_substeps']}",
                flush=True,
            )
        report["first_episode_reward"] = report_reward
        report["control_step_wall_ms_under_the_policy"] = round(1000.0 * step_wall / max(step_count, 1), 3)
        print(
            f"[hang-policy] control step wall time under the policy: {report['control_step_wall_ms_under_the_policy']} ms over {step_count} steps, {n} worlds",
            flush=True,
        )
        for g in sorted(set(group.tolist())):
            m = group == g
            row = {
                "worlds": int(m.sum()),
                "hung": int((ok & m).sum()),
                "success_at_end": int((success_at_end & m).sum()),
                "ever_clamped": int((ever["held"] & m).sum()),
                "ever_lifted": int((ever["lifted"] & m).sum()),
                "ever_threaded": int((ever["threaded"] & m).sum()),
                "ended_early": {
                    name: int((flag & m).sum()) for name, flag in ended_by.items() if int((flag & m).sum())
                },
                "not_hung": {
                    names[c]: int(((cls == c) & m & ~ok).sum()) for c in range(6) if int(((cls == c) & m & ~ok).sum())
                },
            }
            if discovery:
                row["thread_attempt"] = int((attempted & m).sum())
                row["thread_then_topple"] = int((after_entry & m).sum())
                if entry._limit is not None:
                    row["tilt_limit_after_entry"] = int((tilt_after_entry & m).sum())
                    row["slide_limit_after_entry"] = int((slide_after_entry & m).sum())
                row["tree_limit_exceeded"] = int((tree_exceeded & m).sum())
                row["tree_recovered"] = int((recovered & m).sum())
                row["stable_hang_at_end"] = int((alive & hung_term._stable & m).sum())
                if insertion is not None:
                    row["deep_entry"] = int((deep_entry & m).sum())
                    row["released_on_branch"] = int((released_on_branch & m).sum())
                lifted = m & torch.isfinite(last["closest_tip_m"])
                for key in ("drop_after_lift", "retreat_10cm_after_lift"):
                    row[key] = int((last[key] & lifted).sum())
                for key in ("handle_travel_m", "closest_tip_m"):
                    row[key + "_median"] = round(float(torch.quantile(last[key][lifted], 0.5)), 4) if lifted.any() else None
            if levels is None:
                row["motion"] = report["motion"]
            q3t = torch.tensor([0.1, 0.5, 0.9], device=dev)
            tm_ = toppled & m
            if tm_.any():
                # the last live step of the worlds the tree limit ended: when, which limit, and what the mug was doing
                q = lambda v: [round(float(x), 4) for x in torch.quantile(v[tm_].float(), q3t)]  # noqa: E731
                row["tree_toppled_worlds"] = {
                    "policy_seconds_p10_median_p90": [round(x * float(u.step_dt), 2) for x in q(last["step"])],
                    "mug_clamped": int((last["held"] & tm_).sum()),
                    "threaded_before": int((ever["threaded"] & tm_).sum()),
                    "tilt_past_the_limit": int(((last["tilt"] > 0.15) & tm_).sum()),
                    "tree_tilt_rad_p10_median_p90": q(last["tilt"]),
                    "tree_slide_from_its_placement_m_p10_median_p90": q(last["shift_placed"]),
                    "tree_slide_from_the_nominal_spot_m_p10_median_p90": q(last["shift_nominal"]),
                    "mug_to_pre_insert_m_p10_median_p90": q(last["pre"]),
                }
            row["tree_at_the_start_by_outcome"] = {}
            for label, sel_t in (("hung", ok & m), ("tree toppled", toppled & m & ~ok)):
                if sel_t.any():
                    row["tree_at_the_start_by_outcome"][label] = {
                        key + "_p10_median_p90": [round(float(x), 3) for x in torch.quantile(val[sel_t], q3t)]
                        for key, val in (
                            ("mass_kg", tree_mass0),
                            ("collider_friction_min", tree_mu0_min),
                            ("collider_friction_max", tree_mu0_max),
                            ("placement_from_nominal_m", tree_off0),
                        )
                    }
            if handover:
                row["mug_moved_in_the_handover_m_p10_median_p90"] = [
                    round(float(x), 4) for x in torch.quantile(mug_shove[m], torch.tensor([0.1, 0.5, 0.9], device=dev))
                ]
            t = hung_step[ok & m].float() * float(u.step_dt)
            if t.numel():
                row["seconds_to_hung_p10_median_p90"] = [
                    round(float(x), 2) for x in torch.quantile(t, torch.tensor([0.1, 0.5, 0.9], device=dev))
                ]
            d = min_pre[m & torch.isfinite(min_pre)]
            if d.numel():
                row["closest_to_pre_insert_m_p10_median_p90"] = [
                    round(float(x), 4) for x in torch.quantile(d, torch.tensor([0.1, 0.5, 0.9], device=dev))
                ]
            if (ok & m).any():
                q3 = torch.tensor([0.1, 0.5, 0.9], device=dev)
                sel = ok & m & alive
                row["hung_worlds_at_end"] = {
                    "ended_early_after_the_latch": int((ok & m & ~alive).sum()),
                    "still_hanging_arm_off": int((still_hung & ok & m).sum()),
                }
                if sel.any():
                    for key, val in (
                        ("mug_height_m", pm[:, 2]),
                        ("wrist_to_mug_m", wrist_to_mug),
                        ("arm_to_home_rad", arm_to_home),
                        ("mug_speed_m_s", mug_speed),
                        ("tree_tilt_rad", last["tilt"]),
                        ("tree_shift_m", tree_shift),
                        ("tree_turn_rad", tree_turn),
                    ):
                        row["hung_worlds_at_end"][key + "_p10_median_p90"] = [
                            round(float(x), 4) for x in torch.quantile(val[sel], q3)
                        ]
                    row["hung_worlds_at_end"]["arm_within_0p1_rad_of_home"] = int((arm_to_home[sel] < 0.1).sum())
                    q_end = robot.data.joint_pos.torch[:, arm_ids][sel]
                    q_home = robot.data.default_joint_pos.torch[:, arm_ids][sel]
                    row["hung_worlds_at_end"]["arm_minus_home_per_joint_rad_median"] = [
                        round(float(x), 3) for x in (q_end - q_home).median(dim=0).values
                    ]
                    arm_t = u.action_manager.get_term("arm_action")
                    asked = (arm_t.raw_actions * arm_t._scale + arm_t._offset)[sel]
                    row["hung_worlds_at_end"]["policy_target_minus_home_per_joint_rad_median"] = [
                        round(float(x), 3) for x in (asked - q_home).median(dim=0).values
                    ]
                    row["hung_worlds_at_end"]["arm_target_minus_home_per_joint_rad_median"] = [
                        round(float(x), 3)
                        for x in (robot.data.joint_pos_target.torch[:, arm_ids][sel] - q_home).median(dim=0).values
                    ]
            stuck = m & alive & ~ok & last["held"]
            if stuck.any():
                q3 = torch.tensor([0.1, 0.5, 0.9], device=dev)
                row["carried_not_hung_at_end"] = {
                    key: [round(float(x), 4) for x in torch.quantile(val[stuck], q3)] for key, val in end_state.items()
                }
                row["carried_not_hung_at_end"]["joint_margin_to_clip_rad_median"] = [
                    round(float(x), 3) for x in margin[stuck].median(dim=0).values
                ]
                row["carried_not_hung_at_end"]["arm_joints_median"] = [
                    round(float(x), 3) for x in q_arm[stuck].median(dim=0).values
                ]
            label = {-1: table_start, -2: "practice"}[g] if levels is None else f"{g:g}"
            report["levels"][label] = row
            print(f"[hang-policy] start {label}: {json.dumps(row)}", flush=True)
        if feed is not None:
            report["pose_feed"] = feed.report()
            print(f"[hang-policy] pose feed: {json.dumps(report['pose_feed'])}", flush=True)
        if runtimes is not None:
            report["runtime_bundle"] = {
                "bundle": args_cli.runtime_bundle,
                "start_from_the_bundle_default_pose_max_abs": rt_start,
                "max_abs_raw_action_vs_the_scripted_handover": rt_worst["handover"],
                "max_abs_raw_action_vs_the_checkpoint_policy_on_sim_observations": rt_worst["policy"],
            }
            print(f"[hang-policy] runtime in the loop: {json.dumps(report['runtime_bundle'])}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
