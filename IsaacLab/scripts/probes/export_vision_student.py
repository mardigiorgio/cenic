# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a vision student for the rig and PROVE the deployment contract against the sim.

Writes ``<out>/policy.pt`` (TorchScript, CPU) and ``<out>/spec.json`` (joint order and
defaults, action scales/offsets/clips, the goal command, camera order and size, the
student's term order and history), then rolls the SIM policy out for a few episodes
while feeding the same raw camera frames and joint readings through
``scripts/deploy/vision_student_runtime.py`` and asserts the runtime's actions match the
sim policy's step by step. Augmentation, observation noise and the action delay are
switched off for the comparison (the rig supplies the real versions). Kit first.

  ../.venv/bin/python scripts/probes/export_vision_student.py \\
      --task IsaacContrib-Slide-Mug-Trossen-DistillVision-v0 --load_run <run> --checkpoint model_1699.pt \\
      --out logs/deploy/slide_student
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=140)
parser.add_argument("--tol", type=float, default=1e-3)
parser.add_argument(
    "--rig_standard",
    action="store_true",
    help="a rig-standard student (trossen_rig_student.sh): the task keeps its own physics step and command limiter; the spec also carries the latched gripper, the loop settings the policy was trained under (deploy) and the move that hands over to the policy (handover), the runtime module is copied into the bundle, and the contract check also holds the runtime's joint targets and gripper state to the sim action terms'",
)
parser.add_argument(
    "--handover_s",
    type=float,
    default=0.0,
    help="--rig_standard: length of the move before the policy acts [s] (the from-home evaluation's)",
)
parser.add_argument(
    "--approach_q",
    type=float,
    nargs="+",
    default=None,
    help="--rig_standard: arm joints of the handover's waypoints, six per waypoint",
)
parser.add_argument(
    "--approach_s",
    type=float,
    nargs="+",
    default=None,
    help="--rig_standard: time of the line to each waypoint, then to the action anchor",
)
parser.add_argument(
    "--handover_gripper", type=float, default=0.0, help="--rig_standard: the gripper's raw action during the handover"
)
parser.add_argument(
    "--fresh_handover",
    action="store_true",
    help="--rig_standard: the policy starts as at an episode start after the handover",
)
parser.add_argument(
    "--goal_time_periods",
    type=float,
    default=3.0,
    help="--rig_standard: the firmware goal time the rig loop sends, in control periods; must lie in the trained bracket",
)
parser.add_argument(
    "--seconds",
    type=float,
    default=None,
    help="--rig_standard: length of a rig trial, handover included [s] (default: the task's episode length)",
)
args_cli, extra = parser.parse_known_args()
os.environ.setdefault("TROSSEN_RAILS", "1")  # the rig with rails, the trained world
if "physics=newton" not in extra:
    extra.append("physics=newton")
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    filter_unsupported_rsl_rl_kwargs,
    load_rsl_rl_checkpoint,
)

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_slide import visual_dr  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy"))
from vision_student_runtime import VisionStudentRuntime  # noqa: E402


def _velocity_caps() -> dict:
    """The sim2real servo caps, read from the task config after Kit is up."""
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import S2R_VELOCITY_CAPS

    return dict(S2R_VELOCITY_CAPS)


BOUNDARY = (1.0 / 90.0, 3)


def _plain(x):
    return x.detach().cpu().tolist() if torch.is_tensor(x) else x


def main() -> int:
    # Full fp32 on both sides of the comparison: TF32 convolutions on the GPU policy
    # would otherwise differ from the CPU runtime at the 1e-2 level for reasons that have
    # nothing to do with the observation contract.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 3
    apply_solver_choice(env_cfg, args_cli.solver)
    from isaaclab_tasks.utils.rig_motion import check_training_motion, motion_contract

    run_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run)
    check_training_motion(env_cfg, os.path.join(run_dir, args_cli.checkpoint))
    braked = getattr(env_cfg.actions.arm_action, "cmd_brake", False)
    if braked:
        if not args_cli.rig_standard or args_cli.goal_time_periods != 3 or args_cli.steps < 1:
            raise SystemExit("A braked rig needs --rig_standard, three firmware periods and a contract check")
        profile = motion_contract(env_cfg)
        trained_periods = env_cfg.actions.arm_action.goal_time_periods
        for action in (env_cfg.actions.arm_action, env_cfg.actions.gripper_action):
            action.goal_time_periods = (3.0, 3.0)
    if not args_cli.rig_standard:
        env_cfg.sim.dt, env_cfg.decimation = BOUNDARY
        env_cfg.sim.render_interval = BOUNDARY[1]
        for name, cap in _velocity_caps().items():
            env_cfg.scene.robot.actuators[name].velocity_limit_sim = cap
    # The contract check compares raw inputs: no augmentation, no noise, no action delay.
    if getattr(env_cfg.observations, "student", None) is not None:
        env_cfg.observations.student.enable_corruption = False
    env_cfg.observations.policy.enable_corruption = False
    for cam in ("cam_high", "cam_low", "cam_wrist"):
        grp = getattr(env_cfg.observations, cam, None)
        if grp is not None:
            for key in ("color_gain", "contrast", "brightness", "shift_px", "noise_std"):
                grp.image.params[key] = 0.0
    for name in ("arm_action", "gripper_action"):
        term = getattr(env_cfg.actions, name)
        if hasattr(term, "max_delay"):
            term.min_delay = term.max_delay = 0
            term.lag_beta_range = (1.0, 1.0)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    kwargs = filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict())
    runner_cls = DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner
    runner = runner_cls(env, kwargs, log_dir=None, device=agent_cfg.device)
    load_rsl_rl_checkpoint(runner, os.path.join(run_dir, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    model = runner.alg.get_policy()
    u = env.unwrapped
    om, am, robot = u.observation_manager, u.action_manager, u.scene["robot"]

    # ---------------------------------------------------------------- export
    os.makedirs(args_cli.out, exist_ok=True)
    # Invalidate any previous pass before replacing the model in an existing directory.
    if braked and os.path.exists(os.path.join(args_cli.out, "spec.json")):
        os.remove(os.path.join(args_cli.out, "spec.json"))
    jit_model = torch.jit.script(model.as_jit().to("cpu"))
    jit_model.save(os.path.join(args_cli.out, "policy.pt"))

    group = list(model.obs_groups)[0]  # the model's 1D observation group ("student" or "policy")
    student_terms = []
    joint_ids = None
    for name, dim, cfg in zip(om.active_terms[group], om._group_obs_term_dim[group], om._group_obs_term_cfgs[group]):
        student_terms.append({"name": name, "dim": int(np.prod(dim)) // max(cfg.history_length, 1)})
        asset_cfg = (cfg.params or {}).get("asset_cfg")
        if asset_cfg is not None and name == "joint_pos":
            joint_ids = asset_cfg.joint_ids
    history_length = int(om._group_obs_term_cfgs[group][0].history_length)
    if joint_ids is None or isinstance(joint_ids, slice):
        joint_ids = list(range(robot.num_joints))
    joint_ids = [int(i) for i in _plain(joint_ids)]
    joint_names = [robot.joint_names[i] for i in joint_ids]

    actions = {}
    offset = 0
    for term_name in am.active_terms:
        term = am.get_term(term_name)
        d = term.action_dim
        scale = term._scale[0] if torch.is_tensor(term._scale) else torch.full((d,), float(term._scale))
        off = term._offset[0] if torch.is_tensor(term._offset) else torch.full((d,), float(term._offset))
        clip = term._clip[0] if getattr(term, "_clip", None) is not None else torch.tensor([[-np.inf, np.inf]] * d)
        actions[term_name.replace("_action", "")] = {
            "joint_names": list(term._joint_names),
            "slice": [offset, offset + d],
            "scale": _plain(scale),
            "offset": _plain(off),
            "clip": _plain(clip),
            "relative_step": float(getattr(term.cfg, "relative_step", 0.0)),
        }
        if getattr(term.cfg, "binary", False):
            actions[term_name.replace("_action", "")]["binary"] = {
                "open": float(term.cfg.binary_open),
                "close": float(term.cfg.binary_close),
                "latch_open": float(term.cfg.binary_latch),
                "latch_close": None if term.cfg.binary_latch_close is None else float(term.cfg.binary_latch_close),
            }
        offset += d
    const = next(
        (c for c in om._group_obs_term_cfgs[group] if getattr(c.func, "__name__", "") == "constant_target"), None
    )
    if const is not None:
        command = torch.tensor(const.params["target"])
    else:
        command_term = u.command_manager.get_term("object_pose")
        command = getattr(command_term, "nominal_command_b", command_term.command)[0]
    cams = list(getattr(model, "obs_groups_2d", []))  # a state-only policy (the reach) has no image groups
    caps = _velocity_caps()
    # the brackets this policy was trained under, read off the config it was exported with
    arm_term = env_cfg.actions.arm_action
    gains = getattr(env_cfg.events, "arm_gains", None)
    actuation_dr = {
        "action_delay_control_steps": [int(getattr(arm_term, "min_delay", 0)), int(getattr(arm_term, "max_delay", 0))],
        "first_order_lag_beta": list(getattr(arm_term, "lag_beta_range", (1.0, 1.0))),
        "kp_scale": list(gains.params["stiffness_distribution_params"]) if gains is not None else [1.0, 1.0],
        "kd_scale": list(gains.params["damping_distribution_params"]) if gains is not None else [1.0, 1.0],
    }
    actuators, cap_per_joint = {}, [None] * len(joint_names)
    for gname, acfg in env_cfg.scene.robot.actuators.items():
        members = [n for n in joint_names if any(re.fullmatch(e, n) for e in acfg.joint_names_expr)]
        if not members:
            continue
        cap = float(caps.get(gname, acfg.velocity_limit_sim))
        actuators[gname] = {
            "joints": members,
            "stiffness": float(acfg.stiffness),
            "damping": float(acfg.damping),
            "effort_limit": float(acfg.effort_limit_sim),
            "velocity_cap_rad_s": cap,
        }
        for n in members:
            cap_per_joint[joint_names.index(n)] = cap
    cam0 = getattr(env_cfg.scene, cams[0]) if cams else None
    base_pos = robot.data.root_pos_w.torch[0] - u.scene.env_origins[0]
    spec = {
        "task": args_cli.task,
        "load_run": args_cli.load_run,
        "checkpoint": args_cli.checkpoint,
        "control_hz": 1.0 / u.step_dt,
        "obs_groups_1d": list(model.obs_groups),
        "obs_groups_2d": cams,
        "image": {
            "width": int(visual_dr.OUT_W) if cams else 0,
            "height": int(visual_dr.OUT_H) if cams else 0,
            "crop": {c: list(visual_dr.TABLE_CROP.get(c, (0.0, 0.0, 1.0, 1.0))) for c in cams},
            "render": [int(cam0.width), int(cam0.height)] if cam0 else [0, 0],
            "layout": "table box crop, area-resize to width x height, rgb/255 minus per-channel mean, CHW",
        },
        "student_terms": student_terms,
        "history_length": history_length,
        "joints": {
            "names": joint_names,
            "default_pos": _plain(robot.data.default_joint_pos.torch[0, joint_ids]),
            "default_vel": _plain(robot.data.default_joint_vel.torch[0, joint_ids]),
        },
        "action_dim": int(am.total_action_dim),
        "raw_action_clip": 6.0,
        "actions": actions,
        "command": _plain(command),
        "command_frame": "robot base frame (x, y, z, qx, qy, qz, qw); the base sits at the env origin",
        "robot_base_pos_env": _plain(base_pos),
        "robot_base_quat_xyzw": _plain(robot.data.root_quat_w.torch[0]),
        "servo_velocity_caps_rad_s": _velocity_caps(),
        # The actuation the policy was trained against, for the rig's own controller: the
        # sim's nominal PD gains per actuator group, the DR brackets they were drawn from,
        # and the joint velocity cap the deploy loop must enforce on its commanded targets.
        "actuators": actuators,
        "velocity_cap_per_joint_rad_s": cap_per_joint,
        "actuation_dr": actuation_dr,
    }
    if args_cli.rig_standard:
        import shutil

        lo, hi = trained_periods if braked else arm_term.goal_time_periods
        if not lo <= args_cli.goal_time_periods <= hi:
            raise SystemExit(
                f"--goal_time_periods {args_cli.goal_time_periods} is outside the trained bracket {(lo, hi)}"
            )
        if not braked and abs(float(arm_term.cmd_lead) - 0.3) > 1e-9:
            raise SystemExit(f"the rig loop's lead clamp is 0.3 rad; this task trained with {arm_term.cmd_lead}")
        # the rig loop's per-joint command caps, number for number: the arm's are the limiter's speed cap the policy
        # was trained under; the carriages' command is not shaped in the task, so their cap is one the loop never meets
        n_arm = len(spec["actions"]["arm"]["joint_names"])
        spec["velocity_cap_per_joint_rad_s"] = [float(arm_term.cmd_vel_cap)] * n_arm + [10.0] * (
            len(spec["joints"]["names"]) - n_arm
        )
        trial_s = float(u.max_episode_length_s) + (args_cli.handover_s if braked else 0.0)
        seconds = trial_s if args_cli.seconds is None else args_cli.seconds
        delay_range = getattr(arm_term, "delay_range_s", None)
        spec["deploy"] = {
            "acc_cap": float(arm_term.cmd_acc_cap),
            "acc_from_motion": bool(getattr(arm_term, "cmd_acc_from_motion", False)),
            "goal_time_periods": float(args_cli.goal_time_periods),
            "goal_time_periods_trained": [float(lo), float(hi)],
            "command_delay_s_trained": [float(v) for v in delay_range]
            if delay_range
            else getattr(arm_term, "delay_s", None),
            "seconds": seconds,
            "gripper": "policy",
            "hold_if_gripper_closed": True,
        }
        if braked:
            hard = am.get_term("arm_action")._cmd_hard
            if hard.shape[1:] != (6, 2) or not torch.equal(hard, hard[:1].expand_as(hard)):
                raise ValueError("Expected the same hard limits on six arm joints in every world")
            # Version the action map together with its limiter. Old runtimes that only
            # understand top-level actions must not silently send unprofiled goals.
            spec["command_profile"] = dict(
                profile, lower=_plain(hard[0, :, 0]), upper=_plain(hard[0, :, 1]), actions=spec.pop("actions")
            )
            spec["deploy"]["command_source"] = "runtime"
            spec["deploy"]["acc_from_motion"] = False
            shutil.copy(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy", "rig_command_profile.py"),
                os.path.join(args_cli.out, "rig_command_profile.py"),
            )
        if args_cli.handover_s > 0.0:
            if (args_cli.approach_q is None) != (args_cli.approach_s is None):
                raise SystemExit("--approach_q and --approach_s go together")
            pts = (
                []
                if args_cli.approach_q is None
                else np.asarray(args_cli.approach_q, dtype=float).reshape(-1, 6).tolist()
            )
            segs = [] if args_cli.approach_s is None else [float(x) for x in args_cli.approach_s]
            if pts and len(segs) != len(pts) + 1:
                raise SystemExit("one --approach_s time per waypoint and one for the last line")
            spec["handover"] = {
                "seconds": float(args_cli.handover_s),
                "waypoints_arm_q": pts,
                "segment_seconds": segs,
                "gripper_raw": float(args_cli.handover_gripper),
                "fresh": bool(args_cli.fresh_handover),
            }
        shutil.copy(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy", "vision_student_runtime.py"),
            os.path.join(args_cli.out, "vision_student_runtime.py"),
        )
    with open(os.path.join(args_cli.out, "spec.json"), "w") as f:
        json.dump(spec, f, indent=1)
    print(f"[export] wrote {args_cli.out}/policy.pt and spec.json")
    print(f"[export] student terms {student_terms}, history {history_length}")
    print(f"[export] joints {joint_names}")
    print(f"[export] actions {json.dumps({k: (v['joint_names'], v['slice']) for k, v in actions.items()})}")

    # ---------------------------------------------------------------- contract check
    runtimes = [
        VisionStudentRuntime(args_cli.out, device="cpu", profiled=braked, _export_check=True)
        for _ in range(u.num_envs)
    ]
    for rt in runtimes:
        # the check runs the task's own episode, where the policy acts from the first step
        rt._handover = None
        rt.reset()
    arm_action, grip_action = am.get_term("arm_action"), am.get_term("gripper_action")
    seen_goal = {}
    if args_cli.rig_standard and float(arm_action.cfg.cmd_vel_cap) > 0.0:
        # the sim's arm targets as they enter the command limiter: what the runtime's targets must equal
        limit = arm_action._limit_command

        def _limit_and_keep(goal):
            seen_goal["arm"] = goal.clone()
            cmd = limit(goal)
            if braked:
                seen_goal["cmd"] = cmd.clone()
                if bool(arm_action._cmd_fault.any()):
                    raise RuntimeError("Invalid simulated arm command")
            return cmd

        arm_action._limit_command = _limit_and_keep
    obs = env.get_observations()
    worst = 0.0
    worst_target, latch_mismatch, latch_changes, latch_prev = 0.0, 0, 0, None
    worst_command = 0.0
    worst_gripper = 0.0
    steps_done = 0
    with torch.inference_mode():
        for t in range(args_cli.steps):
            a_sim = policy(obs)
            jp = robot.data.joint_pos.torch[:, joint_ids].cpu().numpy()
            jv = robot.data.joint_vel.torch[:, joint_ids].cpu().numpy()
            frames = {c: u.scene.sensors[c].data.output["rgb"].detach().cpu().numpy() for c in cams}
            outs = []
            for i, rt in enumerate(runtimes):
                raw_in = {c: frames[c][i].astype(np.uint8) for c in frames}
                if t < 3 and i == 0 and cams:
                    # component diagnostics on the first steps: where does a mismatch live?
                    # (observe() pushes history, so snapshot and restore the runtime state)
                    snap = (
                        {k: (v.clone() if v is not None else None) for k, v in rt._history.items()},
                        rt.last_action.clone(),
                    )
                    obs_1d, obs_2d = rt.observe(raw_in, jp[i], jv[i])
                    rt._history, rt.last_action = snap
                    e1 = float((obs_1d[0].to(u.device) - obs[group][i]).abs().max())
                    e2 = {c: float((obs_2d[k][0].to(u.device) - obs[c][i]).abs().max()) for k, c in enumerate(cams)}
                    d1 = int(obs[group].shape[1])
                    print(
                        f"[export] step {t} env 0: proprio dim {int(obs_1d.shape[1])} vs sim {d1}, "
                        f"max err {e1:.2e}; images {e2}; sim frame dtype {frames[cams[0]].dtype} "
                        f"shape {frames[cams[0]].shape[1:]}"
                    )
                out = rt.step(raw_in, jp[i], jv[i])
                err = float(np.abs(out["raw_action"] - a_sim[i].cpu().numpy()).max())
                if t < 3 and i == 0 and cams:
                    print(f"[export] step {t} env 0: action err {err:.2e}")
                if not np.isfinite(err):
                    raise ValueError("Non-finite action in export verification")
                worst = max(worst, err)
                outs.append(out)
            # Compare inference above. Drive both stateful limiters with identical raw
            # actions so small CPU/GPU inference differences cannot accumulate across steps.
            if braked:
                a_sim = torch.as_tensor(np.stack([o["raw_action"] for o in outs]), device=u.device)
            obs, _, dones, _ = env.step(a_sim)
            if args_cli.rig_standard:
                if "arm" in seen_goal:
                    key = "arm_goal" if braked else "arm_targets"
                    rt_goal = torch.as_tensor(np.stack([o[key] for o in outs]), device=u.device)
                    if braked:
                        target = torch.as_tensor(np.stack([o["arm_targets"] for o in outs]), device=u.device)
                        worst_command = max(worst_command, float((target - seen_goal["cmd"]).abs().max()))
                    worst_target = max(worst_target, float((rt_goal - seen_goal["arm"]).abs().max()))
                if getattr(grip_action.cfg, "shared_gripper", False):
                    rt_grip = torch.as_tensor(np.stack([o["gripper_targets"] for o in outs]), device=u.device)
                    error = (rt_grip - grip_action._gripper_goal).abs().max()
                    if not torch.isfinite(error):
                        raise RuntimeError("Non-finite gripper target error")
                    worst_gripper = max(worst_gripper, float(error))
                if getattr(grip_action.cfg, "binary", False):
                    live = ~(dones > 0)
                    sim_closed = grip_action._closed.reshape(-1).bool()
                    rt_closed = torch.as_tensor([bool(o["gripper_closed"]) for o in outs], device=u.device)
                    latch_mismatch += int(((sim_closed != rt_closed) & live).sum())
                    if latch_prev is not None:
                        latch_changes += int(((sim_closed != latch_prev) & live).sum())
                    latch_prev = sim_closed.clone()
            steps_done = t + 1
            if bool((dones > 0).any()):
                if not braked:
                    break
                for i in (dones > 0).flatten().nonzero().flatten().tolist():
                    runtimes[i].reset()
    ok = worst <= args_cli.tol
    print(
        f"[export] contract check over {steps_done} steps x {u.num_envs} envs: "
        f"max |runtime - sim| = {worst:.2e} ({'PASS' if ok else 'FAIL'}, tol {args_cli.tol:.0e})"
    )
    spec["contract_check"] = {"steps": steps_done, "envs": u.num_envs, "max_abs_action_error": worst, "pass": ok}
    if args_cli.rig_standard:
        # the targets follow the raw actions through the action scale, so they share the raw actions' tolerance
        scale_max = float(torch.as_tensor(arm_action._scale).abs().max())
        ok_target = "arm" in seen_goal and worst_target <= args_cli.tol * max(scale_max, 1.0)
        ok_latch = latch_mismatch == 0
        print(
            f"[export] arm targets vs the sim's (as they enter the command limiter): max |runtime - sim| = {worst_target:.2e} rad"
            f" ({'PASS' if ok_target else 'FAIL'}); gripper latch: {latch_mismatch} mismatched env-steps"
            f" ({'PASS' if ok_latch else 'FAIL'}), {latch_changes} changes of state seen"
        )
        spec["contract_check"].update(
            {
                "max_abs_arm_target_error_rad": worst_target,
                "gripper_latch_mismatches": latch_mismatch,
                "gripper_latch_changes_seen": latch_changes,
            }
        )
        ok = ok and ok_target and ok_latch
        if getattr(grip_action.cfg, "shared_gripper", False):
            spec["contract_check"]["max_abs_gripper_target_error_m"] = worst_gripper
            ok = ok and worst_gripper <= 1e-6
        if braked:
            print(f"[export] max post-limiter arm command error {worst_command:.2e} rad")
            spec["contract_check"]["max_abs_command_error_rad"] = worst_command
            ok = ok and worst_command <= 2e-5 and steps_done == args_cli.steps
        spec["contract_check"]["pass"] = ok
    with open(os.path.join(args_cli.out, "spec.json"), "w") as f:
        json.dump(spec, f, indent=1)
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
