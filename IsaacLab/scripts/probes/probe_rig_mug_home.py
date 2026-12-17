# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Score one simulated mug slide or lift from home per world. A reset always ends that world's trial.

For the final 30 ticks the mug must remain within 5 cm. A slide also requires a quiet, upright mug
on the table and the arm back at home. A slow lift requires a physical clamp below the lip.
The grip style is logged separately. The teacher can also be checked
from the practice reset with --pregrasp or with exploration enabled using --stochastic.
With --runtime_bundle the exported student drives the simulation from joint readings alone.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

TASKS = (
    "IsaacContrib-Slide-Mug-Trossen-Std-v0",
    "IsaacContrib-Slide-Mug-Trossen-Std-Distill-Play-v0",
    "IsaacContrib-Lift-Mug-Trossen-Plant-Play-v0",
    "IsaacContrib-Lift-Mug-Trossen-Plant-Distill-Play-v0",
)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", choices=TASKS, required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--policy", choices=("own", "teacher"), default="own")
parser.add_argument("--runtime_bundle")
parser.add_argument("--pregrasp", action="store_true", help="Lift teacher from its open practice pose.")
parser.add_argument("--stochastic", action="store_true", help="Sample lift PPO actions for diagnosis only.")
placement = parser.add_mutually_exclusive_group()
placement.add_argument("--placement_scale", type=float)
placement.add_argument("--mug_xy_m", type=float, help="Draw the mug's x and y independently within ±this many metres")
parser.add_argument("--solver", default="icf")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--out", type=Path, required=True)
os.environ.setdefault("TROSSEN_RAILS", "1")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

if not any(arg.startswith("physics=") for arg in sys.argv[1:]):
    sys.argv.append("physics=newton")
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args
if (args_cli.pregrasp or args_cli.stochastic) and args_cli.task != "IsaacContrib-Lift-Mug-Trossen-Plant-Play-v0":
    parser.error("--pregrasp and --stochastic are for the lift PPO teacher only")


def load_runtimes(bundle, braked, n):
    # Use the implementation that shipped with the model, including its history and command profile.
    path = Path(bundle) / "vision_student_runtime.py"
    spec = importlib.util.spec_from_file_location("bundle_vision_student_runtime", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kwargs = {"profiled": True} if braked else {}
    return [module.VisionStudentRuntime(bundle, device="cpu", **kwargs) for _ in range(n)]


def evaluate(env, agent_cfg, braked):
    import numpy as np
    import torch
    from rig_motion_audit import MotionAudit
    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs, load_rsl_rl_checkpoint
    from isaaclab_tasks.contrib.trossen_mug_lift import mdp, rig_pick

    u = env.unwrapped
    n = u.num_envs
    horizon = int(u.max_episode_length) - 1  # do not step into the time-limit reset
    if n < 1 or horizon < mdp.SUCCESS_HOLD_STEPS:
        raise ValueError("Need at least one world and a full final hold window")
    distilled = agent_cfg.class_name == "DistillationRunner"
    if args_cli.policy == "teacher" and not distilled:
        parser.error("--policy teacher selects the teacher tower of a distillation task")
    if args_cli.runtime_bundle and (not distilled or args_cli.policy != "own"):
        parser.error("--runtime_bundle requires a distillation task and --policy own")
    torch.backends.cuda.matmul.allow_tf32 = False
    env_w = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = DistillationRunner if distilled else OnPolicyRunner
    runner = runner_cls(env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=u.device)
    load_rsl_rl_checkpoint(runner, args_cli.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    if args_cli.policy == "teacher":
        policy = runner.alg.teacher

    robot, mug = u.scene["robot"], u.scene["object"]
    arm_ids = u.action_manager.get_term("arm_action")._joint_ids
    command = u.command_manager.get_term("object_pose")
    slide = args_cli.task.startswith("IsaacContrib-Slide-")
    pickup = "pickup" in u.reward_manager.active_terms and not slide
    delivery = u.reward_manager.get_term_cfg("delivery" if slide else "pickup").func if slide or pickup else None

    def at_goal(grip):
        distance, tilt = command._compute_error()
        near = distance < mdp.SUCCESS_POS_THRESHOLD
        if grip is not None:
            return near & grip.lifted
        if not slide:
            return near & mdp.clamp_grasp(u, threshold=0.01)
        # The same table, speed and return gates as the slide delivery reward.
        dq = robot.data.joint_pos.torch[:, arm_ids] - robot.data.default_joint_pos.torch[:, arm_ids]
        return (
            near
            & (tilt < mdp.SUCCESS_TILT_THRESHOLD)
            & (mug.data.root_pos_w.torch[:, 2] - u.scene.env_origins[:, 2] < 0.06)
            & (torch.linalg.vector_norm(mug.data.root_lin_vel_w.torch, dim=1) < 0.05)
            & (torch.linalg.vector_norm(dq, dim=1) < 0.15)
            & (torch.linalg.vector_norm(robot.data.joint_vel.torch[:, arm_ids], dim=1) < 0.5)
        )

    runtimes = None
    if args_cli.runtime_bundle:
        runtimes = load_runtimes(args_cli.runtime_bundle, braked, n)
        joints = runtimes[0].spec["joints"]
        joint_ids = [robot.joint_names.index(name) for name in joints["names"]]
        zero_vel = np.zeros(len(joint_ids), dtype=np.float32)
        start = robot.data.joint_pos.torch[:, joint_ids].cpu().numpy()
        start_error = float(np.abs(start - np.asarray(joints["default_pos"])).max())
        worst = 0.0

    alive = torch.ones(n, device=u.device, dtype=torch.bool)
    success = alive.clone()
    ever_placed = torch.zeros_like(alive)
    if pickup:
        events = {k: torch.zeros_like(alive) for k in ("both_inside", "wall_grasp", "outside_grasp", "lifted")}
        closest = torch.full((n,), torch.inf, device=u.device)
        lowest = torch.full_like(closest, torch.inf)
        withdrew = torch.zeros_like(alive)
        ever_clamped = torch.zeros_like(alive)
    obs = env_w.get_observations()
    audit = MotionAudit(u)
    with torch.inference_mode():
        for step in range(horizon):
            action = policy(obs, stochastic_output=True) if args_cli.stochastic else policy(obs)
            targets = None
            if runtimes is not None:
                jp = robot.data.joint_pos.torch[:, joint_ids].cpu().numpy()
                raw = action.cpu().numpy().copy()
                targets = np.zeros((n, 6), dtype=np.float32)
                for i in np.flatnonzero(alive.cpu().numpy()):
                    result = runtimes[i].step({}, jp[i], zero_vel)
                    if result["phase"] != "policy":
                        raise ValueError("Mug trials run from home without a handover")
                    targets[i] = result["arm_targets"]
                    error = np.abs(result["raw_action"] - raw[i]).max()
                    if not np.isfinite(error):
                        raise ValueError(f"Non-finite action in world {i} at step {step}")
                    worst = max(worst, float(error))
                    raw[i] = result["raw_action"]
                action = torch.as_tensor(raw, device=u.device)
            obs, _, dones, _ = env_w.step(action)
            audit.observe(alive, targets)
            alive = alive & ~dones.bool()
            grip = None
            if slide:
                ever_placed |= alive & delivery._ever_placed
            elif pickup:
                pads = rig_pick.pad_positions(u)
                grip = rig_pick.grip_state(u, pads=pads)
                # An empty approach that reverses by 3 cm after reaching the last 8 cm above the rim.
                height = pads[:, :, 2].mean(dim=1) - rig_pick.MUG_RIM_HEIGHT
                lowest = torch.minimum(lowest, height)
                ever_clamped |= alive & grip.clamped
                withdrew |= alive & ~ever_clamped & (lowest < 0.08) & (height > lowest + 0.03)
                closest = torch.where(alive, torch.minimum(closest, grip.distance), closest)
                events["both_inside"] |= alive & grip.both_inside
                events["wall_grasp"] |= alive & grip.clamped & grip.straddling
                events["outside_grasp"] |= alive & grip.clamped & grip.outside
                events["lifted"] |= alive & grip.lifted
            if step >= horizon - mdp.SUCCESS_HOLD_STEPS:
                success &= alive & at_goal(grip)

    report = {
        "task": args_cli.task,
        "checkpoint": args_cli.checkpoint,
        "policy": args_cli.policy,
        "placement_scale": args_cli.placement_scale,
        "mug_xy_m": args_cli.mug_xy_m,
        "seed": args_cli.seed,
        "solver": args_cli.solver,
        "worlds": n,
        "steps": horizon,
        "ended_early": int((~alive).sum()),
        "success_at_end": int(success.sum()),
        "motion": audit.report(),
    }
    if delivery is not None and not torch.equal(success, alive & delivery._stable):
        raise RuntimeError("Training and independent final-hold evaluation disagree")
    if pickup:
        report.update(
            start="pregrasp" if args_cli.pregrasp else "home",
            stochastic=args_cli.stochastic,
            ever_clamped=int(ever_clamped.sum()),
            withdrew_before_grasp=int(withdrew.sum()),
            both_grasp_types=int((events["wall_grasp"] & events["outside_grasp"]).sum()),
        )
        report.update({f"ever_{key}": int(flag.sum()) for key, flag in events.items()})
        finite = closest[torch.isfinite(closest)]
        report["closest_grasp_median_m"] = float(finite.median()) if finite.numel() else None
        # Lift has no upright requirement. Show tilt for completed deliveries separately.
        with torch.inference_mode():
            tilt = torch.rad2deg(command._compute_error()[1][success])
        report["held_tilt_median_deg"] = float(tilt.median()) if tilt.numel() else None
    if slide:
        report["ever_placed"] = int(ever_placed.sum())
        report["placed_at_end"] = int((alive & (delivery.stage == 1)).sum())
    if runtimes is not None:
        report["runtime_bundle"] = {
            "bundle": args_cli.runtime_bundle,
            "start_from_the_bundle_default_pose_max_abs": start_error,
            "max_abs_raw_action_vs_the_handover": 0.0,
            "max_abs_raw_action_vs_the_checkpoint_policy_on_sim_observations": worst,
        }
    return report


def main():
    import gymnasium as gym

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        if args_cli.placement_scale is not None:
            from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import placement_fraction

            placement_fraction(env_cfg, args_cli.placement_scale)
        if args_cli.mug_xy_m is not None:
            shift = args_cli.mug_xy_m
            if not math.isfinite(shift) or shift < 0:
                parser.error("--mug_xy_m must be a finite non-negative distance")
            env_cfg.events.reset_object_position.params["pose_range"].update(x=(-shift, shift), y=(-shift, shift))
        env_cfg.curriculum = None
        env_cfg.observations.policy.enable_corruption = False
        if getattr(env_cfg.observations, "student", None) is not None:
            env_cfg.observations.student.enable_corruption = False
        for name in ("randomize_arm_start", "reset_arm_grasp_bank", "reset_arm_clamp_bank", "reset_held_start"):
            if name == "reset_arm_grasp_bank" and args_cli.pregrasp:
                env_cfg.events.reset_arm_grasp_bank.params.update(bank_fraction=1.0, alpha_min=1.0, alpha_max=1.0)
                continue
            if getattr(env_cfg.events, name, None) is not None:
                setattr(env_cfg.events, name, None)
        braked = getattr(env_cfg.actions.arm_action, "cmd_brake", False)
        from isaaclab_tasks.utils.rig_motion import check_training_motion

        check_training_motion(env_cfg, args_cli.checkpoint)
        if braked and args_cli.runtime_bundle:
            for action in (env_cfg.actions.arm_action, env_cfg.actions.gripper_action):
                action.goal_time_periods = (3.0, 3.0)
        env = gym.make(args_cli.task, cfg=env_cfg)
        try:
            report = evaluate(env, agent_cfg, braked)
        finally:
            env.close()
        output = json.dumps(report, indent=2, allow_nan=False)
        args_cli.out.parent.mkdir(parents=True, exist_ok=True)
        args_cli.out.write_text(output + "\n")
        print(output)


if __name__ == "__main__":
    main()
