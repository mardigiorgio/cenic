# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate one complete episode per world on the Trossen LBM tasks.

The only control sources are the frozen PPO actor and (for a passive scene check)
the rig's default home position. A physics refinement preserves the command period,
controller, delay in seconds, materials, solver and initial placement.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True)
parser.add_argument("--solver", default="icf")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--substeps", type=int, help="Override physics resolution after checking the saved controller")
parser.add_argument("--trace", type=Path, help="Save scene poses and actions in compressed NumPy format")
parser.add_argument("--trace_worlds", type=int, default=8)
parser.add_argument("--sample", action="store_true", help="Sample the saved PPO distribution for diagnostics")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--board_mass_kg", type=float, help="Fruit Transfer only. Test one fixed mass, scaling inertia with it."
)
parser.add_argument("--video", action="store_true", help="Record world zero alongside the JSON report")
parser.add_argument("--wandb_project", help="Optionally log this evaluation and its video as a separate W&B run")
parser.add_argument("--seconds", type=float, help="Short diagnostic horizon, never reported as a full success")
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--checkpoint", type=Path)
source.add_argument("--settle", action="store_true", help="No training, hold the arm at home to inspect the fixture")
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args, hydra_args = setup_preset_cli(parser)
if args.num_envs < 1 or args.trace_worlds < 1:
    parser.error("Use a positive number of worlds")
if args.seconds is not None and not (math.isfinite(args.seconds) and args.seconds > 0):
    parser.error("--seconds must be a positive duration")
if args.board_mass_kg is not None and not (
    "FruitTransfer" in args.task and math.isfinite(args.board_mass_kg) and args.board_mass_kg > 0
):
    parser.error("--board_mass_kg needs a positive finite mass and a FruitTransfer scene")
if args.wandb_project and not (args.video and args.checkpoint):
    parser.error("--wandb_project requires --checkpoint and --video")
if args.video:
    os.environ["S2R_DEV_VIDEO"] = "1"
    os.environ["S2R_DEV_VIDEO_NUM_ENVS"] = str(args.num_envs)
    args.visualizer = ["newton"]
if args.sample and not args.checkpoint:
    parser.error("--sample requires --checkpoint")
if args.sample:
    os.environ["S2R_MEAN_ACTION_ENVS"] = "0"
sys.argv = [sys.argv[0]] + hydra_args


def log_video(report, path):
    """Keep fixed-policy evaluation separate from changing-policy training clips."""
    import wandb

    variant = "sample" if args.sample else "mean"
    k = report["motion"]["decimation"]
    name = f"{args.task.split('-')[1]}-{args.checkpoint.stem}-{variant}-{args.solver}-k{k}"
    with wandb.init(
        project=args.wandb_project,
        job_type="evaluation",
        name=name,
        config={
            key: report[key]
            for key in ("task", "checkpoint", "seed", "solver", "motion", "worlds", "sampled", "steps", "mass_kg")
        },
    ) as run:
        logged = {"video": wandb.Video(str(path), format="mp4", caption=name)}
        logged.update({f"Metrics/{key}": value for key, value in report["metrics"].items()})
        logged.update(
            {key: report[key] for key in ("successes", "success_rate", "faults", "full_episode") if key in report}
        )
        logged["motion_audit_passed"] = report["motion_audit"]["passed"]
        run.log(logged)
        return run.url


def main():
    import gymnasium as gym
    import numpy as np
    import torch
    from rig_motion_audit import MotionAudit
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_lbm.geometry import check_geometry
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice
    from isaaclab_tasks.utils.rig_motion import check_training_motion, motion_contract

    checkpoint_sha = None
    if args.checkpoint:
        checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        profile = json.loads(args.checkpoint.with_name("rig_motion.json").read_text())
        task = json.loads(args.checkpoint.with_name("run.json").read_text())["task"]
        if task != args.task:
            raise ValueError(f"Checkpoint task {task} does not match {args.task}")
        os.environ["LBM_SUBSTEPS"] = str(profile["decimation"])
    cfg, train = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    if args.checkpoint:
        check_training_motion(cfg, args.checkpoint)
    if args.board_mass_kg is not None:
        from isaaclab.managers import EventTermCfg, SceneEntityCfg

        from isaaclab_tasks.contrib.trossen_lbm import oxo
        from isaaclab_tasks.contrib.trossen_mug_lift import mdp

        scale = args.board_mass_kg / oxo.MASS_KG
        cfg.events.board_mass = EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("object", body_names=".*"),
                "operation": "scale",
                "mass_distribution_params": (scale, scale),
                "recompute_inertia": True,
            },
        )
    if args.substeps is not None:
        if args.substeps < 3 or args.substeps % 3:
            parser.error("--substeps must be a positive multiple of three")
        cfg.sim.dt = 1 / (30 * args.substeps)
        cfg.sim.render_interval = cfg.decimation = args.substeps
    motion = motion_contract(cfg)
    frames = math.ceil(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation))
    if args.seconds:
        frames = min(frames, max(1, round(args.seconds / (cfg.sim.dt * cfg.decimation))))
    if args.video:
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

        clip_dir = args.output.with_suffix(".video")
        cfg.video_recorders = [VideoRecorderCfg(output_dir=str(clip_dir), video_length=frames)]
    with launch_simulation(cfg, args):
        apply_solver_choice(cfg, args.solver)
        env = gym.make(args.task, cfg=cfg)
        try:
            u = env.unwrapped
            dev = u.device
            geometry = check_geometry(u.scene)
            vec = RslRlVecEnvWrapper(env)
            if args.checkpoint:
                runner = OnPolicyRunner(
                    vec, filter_unsupported_rsl_rl_kwargs(train.to_dict()), log_dir=None, device=dev
                )
                runner.load(str(args.checkpoint), load_cfg={"actor": True})
                policy = runner.get_inference_policy(device=dev)
            else:
                idle = torch.zeros(args.num_envs, u.action_manager.total_action_dim, device=dev)

                def policy(obs):
                    return idle

            n = args.num_envs
            steps = frames
            torch.manual_seed(args.seed)
            full = steps == u.max_episode_length
            obs = vec.get_observations()
            audit = MotionAudit(u)
            alive = torch.ones(n, dtype=torch.bool, device=dev)
            is_pour = "PourHang" in args.task
            term = u.reward_manager.get_term_cfg("lifted" if is_pour else "task").func
            samples = torch.zeros_like(term.sample[:, 1:])
            success = torch.zeros_like(alive)
            hang_final = torch.zeros(n, 10, dtype=torch.bool, device=dev) if is_pour else None
            faults = torch.zeros_like(alive)
            joint_ids = u.action_manager.get_term("arm_action")._joint_ids
            start = {k: obj.data.root_pos_w.torch.clone() for k, obj in u.scene.rigid_objects.items()}
            initial = hashlib.sha256()
            masses = {}
            for name, obj in sorted(u.scene.rigid_objects.items()):
                mass = obj.data.body_mass.torch.reshape(n, -1).sum(dim=1)
                if not torch.allclose(mass, mass[:1].expand_as(mass)):
                    raise ValueError(f"{name} mass varied between worlds")
                masses[name] = float(mass[0])
                initial.update(name.encode("utf-8"))
                initial.update(obj.data.root_pos_w.torch.cpu().numpy().tobytes())
                initial.update(obj.data.root_quat_w.torch.cpu().numpy().tobytes())
            if args.board_mass_kg and not math.isclose(args.board_mass_kg, masses["object"], rel_tol=1e-5):
                raise ValueError("Requested board mass did not reach the simulator")
            initial.update(u.scene["robot"].data.joint_pos.torch.cpu().numpy().tobytes())
            displacements = {k: torch.zeros(n, device=dev) for k in start}
            trace = {}

            def capture(key, values):
                trace.setdefault(key, []).append(values[: args.trace_worlds].detach().clone())

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                for _ in range(steps):
                    act = policy(obs, stochastic_output=True) if args.sample else policy(obs)
                    if args.trace:
                        for k, obj in u.scene.rigid_objects.items():
                            capture(
                                k,
                                torch.cat(
                                    (
                                        obj.data.root_pos_w.torch - u.scene.env_origins,
                                        obj.data.root_quat_w.torch,
                                        obj.data.root_lin_vel_w.torch,
                                        obj.data.root_ang_vel_w.torch,
                                    ),
                                    dim=1,
                                ),
                            )
                        capture("q", u.scene["robot"].data.joint_pos.torch)
                        capture("actions", act)
                        capture("alive", alive)
                        capture("counters", term.sample[:, 1:])
                        capture("grip", u.action_manager.get_term("gripper_action")._closed)
                        capture("arm", u.scene["robot"].data.joint_pos.torch[:, joint_ids])
                        fingers = u.scene["robot"]
                        if not trace.get("pads"):
                            ids = [
                                fingers.find_bodies(f"follower_left_gripper_{side}")[0][0] for side in ("left", "right")
                            ]
                        capture(
                            "pads",
                            torch.cat(
                                (
                                    fingers.data.body_pos_w.torch[:, ids] - u.scene.env_origins[:, None],
                                    fingers.data.body_quat_w.torch[:, ids],
                                ),
                                dim=-1,
                            ),
                        )
                    obs, _, done, _ = vec.step(act)
                    audit.observe(alive)
                    done = done.bool()
                    faults |= alive & u.reset_terminated
                    live = alive & ~done
                    readings = torch.where(done[:, None], term.finished[:, 1:], term.sample[:, 1:])
                    samples[alive] = readings[alive]
                    if is_pour:
                        hang = u.reward_manager.get_term_cfg("hung").func
                        seen = torch.where(done[:, None], hang.finished, hang._episode)
                        hang_final[alive] = seen[alive]
                        achieved = seen[:, 4]
                    else:
                        achieved = readings[:, term.names.index("success_rate")] > 0.5
                    success[alive] = achieved[alive]
                    for k, obj in u.scene.rigid_objects.items():
                        distance = torch.linalg.vector_norm(obj.data.root_pos_w.torch - start[k], dim=1)
                        displacements[k] = torch.maximum(displacements[k], torch.where(live, distance, 0.0))
                    alive &= ~done
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            metrics = dict(zip(term.names, samples.float().mean(dim=0).tolist(), strict=True))
            if is_pour:
                for i, name in enumerate(
                    (
                        "thread_attempt",
                        "thread_then_topple",
                        "hang_success",
                        "hung_and_home",
                        "tree_limit_exceeded",
                        "tree_recovered",
                        "tilt_limit_after_entry",
                        "slide_limit_after_entry",
                    ),
                    2,
                ):
                    metrics[name] = float(hang_final[:, i].float().mean())
            # A failed motion audit still needs its trace for diagnosis. Preserve
            # the failure exit after saving the data and flag the entire batch.
            violation = None
            try:
                motion_result = dict(passed=True, **audit.report())
            except RuntimeError as err:
                violation = err
                motion_result = {"passed": False, "error": str(err)}
            report = {
                "task": args.task,
                "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                "checkpoint_sha256": checkpoint_sha,
                "initial_pose_sha256": initial.hexdigest(),
                "mass_kg": masses,
                **geometry,
                "seed": args.seed,
                "worlds": n,
                "solver": args.solver,
                "motion": motion,
                "sampled": args.sample,
                "steps": steps,
                "full_episode": full,
                "seconds": seconds,
                "faults": int(faults.sum()),
                "metrics": metrics,
                "motion_audit": motion_result,
                "max_motion_m": {k: float(t.max()) for k, t in displacements.items()},
            }
            if full and args.checkpoint:
                report.update(
                    successes=int((success & ~faults).sum()),
                    success_rate=float((success & ~faults).float().mean()),
                    # Indexed by world so matching trials can be compared even
                    # without a pose trace. Faults never count as success.
                    outcomes="".join(
                        "!" if f else "+" if s else "-" for s, f in zip(success.tolist(), faults.tolist(), strict=True)
                    ),
                )
            if args.trace:
                args.trace.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    args.trace,
                    **{k: torch.stack(v).cpu().numpy() for k, v in trace.items()},
                    outcome=(success & ~faults).cpu().numpy(),
                    faults=faults.cpu().numpy(),
                    names=np.array(term.names),
                    final=samples.cpu().numpy(),
                )
            if args.video:
                clip = clip_dir / "clip_0000.mp4"
                if not clip.is_file() or not clip.stat().st_size:
                    raise RuntimeError(f"Missing video at {clip}")
                report["video"] = str(clip)
                if args.wandb_project:
                    report["wandb"] = log_video(report, clip)
            data = json.dumps(report, indent=2, allow_nan=False)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(data + "\n")
            print(data)
            if violation is not None:
                raise violation
        finally:
            env.close()


if __name__ == "__main__":
    main()
