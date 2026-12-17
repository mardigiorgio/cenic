# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL training logic for the unified reinforcement learning entrypoint."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata as metadata
import logging
import os
import platform
import time
from datetime import datetime

from packaging import version

from isaaclab.app import add_launcher_args

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.common import (
    CHECKPOINT_SELECTORS,
    add_common_train_args,
    apply_env_overrides,
    apply_video_recording,
    configure_io_descriptors,
    create_isaaclab_env,
    dump_train_configs,
    enable_cameras_for_video,
    resolve_checkpoint_selector,
    scoped_torch_backend_flags,
    set_hydra_args,
    validate_distributed_device,
    wrap_training_capture,
    write_run_manifest,
)

import isaaclab_tasks  # noqa: F401

logger = logging.getLogger(__name__)

RSL_RL_VERSION = "5.0.1"

# PLACEHOLDER: Extension template (do not remove this comment)
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401


def _actor_of(runner):
    return getattr(runner.alg, "_raw_actor", None) or getattr(runner.alg, "actor", None)


def _set_actor_std(actor, vals: list[float]) -> list[str]:
    """Write a scalar or per-dimension std into every Gaussian head of ``actor``."""
    import torch

    hit = []
    for mod in actor.modules():
        for attr, is_log in (("log_std_param", True), ("std_param", False)):
            if hasattr(mod, attr):
                p = getattr(mod, attr)
                with torch.no_grad():
                    v = torch.tensor(vals, device=p.device, dtype=p.dtype)
                    v = v.expand_as(p) if v.numel() == 1 else v.reshape(p.shape)
                    p.copy_(torch.log(v) if is_log else v)
                hit.append(attr)
    return hit


def _zero_actor_output(actor) -> tuple[int, ...]:
    import torch
    import torch.nn as nn

    last = [m for m in actor.modules() if isinstance(m, nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
    return tuple(last.weight.shape)


def apply_actor_init(runner, agent_cfg) -> None:
    """Exploration init of the actor: the cfg's ``init_std_per_dim`` / ``zero_init_output``
    (fresh runs only), then the launch-time overrides ``RSL_RESET_STD=<v[,v...]>`` (also
    after a resume: a checkpoint's learned std otherwise overrides the cfg) and
    ``RSL_ZERO_INIT_POLICY_HEAD=1``."""
    actor = _actor_of(runner)
    if actor is None:  # a Distillation runner trains a student, not an actor: nothing to initialise
        return
    model_cfg = getattr(agent_cfg, "actor", None)
    dist = getattr(model_cfg, "distribution_cfg", None)
    per_dim = getattr(dist, "init_std_per_dim", None)
    if per_dim and not agent_cfg.resume:
        print(f"[INFO] init_std_per_dim: set actor std to {list(per_dim)} ({_set_actor_std(actor, list(per_dim))})")
    if getattr(model_cfg, "zero_init_output", False) and not agent_cfg.resume:
        print(f"[INFO] zero_init_output: zeroed actor output layer {_zero_actor_output(actor)}")
    if os.environ.get("RSL_RESET_STD"):
        vals = [float(v) for v in os.environ["RSL_RESET_STD"].split(",")]
        print(f"[INFO] RSL_RESET_STD: set actor std to {vals} ({_set_actor_std(actor, vals)})")
    if os.environ.get("RSL_ZERO_INIT_POLICY_HEAD", "0") == "1" and not agent_cfg.resume:
        print(f"[INFO] RSL_ZERO_INIT_POLICY_HEAD: zeroed actor output layer {_zero_actor_output(actor)}")


def attach_std_from_env_attr(runner, env) -> None:
    """``RSL_STD_FROM_ENV_ATTR=<attr>:<std at 0>:<std at 1>``: pin the actor's action std to a stage in [0, 1] that the
    task's curriculum keeps on the env under ``attr``, read once per learning iteration. The task then narrows the
    exploration noise at the pace it sets for itself (by success), not by the clock."""
    import math

    from isaaclab_rl.rsl_rl.utils import std_from_stage

    spec = os.environ.get("RSL_STD_FROM_ENV_ATTR")
    dist = getattr(_actor_of(runner), "distribution", None)
    if not spec or dist is None or not hasattr(dist, "std_range"):
        return
    attr, at_zero, at_one = spec.split(":")
    base = env.unwrapped

    def apply() -> None:
        std = std_from_stage(float(getattr(base, attr, 0.0)), float(at_zero), float(at_one))
        dist.std_range[0], dist.std_range[1] = std, std
        dist.log_std_range[0], dist.log_std_range[1] = math.log(std), math.log(std)

    apply()
    print(f"[INFO] RSL_STD_FROM_ENV_ATTR: {spec} (std now {dist.std_range[1]:.3f})")
    original_log = runner.logger.log

    def log_then_read(it, *args, **kwargs):
        result = original_log(it, *args, **kwargs)
        apply()
        return result

    runner.logger.log = log_then_read


def attach_teacher_adapter(runner, env, num_iterations: int | None = None) -> None:
    """What a distillation task may put between its teacher and its student, each read from an optional method of
    the env cfg:

    - ``teacher_adapter(env)``: each rollout step's stored teacher actions are ``adapter(teacher, obs)`` instead of
      the teacher's own, evaluated on the env's state before that step.
    - ``teacher_driven_fraction()``: that share of the episodes (drawn at each episode's first step) is stepped with
      the stored teacher action under the student's own action noise, in place of the student's action.
    - ``final_learning_rate()``: the learning rate goes geometrically from the algorithm's own to this over
      ``num_iterations`` updates.
    """
    import torch

    alg = runner.alg
    u = env.unwrapped
    if not hasattr(alg, "teacher"):
        return
    make = getattr(u.cfg, "teacher_adapter", None)
    adapter = make(u) if make is not None else None
    fraction = float(u.cfg.teacher_driven_fraction()) if hasattr(u.cfg, "teacher_driven_fraction") else 0.0
    lr_end = u.cfg.final_learning_rate() if hasattr(u.cfg, "final_learning_rate") else None
    if adapter is not None or fraction > 0.0:
        original_act = alg.act
        drives = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)

        def act(obs):
            actions = original_act(obs)
            if adapter is not None:
                alg.transition.privileged_actions = adapter(alg.teacher, obs)
            if fraction > 0.0:
                fresh = u.episode_length_buf == 0
                drives[fresh] = torch.rand(int(fresh.sum()), device=u.device) < fraction
                with torch.no_grad():
                    noise = actions - alg.student(obs)
                actions = torch.where(drives.unsqueeze(1), alg.transition.privileged_actions + noise, actions)
                alg.transition.actions = actions
            return actions

        alg.act = act
        alg.teacher_drives = drives
        print(
            f"[INFO] distillation of {type(u.cfg).__name__}: the student's targets come from "
            f"{type(adapter).__name__ if adapter is not None else 'the teacher'}; the teacher drives {fraction:g} of the episodes"
        )
    if lr_end is not None and num_iterations:
        original_update = alg.update
        lr_start = float(alg.optimizer.param_groups[0]["lr"])
        state = {"updates": 0}

        def update():
            progress = min(state["updates"] / max(num_iterations - 1, 1), 1.0)
            for group in alg.optimizer.param_groups:
                group["lr"] = lr_start * (lr_end / lr_start) ** progress
            state["updates"] += 1
            return original_update()

        alg.update = update
        print(f"[INFO] distillation learning rate {lr_start:g} -> {lr_end:g} over {num_iterations} iterations")


def attach_std_ceiling_schedule(runner) -> None:
    """``RSL_STD_CEILING_SCHEDULE=<std>@<iteration>,...``: move the ceiling of the actor's action std over the run
    (linear between the knots, by the runner's own iteration count, so a resumed run continues the same schedule).
    Exploration wide enough to find a task also covers for what the mean action does alone, which is what runs at
    deployment; lowering the ceiling late in a run trains the mean under the noise it will be deployed with. The
    ceiling never goes below the distribution's floor. ``RSL_STD_FLOOR_SCHEDULE`` moves the floor the same way; the
    same schedule for both pins the std to it, so the noise of every stage of the run is set and not learned."""
    import math

    from isaaclab_rl.rsl_rl.utils import std_bounds_at

    schedule = os.environ.get("RSL_STD_CEILING_SCHEDULE")
    floor_schedule = os.environ.get("RSL_STD_FLOOR_SCHEDULE")
    dist = getattr(_actor_of(runner), "distribution", None)
    if not schedule or dist is None or not hasattr(dist, "std_range"):
        return

    def apply(iteration: int) -> None:
        floor, ceiling = std_bounds_at(iteration, dist.std_range[0], schedule, floor_schedule)
        dist.std_range[0], dist.std_range[1] = floor, ceiling
        dist.log_std_range[0], dist.log_std_range[1] = math.log(floor), math.log(ceiling)

    apply(runner.current_learning_iteration)
    print(
        f"[INFO] RSL_STD_CEILING_SCHEDULE: {schedule}, RSL_STD_FLOOR_SCHEDULE: {floor_schedule}"
        f" (std range now {dist.std_range[0]:.3f} to {dist.std_range[1]:.3f})"
    )
    original_log = runner.logger.log

    def log_then_schedule(it, *args, **kwargs):
        result = original_log(it, *args, **kwargs)
        apply(int(it) + 1)
        return result

    runner.logger.log = log_then_schedule


def attach_video_upload(runner, log_dir: str) -> None:
    """Upload every finished recorder clip under ``<log_dir>/videos`` to W&B, once, at the
    iteration it was found. rsl_rl 5.4.1's ``WandbSummaryWriter.save_video`` exists but no
    runner code path calls it, so ``--video --logger wandb`` recorded clips locally only.
    The recorder closes clips synchronously inside ``env.step`` (moviepy/ffmpeg), so any
    file present when the runner logs an iteration is complete."""
    import pathlib

    writer = getattr(getattr(runner, "logger", None), "writer", None)
    if writer is None or not hasattr(writer, "save_video"):
        return
    video_dir = pathlib.Path(log_dir) / "videos"
    original_log = runner.logger.log

    def log_with_videos(it, *args, **kwargs):
        result = original_log(it, *args, **kwargs)
        if video_dir.is_dir():
            for clip in sorted(video_dir.glob("**/*.mp4")):
                try:
                    writer.save_video(clip, int(it))
                except Exception as exc:  # noqa: BLE001 -- never let an upload kill training
                    print(f"[WARNING] video upload failed for {clip.name}: {exc}")
        return result

    runner.logger.log = log_with_videos


def _apply_solver_choice(env_cfg, choice: str) -> None:
    """Apply --solver onto the *resolved* Newton solver cfg."""
    # imported lazily so that isaaclab_rl does not depend on isaaclab_tasks at import time
    from isaaclab_tasks.utils.physics_presets import PHYSICS_SOLVER_CHOICES

    physics = getattr(getattr(env_cfg, "sim", None), "physics", None)
    solver_cfg = getattr(physics, "solver_cfg", None)
    if solver_cfg is None or not hasattr(solver_cfg, "backend"):
        raise ValueError(
            f"--solver={choice} requires the Newton MuJoCo-Warp backend, but the resolved physics "
            f"cfg ({type(physics).__name__}) has no MJWarpSolverCfg. "
            "Add 'physics=newton_mjwarp' to the command line."
        )
    for field, value in PHYSICS_SOLVER_CHOICES[choice].items():
        setattr(solver_cfg, field, value)
    print(f"[INFO] --solver={choice} -> {PHYSICS_SOLVER_CHOICES[choice]}")


def _check_rsl_rl_version() -> str:
    """Check that the installed RSL-RL version is supported."""
    installed_version = metadata.version("rsl-rl-lib")
    if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
        if platform.system() == "Windows":
            cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
        else:
            cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
        print(
            f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
            f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
            f"\n\n\t{' '.join(cmd)}\n"
        )
        raise SystemExit(1)
    return installed_version


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse RSL-RL training arguments."""
    from isaaclab.utils.string import list_intersection, string_to_callable

    from isaaclab_tasks.utils import setup_preset_cli
    from isaaclab_tasks.utils.physics_presets import PHYSICS_SOLVER_CHOICES

    parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
    add_common_train_args(
        parser,
        agent_default="rsl_rl_cfg_entry_point",
        agent_help="Name of the RL agent configuration entry point.",
    )
    parser.add_argument(
        "--external_callback",
        default=None,
        help="Fully qualified path to an externally defined callback.",
    )
    parser.add_argument(
        "--solver",
        default=None,
        choices=sorted(PHYSICS_SOLVER_CHOICES),
        help="Newton solver variant (requires physics=newton_mjwarp).",
    )
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)
    args_cli, remaining_args = setup_preset_cli(parser, argv, agent_library="rsl_rl")
    enable_cameras_for_video(args_cli)

    remaining_args_env_registration = None
    if args_cli.external_callback:
        external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
        remaining_args_env_registration = external_callback_function()

    set_hydra_args(list_intersection(remaining_args, remaining_args_env_registration))
    return args_cli


def run(argv: list[str]) -> None:
    """Train an RSL-RL agent while restoring the caller's Torch backend settings."""
    args_cli = _parse_args(argv)
    with scoped_torch_backend_flags(
        cuda_matmul_allow_tf32=True,
        cudnn_allow_tf32=True,
        cudnn_deterministic=False,
        cudnn_benchmark=False,
    ):
        _run(args_cli)


def _run(args_cli: argparse.Namespace) -> None:
    """Execute RSL-RL training with parsed arguments."""
    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.envs import DirectMARLEnvCfg
    from isaaclab.utils.seed import configure_seed

    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        filter_unsupported_rsl_rl_kwargs,
        handle_deprecated_rsl_rl_cfg,
        load_rsl_rl_checkpoint,
    )

    from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config

    installed_version = _check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)

    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        if args_cli.solver is not None:
            _apply_solver_choice(env_cfg, args_cli.solver)
        agent_cfg.max_iterations = (
            args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
        )

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        env_cfg.seed = agent_cfg.seed
        validate_distributed_device(args_cli)

        if args_cli.distributed:
            global_rank = int(os.getenv("RANK", "0"))
            agent_cfg.device = env_cfg.sim.device

            seed = agent_cfg.seed + global_rank
            env_cfg.seed = seed
            agent_cfg.seed = seed

        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        print(f"[INFO] Logging experiment in directory: {log_root_path}")
        log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        print(f"Exact experiment name requested from command line: {log_dir}")
        if agent_cfg.run_name:
            log_dir += f"_{agent_cfg.run_name}"
        log_dir = os.path.join(log_root_path, log_dir)
        write_run_manifest(
            log_dir,
            library="rsl_rl",
            task=args_cli.task,
            metadata={"agent": args_cli.agent},
        )

        configure_io_descriptors(env_cfg, args_cli, logger)
        env_cfg.log_dir = log_dir
        apply_video_recording(env_cfg, log_dir, args_cli)

        env = create_isaaclab_env(
            args_cli.task,
            env_cfg,
            args_cli,
            convert_marl_to_single_agent=isinstance(env_cfg, DirectMARLEnvCfg),
        )

        if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
            if args_cli.checkpoint in CHECKPOINT_SELECTORS:
                resume_path = resolve_checkpoint_selector(
                    log_root_path,
                    args_cli.checkpoint,
                    library="rsl_rl",
                    task=args_cli.task,
                    checkpoint_pattern=r"model_.*\.pt",
                    metadata={"agent": args_cli.agent},
                )
            else:
                resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        loading = agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation"
        braked = getattr(getattr(getattr(env_cfg, "actions", None), "arm_action", None), "cmd_brake", False)
        if (braked or os.environ.get("S2R_RIG_PROFILE") == "slow"
                or (loading and os.path.isfile(os.path.join(os.path.dirname(resume_path), "rig_motion.json")))):
            from isaaclab_tasks.utils.rig_motion import record_training_motion

            record_training_motion(env_cfg, log_dir, resume_path if loading else None)

        env = wrap_training_capture(env, log_dir, args_cli)

        start_time = time.time()
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(
                env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=log_dir, device=agent_cfg.device
            )
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(
                env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=log_dir, device=agent_cfg.device
            )
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")

        # configure_seed must run after runner construction so torch determinism does not disturb its initialization
        if args_cli.deterministic:
            configure_seed(env_cfg.seed, torch_deterministic=True)

        runner.add_git_repo_to_log(__file__)
        if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")
            load_rsl_rl_checkpoint(runner, resume_path)

        apply_actor_init(runner, agent_cfg)
        attach_std_ceiling_schedule(runner)
        attach_std_from_env_attr(runner, env)
        attach_teacher_adapter(runner, env, agent_cfg.max_iterations)
        attach_video_upload(runner, log_dir)
        dump_train_configs(log_dir, env_cfg, agent_cfg)

        timing = contextlib.nullcontext()
        if agent_cfg.class_name == "OnPolicyRunner":
            from isaaclab_rl.entrypoints.backends.ppo_performance import configure_ppo, profile_ppo

            configure_ppo(runner, args_cli.task)
            if profile_path := os.environ.get("CENIC_PPO_PROFILE"):
                timing = profile_ppo(runner, args_cli.task, profile_path)

        try:
            with timing:
                runner.learn(
                    num_learning_iterations=agent_cfg.max_iterations,
                    init_at_random_ep_len=agent_cfg.init_at_random_ep_len,
                )
            print(f"Training time: {round(time.time() - start_time, 2)} seconds")
            env.close()
        except KeyboardInterrupt:
            pass
