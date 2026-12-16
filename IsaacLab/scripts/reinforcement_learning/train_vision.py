# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train an rsl_rl agent whose observations include camera images: Kit-first launch.

This fork normally launches training kitless (Isaac Lab and Newton imported
before any Kit app). Camera sensors need Kit's RTX renderer, and a Kit app
started after those imports segfaults (two USD runtimes in one process), so
this entry point launches Kit FIRST, then imports the rest and runs the same
rsl_rl loop as train.py (no video recording, no distributed).

  ~/Documents/code/icra2027/.venv/bin/python scripts/reinforcement_learning/train_vision.py \
      --task IsaacContrib-Slide-Mug-Trossen-DistillVision-v0 --num_envs 256 --solver icf-adaptive \
      --load_run <teacher run folder> --checkpoint model_999.pt --max_iterations 2000 \
      --logger wandb --log_project_name icra2027-s2r --run_name s2r-distill-vision-slide physics=newton
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--solver", type=str, default=None, help="Newton solver variant (icf, icf-adaptive, ...)")
parser.add_argument("--run_name", type=str, default=None)
parser.add_argument("--run_group", type=str, default=None)
parser.add_argument("--experiment_name", type=str, default=None)
parser.add_argument("--logger", type=str, default="tensorboard", choices=["tensorboard", "wandb", "neptune"])
parser.add_argument("--log_project_name", type=str, default=None)
parser.add_argument("--resume", action="store_true", default=False)
parser.add_argument("--load_run", type=str, default=None)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument(
    "--student_init_run",
    type=str,
    default=None,
    help="Distillation only: warm-start the student from this vision distill run",
)
parser.add_argument("--student_init_checkpoint", type=str, default=None)
parser.add_argument("--video", action="store_true", default=False, help="Record clips through the Kit visualizer.")
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=250)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
if args_cli.run_group:
    os.environ["WANDB_RUN_GROUP"] = args_cli.run_group

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args  # noqa: E402
from isaaclab_rl.entrypoints.backends.train_rsl_rl import attach_video_upload  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_video_recording, dump_train_configs, write_run_manifest  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    filter_unsupported_rsl_rl_kwargs,
    load_rsl_rl_checkpoint,
)

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.solver is not None:
        apply_solver_choice(env_cfg, args_cli.solver)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    env_cfg.seed = agent_cfg.seed
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    print(f"[INFO] Logging experiment in directory: {log_dir}")
    write_run_manifest(log_dir, library="rsl_rl", task=args_cli.task, metadata={"agent": "rsl_rl_cfg_entry_point"})
    env_cfg.log_dir = log_dir
    needs_checkpoint = agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation"
    resume_path = None
    if needs_checkpoint:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    if args_cli.video:
        # No visualizer runs in this headless Kit process, so record the student's own
        # cameras: one stream per rig camera, exactly the frames the policy receives.
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

        cams = [c for c in ("cam_high", "cam_low", "cam_wrist") if getattr(env_cfg.scene, c, None) is not None]
        env_cfg.video_recorders = [
            VideoRecorderCfg(
                source=f"sensor:{c}",
                output_dir=os.path.join(log_dir, "videos", "train", c),  # one folder per stream, else clips overwrite
                video_length=args_cli.video_length,
                video_interval=args_cli.video_interval,
            )
            for c in cams
        ]
        apply_video_recording(env_cfg, log_dir, args_cli)  # fills output_dir <log_dir>/videos/train
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    kwargs = filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict())
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, kwargs, log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, kwargs, log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.add_git_repo_to_log(__file__)
    attach_video_upload(runner, log_dir)  # W&B gets every finished clip
    if needs_checkpoint:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        load_rsl_rl_checkpoint(runner, resume_path)
    if args_cli.student_init_run is not None:
        # Student warm start for a distillation whose teacher was re-trained: the
        # teacher came from --load_run above, the student's weights come from an
        # earlier vision distillation of the same task (same observation contract).
        if agent_cfg.class_name != "DistillationRunner":
            raise ValueError("--student_init_run applies to distillation runs only")
        init_path = get_checkpoint_path(log_root_path, args_cli.student_init_run, args_cli.student_init_checkpoint)
        init = torch.load(init_path, map_location=agent_cfg.device, weights_only=False)
        student = getattr(runner.alg, "_raw_student", runner.alg.student)
        student.load_state_dict(init["student_state_dict"], strict=True)
        print(f"[INFO]: Student warm-started from: {init_path}")
    dump_train_configs(log_dir, env_cfg, agent_cfg)
    t0 = time.time()
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=agent_cfg.init_at_random_ep_len
    )
    print(f"Training time: {round(time.time() - t0, 2)} seconds")
    env.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
