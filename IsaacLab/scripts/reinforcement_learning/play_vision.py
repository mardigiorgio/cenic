# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2sim evaluation of a VISION policy (the distilled or finetuned student): roll it out
under any physics solver with the rig cameras rendering, count episode outcomes by
termination term, and record a third-person clip from a dedicated 640x480 camera on
the high-camera mount plus the student's own three camera streams. Kit first, like
train_vision.py.

  ~/Documents/code/icra2027/.venv/bin/python scripts/reinforcement_learning/play_vision.py \\
      --task IsaacContrib-MugHang-Trossen-FinetuneVision-v0 --load_run <run> --checkpoint model_499.pt \\
      --solver mujoco --num_envs 8 --episodes 3 --out /tmp/s2s_vision physics=newton \\
      env.sim.dt=0.005555555555555556 env.decimation=6 env.sim.render_interval=6

A distillation checkpoint (student_state_dict) loads through the same bridge the
finetune uses; a finetune checkpoint loads as a PPO actor.
"""

from __future__ import annotations

import argparse
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--video_length", type=int, default=480)
parser.add_argument("--out", type=str, default=None)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    filter_unsupported_rsl_rl_kwargs,
    load_rsl_rl_checkpoint,
)

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def main() -> int:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    apply_solver_choice(env_cfg, args_cli.solver)
    run_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run)
    out_dir = args_cli.out or os.path.join(run_dir, "videos", "sim2sim", args_cli.solver)
    # Third-person view: a 640x480 camera on the high camera's mount, a few envs only, so it is cheap.
    env_cfg.scene.view_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/cam_high_link/cam_high_color_frame/cam_high",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="opengl"),
        data_types=["rgb"],
        spawn=None,
        width=640,
        height=480,
    )
    streams = ["view_cam"] + [
        c for c in ("cam_high", "cam_low", "cam_wrist") if getattr(env_cfg.scene, c, None) is not None
    ]
    env_cfg.video_recorders = [
        VideoRecorderCfg(
            source=f"sensor:{c}",
            output_dir=os.path.join(out_dir, c),
            video_length=args_cli.video_length,
            video_interval=10**9,
        )
        for c in streams
    ]
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    kwargs = filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict())
    if agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, kwargs, log_dir=None, device=agent_cfg.device)
    else:
        runner = OnPolicyRunner(env, kwargs, log_dir=None, device=agent_cfg.device)
    load_rsl_rl_checkpoint(runner, os.path.join(run_dir, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    tm = u.termination_manager
    names = list(tm._term_names)
    counts = {n: 0 for n in names}
    steps = int(args_cli.episodes * u.max_episode_length)
    done_total = 0
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, dones, _ = env.step(policy(obs))
            d = tm._term_dones
            for i, n in enumerate(names):
                counts[n] += int(d[:, i].sum())
            done_total += int((dones > 0).sum())
    finished = max(done_total, 1)
    print(
        f"[sim2sim-vision] task {args_cli.task}  solver {args_cli.solver}  envs {args_cli.num_envs}  "
        f"steps {steps}  episodes finished {done_total}"
    )
    for n in names:
        print(
            f"[sim2sim-vision]   {n:22s} {counts[n]:6d}  ({100.0 * counts[n] / finished:5.1f} % of finished episodes)"
        )
    if "task_complete" in counts:
        print(f"[sim2sim-vision] SUCCESS (task_complete / finished): {counts['task_complete'] / finished:.3f}")
    clips = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(out_dir) for f in fs if f.endswith(".mp4"))
    print(f"[sim2sim-vision] clips: {clips}")
    env.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
