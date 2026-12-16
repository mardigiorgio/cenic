# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2sim check of a trained STATE policy: roll it out under any physics solver and
count episode outcomes by termination term (task_complete, time_out, robot_abnormal,
physics_diverged), optionally recording env 0 through the Newton visualizer. Kitless.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_sim2sim.py \\
      --task IsaacContrib-MugHang-Trossen-v0 --load_run <run> --checkpoint model_1199.pt \\
      --solver mujoco --video --out /tmp/s2s physics=newton \\
      env.sim.dt=0.005555555555555556 env.decimation=6 env.sim.render_interval=6
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, default="model_999.pt")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes", type=int, default=3, help="episode lengths per env to roll out")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=480)
parser.add_argument("--out", type=str, default=None, help="folder for the clip (default: the run's videos/sim2sim)")
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs  # noqa: E402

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
    if args_cli.video:
        from isaaclab_visualizers.newton import NewtonVisualizerCfg

        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

        # A recorder only captures while the env renders, and the env renders only when a
        # visualizer exists: request the headless Newton visualizer the way --viz newton does.
        env_cfg.sim.visualizer_cfgs = [NewtonVisualizerCfg(headless=True, window_width=960, window_height=540)]
        env_cfg.video_recorders = [
            VideoRecorderCfg(
                source="visualizer:newton", output_dir=out_dir, video_length=args_cli.video_length, video_interval=10**9
            )
        ]
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
    )
    runner.load(os.path.join(run_dir, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    tm = u.termination_manager
    names = list(tm._term_names)
    counts = {n: 0 for n in names}
    n_envs = args_cli.num_envs
    steps = int(args_cli.episodes * u.max_episode_length)
    done_total = 0
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(steps):
            obs, _, dones, _ = env.step(policy(obs))
            d = tm._term_dones  # (N, terms) for this step
            for i, n in enumerate(names):
                counts[n] += int(d[:, i].sum())
            done_total += int((dones > 0).sum())
    finished = max(done_total, 1)
    print(
        print(
            f"[sim2sim] task {args_cli.task}  solver {args_cli.solver}  envs {n_envs}  steps {steps}  "
            f"episodes finished {done_total}"
        )
    )
    for n in names:
        print(f"[sim2sim]   {n:22s} {counts[n]:6d}  ({100.0 * counts[n] / finished:5.1f} % of finished episodes)")
    if "task_complete" in counts:
        print(f"[sim2sim] SUCCESS (task_complete / finished): {counts['task_complete'] / finished:.3f}")
    if args_cli.video:
        clips = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(out_dir) for f in fs if f.endswith(".mp4"))
        print(f"[sim2sim] clips: {clips}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
