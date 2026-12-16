# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E501

"""A teacher checkpoint's success with full, half and zero exploration noise.

The training curve reports the stochastic policy; the student clones the mean. When the
mean scores below the noisy policy, the teacher has learned to lean on its exploration
noise and needs a polish phase (entropy bonus off) before distillation.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_teacher_success.py \\
      --load_run <run> --checkpoint model_1999.pt physics=newton
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-Teacher-v0")
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--noise", type=str, default="1.0,0.5,0.0", help="noise scales to evaluate")
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")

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
    env_cfg.seed = 21
    apply_solver_choice(env_cfg, "icf-adaptive")
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
    )
    runner.load(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run, args_cli.checkpoint))
    u = env.unwrapped
    cmd = u.command_manager.get_term("object_pose")
    model = runner.alg.get_policy()
    obs = env.get_observations()
    with torch.no_grad():
        std = (model(obs, stochastic_output=True) - model(obs)).std(0)
    print(
        f"[teacher] {args_cli.load_run} {args_cli.checkpoint}: noise std per action dim {[round(float(x), 2) for x in std]}"
    )
    for scale in (float(s) for s in args_cli.noise.split(",")):
        env.reset()
        obs = env.get_observations()
        with torch.no_grad():
            for _ in range(int(u.max_episode_length) - 1):
                mean = model(obs)
                a = mean + scale * (model(obs, stochastic_output=True) - mean) if scale > 0 else mean
                obs, *_ = env.step(a)
            succ = float(cmd._succeeded.float().mean())
        print(f"[teacher] noise x{scale:.1f}: success {succ:.2f}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
