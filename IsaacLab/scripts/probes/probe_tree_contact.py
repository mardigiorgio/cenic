# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How hard a trained hang policy loads the (fixed) mug tree: per-step mug-tree contact
force over a rollout, its peak, and how often it exceeds a few thresholds. Kitless.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_tree_contact.py \\
      --load_run 2026-09-07_22-13-56_icf-adaptive-tree-s42 --checkpoint model_999.pt physics=newton \\
      env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-v0")
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, default="model_999.pt")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=240)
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
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
    )
    runner.load(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    sensor = u.scene["object_tree_contact"]
    n, T = args_cli.num_envs, args_cli.steps
    force = torch.zeros(T, n, device=u.device)
    done_at = torch.full((n,), T, device=u.device, dtype=torch.long)
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(T):
            obs, _, dones, _ = env.step(policy(obs))
            f = sensor.data.net_forces_w
            f = f.torch if hasattr(f, "torch") else f
            force[t] = torch.linalg.vector_norm(f.reshape(n, -1, 3), dim=-1).max(dim=1).values
            done_at = torch.where((dones > 0) & (done_at == T), torch.full_like(done_at, t), done_at)
    valid = torch.arange(T, device=u.device)[:, None] < done_at[None, :]  # first episode only
    fv = torch.where(valid, force, torch.zeros_like(force))
    peak = fv.max(dim=0).values
    print(f"[tree] {n} envs, first episode each (mean length {done_at.float().mean():.0f} steps)")
    print(
        f"[tree] peak mug-tree contact force per env: median {peak.median():.1f} N, "
        f"90th pct {peak.quantile(0.9):.1f} N, max {peak.max():.1f} N"
    )
    steps = valid.sum()
    for thr in (5.0, 10.0, 20.0, 50.0):
        print(
            f"[tree] steps with force > {thr:4.0f} N: {(fv > thr).sum().item() / max(1, steps.item()) * 100:5.1f} %  "
            f"(envs ever: {(fv > thr).any(dim=0).sum().item()}/{n})"
        )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
