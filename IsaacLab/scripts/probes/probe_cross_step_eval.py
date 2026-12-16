# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate one trained policy in one physics world: the cross-step test of a learned exploit.

A policy trained at a fixed step is rolled out under its own step and under the other arms
(the other fixed steps and CENIC), same scene, same reward, same seed. A policy whose success
collapses when its own physics is replaced by a finer or error-controlled one was relying on
the discretization it was trained in. One (policy, world) cell per process; a driver loop
runs the matrix.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_cross_step_eval.py \\
      --task IsaacContrib-Lift-Mug-Trossen-v0 --load_run <run> --checkpoint model_999.pt \\
      --world K1|K2|K4|cenic --episodes 96 --num_envs 32 --out <json>

Worlds: K1 = fixed ICF at dt 1/30 s, K2 = 1/60 s x 2, K4 = 1/120 s x 4, cenic = ICF error
control at the campaign boundary 1/90 s x 3 (the arms of the Part II campaign).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, default="model_999.pt")
parser.add_argument("--world", type=str, required=True, choices=["K1", "K2", "K4", "cenic"])
parser.add_argument("--episodes", type=int, default=96)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", type=str, required=True, help="json file for this cell's result")
args_cli, extra = parser.parse_known_args()
if "physics=newton" not in extra:
    extra.append("physics=newton")
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs, load_rsl_rl_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import resolve_task_config
from isaaclab_tasks.utils.physics_presets import apply_solver_choice

WORLDS = {
    "K1": ("icf", 1.0 / 30.0, 1),
    "K2": ("icf", 1.0 / 60.0, 2),
    "K4": ("icf", 1.0 / 120.0, 4),
    "cenic": ("icf-adaptive", 1.0 / 90.0, 3),
}

env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.seed = args_cli.seed
solver, dt, dec = WORLDS[args_cli.world]
apply_solver_choice(env_cfg, solver)
env_cfg.sim.dt, env_cfg.decimation, env_cfg.sim.render_interval = dt, dec, dec
run_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run)

env = gym.make(args_cli.task, cfg=env_cfg)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(
    env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
)
load_rsl_rl_checkpoint(runner, os.path.join(run_dir, args_cli.checkpoint))
policy = runner.get_inference_policy(device=env.unwrapped.device)

u = env.unwrapped
tm = u.termination_manager
names = list(tm._term_names)
use_term = "task_complete" in names
finished = 0
successes = 0.0
diverged = 0
max_steps = int((args_cli.episodes // u.num_envs + 3) * u.max_episode_length)
obs = env.get_observations()
with torch.inference_mode():
    for _ in range(max_steps):
        act = policy(obs)
        obs, _, dones, extras = env.step(act)
        done_mask = dones > 0
        ndone = int(done_mask.sum())
        if ndone:
            d = tm._term_dones
            if use_term:
                successes += float(d[:, names.index("task_complete")].sum())
            else:
                successes += float(extras["log"].get("Metrics/success_rate", 0.0)) * ndone
            if "physics_diverged" in names:
                diverged += int(d[:, names.index("physics_diverged")].sum())
            finished += ndone
        if finished >= args_cli.episodes:
            break

k = int(round(successes))
result = {
    "task": args_cli.task,
    "load_run": args_cli.load_run,
    "checkpoint": args_cli.checkpoint,
    "world": args_cli.world,
    "solver": solver,
    "dt": dt,
    "decimation": dec,
    "episodes": finished,
    "successes": k,
    "p": k / max(finished, 1),
    "diverged": diverged,
}
os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
with open(args_cli.out, "w") as f:
    json.dump(result, f, indent=1)
print(
    f"[cross] {args_cli.load_run} in {args_cli.world}: {k}/{finished} = {result['p']:.3f} (diverged {diverged})",
    flush=True,
)
env.close()
simulation_app.close()
