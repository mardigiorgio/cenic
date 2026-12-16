# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E501

"""Which randomization dimension costs the slide teacher its success?

Rolls a teacher checkpoint (deterministic) for one episode on N envs under: every
randomization off (nominal plant), the full training world, and each dimension switched
on alone with the rest nominal: action delay, first-order lag, servo gains, table and
mug friction, mug mass, mug spawn offset. Prints the success fraction (mug within 5 cm of
the goal, upright, held 30 steps at some point) per cell.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_teacher_dr_sweep.py \\
      --load_run <run> --checkpoint model_2499.pt physics=newton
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

DIMS = ("delay", "lag", "gains", "friction", "mass", "spawn")


def configure(env_cfg, on: set[str]) -> None:
    """Switch every dimension not in ``on`` to its nominal value."""
    for name in ("arm_action", "gripper_action"):
        term = getattr(env_cfg.actions, name)
        if "delay" not in on:
            term.min_delay = term.max_delay = 0
        if "lag" not in on:
            term.lag_beta_range = (1.0, 1.0)
    if "gains" not in on:
        env_cfg.events.arm_gains = None
        env_cfg.events.gripper_gains = None
    if "friction" not in on:
        for ev in ("table_material", "mug_material"):
            e = getattr(env_cfg.events, ev, None)
            if e is not None:
                lo, hi = e.params["static_friction_range"]
                mid = 0.5 * (lo + hi)
                e.params["static_friction_range"] = (mid, mid)
                e.params["dynamic_friction_range"] = (mid, mid)
    if "mass" not in on:
        for ev in ("mug_mass", "mug_com"):
            if getattr(env_cfg.events, ev, None) is not None:
                setattr(env_cfg.events, ev, None)
    if "spawn" not in on:
        e = getattr(env_cfg.events, "reset_object_position", None)
        if e is not None and "pose_range" in e.params:
            e.params["pose_range"] = {k: (0.0, 0.0) for k in e.params["pose_range"]}


def run(cell: str, on: set[str]) -> float:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 11
    apply_solver_choice(env_cfg, "icf-adaptive")
    configure(env_cfg, on)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
    )
    runner.load(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    cmd = u.command_manager.get_term("object_pose")
    env.reset()
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(int(u.max_episode_length) - 1):
            obs, *_ = env.step(policy(obs))
        succ = float(cmd._succeeded.float().mean())
    env.close()
    print(f"[sweep] {cell:22s} success {succ:.2f}", flush=True)
    return succ


def main() -> int:
    run("nominal (all DR off)", set())
    run("training world (all on)", set(DIMS))
    for d in DIMS:
        run(f"{d} only", {d})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
