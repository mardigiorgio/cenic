# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Dump one RGB frame per rig camera from a vision env (Kit first), for eyeballing.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_vision_frames.py \
      --task IsaacContrib-Slide-Mug-Trossen-DistillVision-v0 --num_envs 4 --steps 20 --out /tmp/frames
"""

from __future__ import annotations

import argparse
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-DistillVision-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--out", type=str, required=True)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    if args_cli.solver != "none":
        apply_solver_choice(env_cfg, args_cli.solver)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    cams = [k for k in u.scene.sensors if k.startswith("cam_")]
    os.makedirs(args_cli.out, exist_ok=True)
    env.reset()
    act_dim = u.action_manager.total_action_dim
    with torch.inference_mode():
        for i in range(args_cli.steps):
            env.step(torch.randn(args_cli.num_envs, act_dim, device=u.device) * 0.5)
            if i in (0, args_cli.steps - 1):
                for c in cams:
                    rgb = u.scene[c].data.output["rgb"][0].cpu().numpy()
                    if rgb.dtype != np.uint8:
                        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
                    Image.fromarray(rgb[..., :3]).resize((rgb.shape[1] * 4, rgb.shape[0] * 4), Image.NEAREST).save(
                        os.path.join(args_cli.out, f"{c}_step{i:03d}.png")
                    )
    # what the student actually receives
    obs = u.observation_manager.compute()
    print("[frames] observation groups: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in obs.items()))
    print(f"[frames] wrote {len(cams) * 2} PNGs to {args_cli.out}")
    env.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
