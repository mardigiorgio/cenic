# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Depth-camera feasibility on the Trossen rig with Kit launched FIRST.

This fork launches Newton training kitless, importing isaaclab/newton (and the
venv's own pxr) before any Kit app; a Kit render path started afterwards
segfaults (two USD runtimes in one process). Upstream Isaac Lab's order is the
reverse: AppLauncher first, everything else after. This probe follows the
upstream order and attaches a TiledCamera to one of the vendor's D405 camera
prims, then steps the Newton-backed env with random actions and reports render
cost and whether the depth image follows the arm.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_tiled_depth_kitfirst.py \
      --num_envs 4 --steps 30 --camera cam_high_link/cam_high_color_frame/cam_high --out /tmp/depth
"""

from __future__ import annotations

import argparse
import os
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--camera", type=str, default="cam_high_link/cam_high_color_frame/cam_high")
parser.add_argument("--width", type=int, default=80)
parser.add_argument("--height", type=int, default=60)
parser.add_argument("--out", type=str, default=None)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.sensors import TiledCameraCfg  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    env_cfg.episode_length_s = 60.0
    if args_cli.solver != "none":
        apply_solver_choice(env_cfg, args_cli.solver)
    env_cfg.scene.probe_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + args_cli.camera,
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="opengl"),
        data_types=["distance_to_image_plane"],
        spawn=None,
        width=args_cli.width,
        height=args_cli.height,
    )
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    cam = u.scene["probe_cam"]
    print(f"[depth] camera {args_cli.camera}: {args_cli.width}x{args_cli.height}, envs {args_cli.num_envs}", flush=True)
    env.reset()
    act_dim = u.action_manager.total_action_dim
    frames = []
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        for i in range(args_cli.steps):
            a = torch.randn(args_cli.num_envs, act_dim, device=u.device) * 0.5
            env.step(a)
            if i in (0, args_cli.steps // 2, args_cli.steps - 1):
                frames.append((i, cam.data.output["distance_to_image_plane"][0, ..., 0].clone()))
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args_cli.steps
    print(
        f"[depth] {dt * 1000:.1f} ms per env step with rendering at {args_cli.num_envs} envs ({dt * 1000 / args_cli.num_envs:.3f} ms per env-step)"
    )
    d0, d1 = frames[0][1], frames[-1][1]
    finite = torch.isfinite(d0)
    print(
        f"[depth] env 0: finite {finite.float().mean():.2f}, range {d0[finite].min():.3f}..{d0[finite].max():.3f} m, mean {d0[finite].mean():.3f} m;"
        f" changed pixels first->last {(torch.abs(d1 - d0) > 0.005).float().mean() * 100:.1f}%"
    )
    if args_cli.out:
        os.makedirs(args_cli.out, exist_ok=True)
        from PIL import Image

        for i, d in frames:
            x = d.cpu().numpy()
            x = np.where(np.isfinite(x), x, np.nan)
            lo, hi = np.nanpercentile(x, 1), np.nanpercentile(x, 99)
            img = np.nan_to_num(np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1), nan=1.0)
            Image.fromarray((255 * (1 - img)).astype(np.uint8)).resize(
                (args_cli.width * 6, args_cli.height * 6), Image.NEAREST
            ).save(os.path.join(args_cli.out, f"depth_{args_cli.camera.split('/')[-1]}_step{i:03d}.png"))
        print(f"[depth] wrote PNGs to {args_cli.out}")
    env.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
