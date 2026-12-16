# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Feasibility of a per-env depth camera on the Trossen rig under the Newton backend.

Attaches a TiledCamera (depth) to a camera mount link of the rig, steps the env
with random actions, and reports: wall time per env step with rendering, whether
the depth image changes as the arm moves (Newton -> Fabric -> RTX path alive),
and writes env 0's depth at the first and last step as PNGs.

  ./isaaclab.sh -p scripts/probes/probe_tiled_depth.py --enable_cameras --num_envs 64 --steps 90 \
      --mount cam_high_mount_link --width 80 --height 60 --out /tmp/depth_probe
"""

from __future__ import annotations

import argparse
import os
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-v0")
parser.add_argument(
    "--solver", type=str, default="icf", help="Newton solver choice; 'none' skips it (non-Newton physics)"
)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=90)
parser.add_argument(
    "--mount", type=str, default="cam_high_mount_link", help="link under the robot prim to hang a new camera on"
)
parser.add_argument(
    "--existing",
    type=str,
    default=None,
    help="use an existing Camera prim under the robot, e.g. cam_high_link/cam_high_color_frame/cam_high",
)
parser.add_argument("--width", type=int, default=80)
parser.add_argument("--height", type=int, default=60)
parser.add_argument("--hfov_deg", type=float, default=87.0, help="RealSense D405 horizontal FOV")
parser.add_argument("--offset_pos", type=float, nargs=3, default=(0.0, 0.0, 0.0))
parser.add_argument("--offset_rot", type=float, nargs=4, default=(1.0, 0.0, 0.0, 0.0), help="w x y z")
parser.add_argument(
    "--convention", type=str, default="world", help="offset rotation convention: world (x forward, z up) | ros | opengl"
)
parser.add_argument("--out", type=str, default=None)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import math

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    env_cfg.episode_length_s = 60.0
    if args_cli.solver != "none":
        apply_solver_choice(env_cfg, args_cli.solver)
    aperture = 20.955  # mm, Isaac default horizontal aperture
    focal = aperture / (2.0 * math.tan(math.radians(args_cli.hfov_deg) / 2.0))
    # The launcher scans the scene cfg for Kit camera sensors and enables rendering
    # for them, so the camera must be on the cfg before the simulation launches.
    if args_cli.existing:
        # The vendor USD carries the D405 camera prims at their calibrated optical
        # frames; use one as is (spawn=None keeps its authored intrinsics and pose).
        env_cfg.scene.probe_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + args_cli.existing,
            offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="opengl"),
            data_types=["distance_to_image_plane"],
            spawn=None,
            width=args_cli.width,
            height=args_cli.height,
        )
        label = args_cli.existing
    else:
        env_cfg.scene.probe_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + args_cli.mount + "/probe_cam",
            offset=TiledCameraCfg.OffsetCfg(
                pos=tuple(args_cli.offset_pos), rot=tuple(args_cli.offset_rot), convention=args_cli.convention
            ),
            data_types=["distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=focal, horizontal_aperture=aperture, clipping_range=(0.02, 3.0)
            ),
            width=args_cli.width,
            height=args_cli.height,
        )
        label = args_cli.mount
    with launch_simulation(env_cfg, args_cli):
        import gymnasium as gym
        import numpy as np
        import torch

        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        cam = u.scene["probe_cam"]
        print(f"[depth] camera {label}: {args_cli.width}x{args_cli.height}, envs {args_cli.num_envs}")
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
                    d = cam.data.output["distance_to_image_plane"][0, ..., 0].clone()
                    frames.append((i, d))
        torch.cuda.synchronize()
        dt = (time.time() - t0) / args_cli.steps
        print(
            f"[depth] {dt * 1000:.1f} ms per env step with rendering at {args_cli.num_envs} envs "
            f"({dt * 1000 / args_cli.num_envs:.3f} ms per env-step)"
        )
        d0, d1 = frames[0][1], frames[-1][1]
        finite = torch.isfinite(d0)
        print(
            f"[depth] env 0 depth: finite {finite.float().mean():.2f}, range {d0[finite].min():.3f}..{d0[finite].max():.3f} m,"
            f" mean {d0[finite].mean():.3f} m; changed pixels first->last {(torch.abs(d1 - d0) > 0.005).float().mean() * 100:.1f}%"
        )
        if args_cli.out:
            os.makedirs(args_cli.out, exist_ok=True)
            try:
                from PIL import Image

                for i, d in frames:
                    x = d.cpu().numpy()
                    x = np.where(np.isfinite(x), x, np.nan)
                    lo, hi = np.nanpercentile(x, 1), np.nanpercentile(x, 99)
                    img = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
                    img = np.nan_to_num(img, nan=1.0)
                    Image.fromarray((255 * (1 - img)).astype(np.uint8)).resize(
                        (args_cli.width * 6, args_cli.height * 6), Image.NEAREST
                    ).save(os.path.join(args_cli.out, f"depth_{label.replace(chr(47), chr(95))}_step{i:03d}.png"))
                print(f"[depth] wrote PNGs to {args_cli.out}")
            except ImportError:
                print("[depth] PIL missing, no PNGs")
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
