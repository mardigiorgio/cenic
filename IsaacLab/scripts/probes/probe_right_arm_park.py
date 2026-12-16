# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render the parked second arm of a vision env (Kit first) with its base yaw turned
each way, so the park pose can be matched to the hardware by eye. Also prints the
articulation's joint order and the LEFT-arm subset the policy observes.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_right_arm_park.py --out /tmp/park
"""

from __future__ import annotations

import argparse
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-DistillVision-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--yaw", type=float, nargs="+", default=[1.0, -1.0, 0.0, 2.0])
parser.add_argument(
    "--env_default", action="store_true", help="do not touch targets: render what the env does by itself"
)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--width", type=int, default=0, help="render width (0 = the student's 80x60)")
parser.add_argument("--height", type=int, default=0)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def _frame(u, cam: str, env_id: int) -> np.ndarray:
    rgb = u.scene[cam].data.output["rgb"][env_id].cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return rgb[..., :3]


def main() -> int:
    n = len(args_cli.yaw)
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = n
    env_cfg.seed = 42
    if args_cli.solver != "none":
        apply_solver_choice(env_cfg, args_cli.solver)
    if args_cli.width and args_cli.height:
        for cam in ("cam_high", "cam_low", "cam_wrist"):
            c = getattr(env_cfg.scene, cam)
            c.width, c.height = args_cli.width, args_cli.height
    if not args_cli.env_default and getattr(env_cfg.events, "right_arm_park_offset", None) is not None:
        env_cfg.events.right_arm_park_offset = None  # exact poses for the sheet
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    names = robot.joint_names
    left = [i for i, nm in enumerate(names) if nm.startswith("follower_left")]
    print(f"[park] {len(names)} joints; left-arm ids {left}; order: {names}")
    right_ids = [i for i, nm in enumerate(names) if nm.startswith("follower_right_joint_")]
    os.makedirs(args_cli.out, exist_ok=True)
    env.reset()
    act_dim = u.action_manager.total_action_dim
    with torch.inference_mode():
        if not args_cli.env_default:
            tgt = robot.data.joint_pos_target.clone()
            for e, yaw in enumerate(args_cli.yaw):
                j0 = names.index("follower_right_joint_0")
                tgt[e, j0] = yaw
            robot.set_joint_position_target(tgt)
        for _ in range(45):
            env.step(torch.zeros(n, act_dim, device=u.device))
        q = robot.data.joint_pos[:, right_ids].cpu().numpy()
        for e, yaw in enumerate(args_cli.yaw):
            print(f"[park] env {e}: yaw target {yaw:+.2f} -> right arm joints {np.round(q[e], 2)}")
        cams = ("cam_high", "cam_low", "cam_wrist")
        h, w = _frame(u, "cam_high", 0).shape[:2]
        scale = 3 if w <= 80 else 1
        sheet = Image.new("RGB", (3 * (w * scale + 4), n * (h * scale + 4) + 14), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for j, c in enumerate(cams):
            d.text((j * (w * scale + 4) + 3, 1), c, fill=(255, 255, 0))
        for e, yaw in enumerate(args_cli.yaw):
            for j, c in enumerate(cams):
                tile = Image.fromarray(_frame(u, c, e)).resize((w * scale, h * scale), Image.NEAREST)
                sheet.paste(tile, (j * (w * scale + 4), 14 + e * (h * scale + 4)))
            d.text((3, 14 + e * (h * scale + 4) + 2), f"right arm yaw {yaw:+.1f} rad", fill=(255, 128, 0))
        path = os.path.join(args_cli.out, "right_arm_park.png")
        sheet.save(path)
        print(f"[park] wrote {path}")
    env.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
