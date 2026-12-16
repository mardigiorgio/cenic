# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E501

"""Record a teacher checkpoint's episode through a rig camera, close up.

The training videos are the viewer's wide shot. This runs the deterministic teacher on a
few envs in its own world and records env 0 through the chosen rig camera at 640 x 480,
so the push itself (contact point, mug rotation, where it stalls) can be seen.

  PXR_WORK_THREAD_LIMIT=1 ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_record_teacher.py \\
      --load_run <run> --checkpoint model_2499.pt --out /tmp/teacher.mp4 physics=newton
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-Teacher-v0")
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--camera", type=str, default="cam_high")
parser.add_argument("--envs", type=int, default=4, help="record this many envs, side by side")
AppLauncher.add_app_launcher_args(parser)
args_cli, extra = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")
app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import RIG_CAMERA_PRIMS, rig_camera_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

W, H = 640, 480


def main() -> int:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.envs
    env_cfg.seed = 11
    apply_solver_choice(env_cfg, "icf-adaptive")
    if getattr(env_cfg.scene, args_cli.camera, None) is None:
        setattr(env_cfg.scene, args_cli.camera, rig_camera_cfg(RIG_CAMERA_PRIMS[args_cli.camera]))
    cam = getattr(env_cfg.scene, args_cli.camera)
    cam.width, cam.height = W, H
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
    )
    runner.load(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    env.reset()
    obs = env.get_observations()
    tmp = tempfile.mkdtemp(prefix="teacher_")
    n = u.num_envs
    with torch.inference_mode():
        for k in range(int(u.max_episode_length) - 1):
            obs, *_ = env.step(policy(obs))
            frames = u.scene.sensors[args_cli.camera].data.output["rgb"].detach().cpu().numpy().astype(np.uint8)
            canvas = Image.new("RGB", (W * n + 10 * (n - 1), H), (0, 0, 0))
            for i in range(n):
                canvas.paste(Image.fromarray(frames[i][..., :3]), (i * (W + 10), 0))
            ImageDraw.Draw(canvas).text((8, 8), f"step {k}  t = {k / 30:.2f} s", fill=(255, 255, 255))
            canvas.save(os.path.join(tmp, f"f{k:04d}.png"))
    env.close()
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "30",
            "-i",
            os.path.join(tmp, "f%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            args_cli.out,
        ],
        check=True,
    )
    print(f"[record] -> {args_cli.out}")
    return 0


if __name__ == "__main__":
    code = main()
    app.close()
    raise SystemExit(code)
