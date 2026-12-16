# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a rig trial log back in the sim and record it through a camera.

The rig's deploy loop logs the measured joint positions after every control step
(MEAS_next_q_<joint>). This drives the sim arm through exactly those positions, one per
control step, in the task's own world (the reach by default: no mug; the rig camera is
attached if the task has none; per-step visual re-draws off), and writes an MP4: the chosen
camera's full frame with the student's crop box
drawn, and beside it the student's cropped view scaled up.

  PXR_WORK_THREAD_LIMIT=1 ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_playback_rig_log.py \\
      --csv to_rig/irl/trial_2026-09-11_17-48-43_io.csv --out /tmp/playback.mp4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--csv", type=str, required=True)
parser.add_argument("--out", type=str, required=True, help="mp4 path")
parser.add_argument("--camera", type=str, default="cam_high")
AppLauncher.add_app_launcher_args(parser)
args_cli, extra = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")
app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_slide import visual_dr  # noqa: E402
from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import (  # noqa: E402
    RIG_CAMERA_PRIMS,
    rig_camera_cfg,
)
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
from vision_student_runtime import box_px, student_view_uint8  # noqa: E402

W, H = 640, 480


def main() -> int:
    d = pd.read_csv(args_cli.csv)
    joints = [c[len("MEAS_next_q_") :] for c in d.columns if c.startswith("MEAS_next_q_")]
    q_log = d[[f"MEAS_next_q_{j}" for j in joints]].values.astype(np.float32)
    qd_log = d[[f"MEAS_next_qd_{j}" for j in joints]].values.astype(np.float32)
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 7
    apply_solver_choice(env_cfg, "icf-adaptive")
    # a state-only task (the reach) has no camera: attach the rig's calibrated one
    if getattr(env_cfg.scene, args_cli.camera, None) is None:
        setattr(env_cfg.scene, args_cli.camera, rig_camera_cfg(RIG_CAMERA_PRIMS[args_cli.camera]))
    for c in ("cam_high", "cam_low", "cam_wrist"):
        cam = getattr(env_cfg.scene, c, None)
        if cam is not None:
            cam.width, cam.height = W, H
        grp = getattr(env_cfg.observations, c, None)
        if grp is not None:
            for key in ("color_gain", "contrast", "brightness", "shift_px", "noise_std"):
                grp.image.params[key] = 0.0
    for name in ("visual_every_step", "visual_lights", "visual_ground"):
        if getattr(env_cfg.events, name, None) is not None:
            setattr(env_cfg.events, name, None)
    for name in ("arm_action", "gripper_action"):
        term = getattr(env_cfg.actions, name)
        term.min_delay = term.max_delay = 0
        term.lag_beta_range = (1.0, 1.0)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    ids = [robot.find_joints(j)[0][0] for j in joints]
    arm_term, grip_term = u.action_manager.get_term("arm_action"), u.action_manager.get_term("gripper_action")
    arm_scale, arm_off = arm_term._scale, arm_term._offset
    grip_scale, grip_off = grip_term._scale, grip_term._offset
    env.reset()
    box = visual_dr.TABLE_CROP[args_cli.camera]
    px = box_px(box, W, H)
    tmp = tempfile.mkdtemp(prefix="playback_")
    with torch.inference_mode():
        for k in range(len(d)):
            q = torch.as_tensor(q_log[k], device=u.device)
            qd = torch.as_tensor(qd_log[k], device=u.device)
            qq = robot.data.joint_pos.torch.clone()
            vv = torch.zeros_like(qq)
            qq[0, ids] = q
            vv[0, ids] = qd
            robot.write_joint_state_to_sim(qq, vv)

            # the action that maps to these very positions, so the PD holds them during the step
            def _flat(x, n):
                return x.reshape(-1)[:n] if torch.is_tensor(x) else torch.full((n,), float(x), device=u.device)

            raw_arm = (q[:6] - _flat(arm_off, 6)) / _flat(arm_scale, 6)
            raw_grip = (q[6:8] - _flat(grip_off, 2)) / _flat(grip_scale, 2)
            action = torch.cat([raw_arm, raw_grip]).unsqueeze(0).float()
            env.step(action)
            frame = u.scene.sensors[args_cli.camera].data.output["rgb"][0].detach().cpu().numpy().astype(np.uint8)
            full = Image.fromarray(frame[..., :3])
            ImageDraw.Draw(full).rectangle(px, outline=(255, 0, 0), width=2)
            view = student_view_uint8(frame[..., :3], box, (visual_dr.OUT_H, visual_dr.OUT_W))
            view = Image.fromarray(view).resize((visual_dr.OUT_W * 4, visual_dr.OUT_H * 4), Image.NEAREST)
            canvas = Image.new("RGB", (W + view.width + 10, H), (0, 0, 0))
            canvas.paste(full, (0, 0))
            canvas.paste(view, (W + 10, (H - view.height) // 2))
            ImageDraw.Draw(canvas).text((8, 8), f"rig log step {k}  t = {d['t_s'].iloc[k]:.2f} s", fill=(255, 255, 255))
            canvas.save(os.path.join(tmp, f"f{k:04d}.png"))
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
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
    print(f"[playback] {len(d)} frames -> {args_cli.out}")
    return 0


if __name__ == "__main__":
    code = main()
    app.close()
    raise SystemExit(code)
