# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What one control step of the vision student's world costs, and what the per-step visual
re-draw costs on top: builds the DistillVision env at ``--num_envs`` (cameras on), steps it
with zero actions and reports ms per step after a warm-up, then times the per-env visual
re-draw (visual_dr.redraw_block) for a block of 32 envs and for every env. Run it under
different S2R_STUDENT_RES / S2R_RENDER_SCALE / S2R_VISUAL_ENVS_PER_STEP settings to price
a resolution or a re-draw rate before a distillation pays for it.

  PXR_WORK_THREAD_LIMIT=1 S2R_STUDENT_RES=128x96 S2R_RENDER_SCALE=4 \\
      ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_vision_step_cost.py --num_envs 256
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-DistillVision-v0")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=40)
AppLauncher.add_app_launcher_args(parser)
args_cli, extra = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")
app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_slide import visual_dr  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 9
    apply_solver_choice(env_cfg, "icf-adaptive")
    cams = [c for c in ("cam_high", "cam_low", "cam_wrist") if getattr(env_cfg.scene, c, None) is not None]
    render = (env_cfg.scene.cam_high.width, env_cfg.scene.cam_high.height)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    env.reset()
    zeros = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    with torch.inference_mode():
        for _ in range(10):
            env.step(zeros)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args_cli.steps):
            obs, *_ = env.step(zeros)
        torch.cuda.synchronize()
        step_ms = 1e3 * (time.perf_counter() - t0) / args_cli.steps
    per_step = env_cfg.events.visual_every_step.params["envs_per_step"]
    print(
        f"[cost] {u.num_envs} envs, cameras {cams}, render {render[0]}x{render[1]}, student "
        f"{visual_dr.OUT_W}x{visual_dr.OUT_H}, re-draw {per_step} envs/step: {step_ms:.1f} ms per control step "
        f"(obs {tuple(obs[cams[0]].shape)})"
    )
    term = u.event_manager.get_term_cfg("visual_every_step")
    for k in (32, u.num_envs):
        t0 = time.perf_counter()
        for _ in range(5):
            term.func(u, None, terms=term.params["terms"], envs_per_step=k)
        ms = 1e3 * (time.perf_counter() - t0) / 5
        print(f"[cost] re-draw of {k} envs (curtains, tabletop, mug, arm): {ms:.1f} ms")
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    app.close()
    raise SystemExit(code)
