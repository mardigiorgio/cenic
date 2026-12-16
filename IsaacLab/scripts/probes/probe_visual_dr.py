# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the visual domain randomization of a vision env (Kit first) and dump a sheet.

Rows = successive forced re-draws of the scene randomizers (lights, ground, tabletop,
mug); columns = env 0's three rig cameras raw, env 1's cam_high raw, and env 0's
cam_high as the student receives it (augmented). The last step applies a LARGE camera
jitter and reports the mean absolute pixel change, which is zero if the USD pose edit
does not reach the renderer.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_visual_dr.py --out /tmp/vdr
"""

from __future__ import annotations

import argparse
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-DistillVision-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--rows", type=int, default=4)
parser.add_argument(
    "--gap", type=int, default=30, help="env steps between rows; material edits reach the render a few frames late"
)
parser.add_argument("--out", type=str, required=True)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_slide import visual_dr  # noqa: E402
from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import RIG_CAMERA_PRIMS  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def _frame(u, cam: str, env_id: int) -> np.ndarray:
    rgb = u.scene[cam].data.output["rgb"][env_id].cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return rgb[..., :3]


def _obs_frame(u, cam: str, env_id: int) -> np.ndarray:
    obs = u.observation_manager.compute()[cam][env_id]  # (3, H, W), zero-mean; shown re-centred at mid grey
    return (np.clip(obs.permute(1, 2, 0).cpu().numpy() + 0.5, 0, 1) * 255).astype(np.uint8)


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 42
    if args_cli.solver != "none":
        apply_solver_choice(env_cfg, args_cli.solver)
    # The probe drives every re-draw itself: park the env's own global timers so a
    # read-back after the gap reports exactly the values the render had time to show.
    for name in ("visual_lights", "visual_ground"):
        term = getattr(env_cfg.events, name, None)
        if term is not None:
            term.interval_range_s = (1.0e6, 1.0e6)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    os.makedirs(args_cli.out, exist_ok=True)
    env.reset()
    act_dim = u.action_manager.total_action_dim
    ids = torch.arange(args_cli.num_envs, device=u.device)
    em = u.event_manager
    scale = 3
    tiles: list[list[np.ndarray]] = []
    with torch.inference_mode():
        for r in range(args_cli.rows):
            if r > 0:  # force every scene randomizer, then let the renderer catch up
                visual_dr.randomize_lights(u, ids)
                visual_dr.randomize_ground_tint(u, ids)
                em.get_term_cfg("visual_tabletop").func(u, ids)
                em.get_term_cfg("visual_mug").func(u, ids)
            for _ in range(3):
                env.step(torch.zeros(args_cli.num_envs, act_dim, device=u.device))
            row = [_frame(u, c, 0) for c in ("cam_high", "cam_low", "cam_wrist")] + [
                _frame(u, "cam_high", 1),
                _obs_frame(u, "cam_high", 0),
            ]
            tiles.append(row)
            stage = sim_utils.get_current_stage()
            dome = stage.GetPrimAtPath("/World/light").GetAttribute("inputs:intensity").Get()
            tint = (
                stage.GetPrimAtPath("/World/GroundPlane/Looks/theGrid/Shader").GetAttribute("inputs:diffuse_tint").Get()
            )
            tab = (
                stage.GetPrimAtPath(
                    f"{u.scene.env_ns}/env_0/Robot/tabletop_link/visuals/tabletop_link/node_STL_BINARY_/Looks/DefaultMaterial/DefaultMaterial"
                )
                .GetAttribute("inputs:diffuse_color_constant")
                .Get()
            )
            f0 = row[0].astype(np.float32)
            g = f0[:8, :8].mean(axis=(0, 1)).round(0)  # top-left of cam_high: ground
            print(
                f"[vdr] row {r}: dome {dome!s:>8}  ground tint {tint}  env0 tabletop {tab}  |  "
                f"env0 cam_high mean {f0.mean():.1f} R-G {(f0[..., 0] - f0[..., 1]).mean():.1f} ground px {g}"
            )
        # camera jitter check: large offsets so the change is unmistakable if the edit reaches the render
        before = _frame(u, "cam_high", 0).astype(np.float32)
        visual_dr.jitter_camera_pose(u, ids, cameras=tuple(RIG_CAMERA_PRIMS.values()), pos_m=0.05, rot_deg=10.0)
        for _ in range(3):
            env.step(torch.zeros(args_cli.num_envs, act_dim, device=u.device))
        after = _frame(u, "cam_high", 0).astype(np.float32)
        print(f"[vdr] camera jitter (5 cm, 10 deg): mean |dpixel| = {np.abs(after - before).mean():.2f} / 255")
        tiles.append(
            [_frame(u, c, 0) for c in ("cam_high", "cam_low", "cam_wrist")]
            + [_frame(u, "cam_high", 1), _obs_frame(u, "cam_high", 0)]
        )
    h, w = tiles[0][0].shape[:2]
    labels = ["env0 cam_high", "env0 cam_low", "env0 wrist", "env1 cam_high", "env0 cam_high AS OBSERVED"]
    sheet = Image.new("RGB", (5 * (w * scale + 4), len(tiles) * (h * scale + 4) + 14), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for j, lab in enumerate(labels):
        d.text((j * (w * scale + 4) + 3, 1), lab, fill=(255, 255, 0))
    for i, row in enumerate(tiles):
        for j, im in enumerate(row):
            tile = Image.fromarray(im).resize((w * scale, h * scale), Image.NEAREST)
            sheet.paste(tile, (j * (w * scale + 4), 14 + i * (h * scale + 4)))
    d.text((3, 14 + (len(tiles) - 1) * (h * scale + 4) + 2), "after 5 cm / 10 deg camera jitter", fill=(255, 128, 0))
    path = os.path.join(args_cli.out, "visual_dr_sheet.png")
    sheet.save(path)
    print(f"[vdr] wrote {path}")
    env.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
