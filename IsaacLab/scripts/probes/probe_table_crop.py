# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Where the tabletop sits in each rig camera, and the crop that keeps only it.

The two mast cameras are fixed, so the tabletop occupies a fixed box in their frames.
This projects the tabletop's four corners through each camera's authored intrinsics and
pose (the vendor's calibrated prims), prints the normalized box (x0, y0, x1, y1) the
student crops to (visual_dr.TABLE_CROP), and writes a full-resolution render per camera
with the box drawn plus the cropped 80 x 60 view the student sees, for the comparison
against the rig's own frames.

``--check`` re-derives the boxes and compares them with the constants in visual_dr, then
feeds the sim's raw frames through the deploy runtime's image path and compares with the
observation term's output (augmentation off): the crop is one function on both sides
of the contract or this fails.

  PXR_WORK_THREAD_LIMIT=1 ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_table_crop.py --out /tmp/crop
"""

from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-DistillVision-v0")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--check", action="store_true", help="compare with visual_dr.TABLE_CROP and the runtime")
parser.add_argument("--tol", type=float, default=0.01, help="normalized box tolerance for --check")
parser.add_argument("--seed", type=int, default=7, help="env seed (the visual DR draws follow it)")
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

import isaaclab.utils.math as math_utils  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_slide import visual_dr  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

RENDER_W, RENDER_H = 640, 480  # the D405 colour stream the rig delivers
# tabletop extents in the env frame (its origin is the tabletop centre), top face
TABLE_X, TABLE_Y, TABLE_Z = (-0.38, 0.37), (-0.61, 0.61), 0.02
# What each camera keeps: the slab the mug and the gripper pushing it can occupy, from
# short of the spawn square to the far edge (the mug only ever moves away from the
# masts, the slide goal is on the far side), the mug's height with a margin. The top-down
# camera keeps a band of the width around the slide lane; the low camera, at the near
# edge, keeps the full width and everything down to the frame's bottom edge (Marco,
# 2026-09-11), since the near tabletop is empty table anyway.
# The top-down camera keeps the tabletop lane itself (h = 0): its far edge lands on the
# far rail (a raised slab's far corners would project beyond it onto the floor) and its
# near edge on the table's near edge (Marco, 2026-09-11). "flat_far" keeps only the far
# side of a raised region at table height.
REGIONS = {
    "cam_high": {"x": (-0.38, 0.36), "y": (-0.40, 0.40), "h": 0.0},
    "cam_low": {"x": (-0.12, 0.37), "y": TABLE_Y, "h": 0.12, "bottom": 1.0},
}


def project_box(sensor, env_origin: torch.Tensor, region: dict) -> tuple[float, float, float, float]:
    """Normalized (x0, y0, x1, y1) bounding box of the region's slab in the frame."""
    k = sensor.data.intrinsic_matrices.torch[0].to(torch.float64)
    t = sensor.data.pos_w.torch[0].to(torch.float64)
    q = sensor.data.quat_w_ros.torch[0].to(torch.float64)  # (x, y, z, w); x right, y down, z forward
    if float(k[0, 0]) <= 0.0:
        raise RuntimeError(f"{sensor.cfg.prim_path}: intrinsics not populated ({k.tolist()})")
    x_near, x_far = region["x"]
    top = TABLE_Z + region["h"]
    corners = torch.tensor(
        [[x, y, z] for z in (TABLE_Z, top) for x in (x_near, x_far) for y in region["y"]],
        dtype=torch.float64,
        device=k.device,
    )
    if region.get("flat_far"):
        corners[(corners[:, 0] == x_far) & (corners[:, 2] == top), 2] = TABLE_Z
    corners = corners + env_origin.to(torch.float64)
    p_cam = math_utils.quat_apply_inverse(q.expand(8, 4), corners - t)
    # the low camera sits at the table's edge: clip each face's quad to the plane z = near
    # in camera space (corners beside or behind the camera project nowhere), then the box
    # of every clipped vertex; a full-width band of the image is the honest answer there
    near = 0.02
    poly = []
    for face in ([0, 1, 3, 2], [4, 5, 7, 6]):  # bottom and top quads, corners around the perimeter
        for a, b in zip(face, face[1:] + face[:1]):
            pa, pb = p_cam[a], p_cam[b]
            if pa[2] > near:
                poly.append(pa)
            if (pa[2] > near) != (pb[2] > near):
                s = (near - pa[2]) / (pb[2] - pa[2])
                poly.append(pa + s * (pb - pa))
    if len(poly) < 3:
        raise RuntimeError("the table volume is not in front of the camera")
    p_cam = torch.stack(poly)
    uv = (k @ p_cam.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    w, h = float(sensor.cfg.width), float(sensor.cfg.height)
    x0, y0 = float(uv[:, 0].min() / w), float(uv[:, 1].min() / h)
    x1, y1 = float(uv[:, 0].max() / w), float(uv[:, 1].max() / h)
    clamp = lambda v: min(max(v, 0.0), 1.0)  # noqa: E731
    return clamp(x0), clamp(y0), clamp(x1), clamp(region.get("bottom", y1))


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    apply_solver_choice(env_cfg, "icf-adaptive")
    cams = [c for c in ("cam_high", "cam_low", "cam_wrist") if getattr(env_cfg.scene, c, None) is not None]
    for c in cams:
        getattr(env_cfg.scene, c).width, getattr(env_cfg.scene, c).height = RENDER_W, RENDER_H
        grp = getattr(env_cfg.observations, c, None)
        if grp is not None:
            for key in ("color_gain", "contrast", "brightness", "shift_px", "noise_std"):
                grp.image.params[key] = 0.0
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    print("[crop] env built", flush=True)
    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(5):  # let the arm settle at home and the render pipeline fill
            obs, *_ = env.step(torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device))
    os.makedirs(args_cli.out, exist_ok=True)
    boxes = {}
    failures = 0
    for c in cams:
        sensor = u.scene.sensors[c]
        if c not in REGIONS:
            continue
        box = project_box(sensor, u.scene.env_origins[0], REGIONS[c])
        boxes[c] = box
        frame = sensor.data.output["rgb"][0].detach().cpu().numpy().astype(np.uint8)
        h, w = frame.shape[:2]
        px = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
        print(f"[crop] {c}: normalized box {tuple(round(v, 4) for v in box)} = pixels {px} of {w}x{h}")
        im = Image.fromarray(frame)
        ImageDraw.Draw(im).rectangle(px, outline=(255, 0, 0), width=3)
        im.save(os.path.join(args_cli.out, f"{c}_full_box.png"))
        crop = Image.fromarray(frame[px[1] : px[3], px[0] : px[2]])
        crop.resize((visual_dr.OUT_W, visual_dr.OUT_H), Image.BOX).resize((640, 480), Image.NEAREST).save(
            os.path.join(args_cli.out, f"{c}_student_view.png")
        )
        if args_cli.check and c in visual_dr.TABLE_CROP:
            ref = visual_dr.TABLE_CROP[c]
            err = max(abs(a - b) for a, b in zip(box, ref))
            ok = err <= args_cli.tol
            failures += 0 if ok else 1
            print(f"[crop] {c}: TABLE_CROP {ref} vs projected, max err {err:.4f} -> {'PASS' if ok else 'FAIL'}")
    if args_cli.check:
        # the runtime's image path on the sim's raw frame must equal the observation term
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
        from vision_student_runtime import table_view_tensor

        for c in cams:
            if c not in visual_dr.TABLE_CROP:
                continue
            frame = u.scene.sensors[c].data.output["rgb"][0].detach().cpu().numpy().astype(np.uint8)
            rt = table_view_tensor(
                frame, visual_dr.TABLE_CROP[c], (visual_dr.OUT_H, visual_dr.OUT_W), torch.device("cpu")
            )
            sim = obs[c][0].detach().cpu()
            err = float((rt - sim).abs().max())
            ok = err <= 1e-5 and tuple(rt.shape) == tuple(sim.shape)
            failures += 0 if ok else 1
            print(
                print(
                    f"[crop] {c}: runtime vs sim term, shapes {tuple(rt.shape)} {tuple(sim.shape)}, "
                    f"max err {err:.2e} -> {'PASS' if ok else 'FAIL'}"
                )
            )
        print(f"[crop] {'ALL PASS' if failures == 0 else f'{failures} FAILURES'}")
    print("[crop] TABLE_CROP = {")
    for c, b in boxes.items():
        print(f'[crop]     "{c}": ({b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}, {b[3]:.4f}),')
    print("[crop] }")
    env.close()
    return 1 if failures else 0


if __name__ == "__main__":
    code = main()
    app.close()
    raise SystemExit(code)
