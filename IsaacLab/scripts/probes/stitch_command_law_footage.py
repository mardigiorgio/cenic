# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Put the clips of probe_command_law_footage.py side by side, one panel per command law.

Each panel is a law's clip of the filmed world with a strip under it: the speed of the mug's handle loop over the whole
clip on one scale for every panel, a mark wherever the mug pressed on the tree, a line at every jump of the target and
a cursor at the frame shown. The clips are comparable only if they replay the same commands, so the stitch refuses
clips whose command digests, step counts or step sizes differ.

    python scripts/probes/stitch_command_law_footage.py --dir /tmp/footage \
        --panels today="today" cap_lowpass="cap + low pass" cap_only="cap only" --out /tmp/footage/command_laws.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import imageio_ffmpeg
import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dir", type=str, required=True, help="where <tag>.mp4 and <tag>.json are")
parser.add_argument("--panels", type=str, nargs="+", required=True, help="<tag>=<label>, left to right")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--strip", type=int, default=150, help="height of the speed strip [px]")
parser.add_argument("--touch_n", type=float, default=1.0, help="[N] the mug presses on the tree above this")
args = parser.parse_args()

INK, FAINT, HIT, CURSOR, PAPER = (40, 40, 40), (200, 200, 200), (40, 40, 220), (0, 140, 255), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def segment_runs(names: list[str]) -> list[tuple[str, int, int]]:
    """The runs of equal segment names: (name, first step, one past the last)."""
    runs, start = [], 0
    for i in range(1, len(names) + 1):
        if i == len(names) or names[i] != names[start]:
            runs.append((names[start], start, i))
            start = i
    return runs


def main() -> int:
    panels = []
    for item in args.panels:
        tag, _, label = item.partition("=")
        with open(os.path.join(args.dir, f"{tag}.json")) as f:
            data = json.load(f)
        panels.append(
            {
                "tag": tag,
                "label": label or tag,
                "data": data,
                "cap": cv2.VideoCapture(os.path.join(args.dir, f"{tag}.mp4")),
            }
        )
    first = panels[0]["data"]
    for p in panels:
        d = p["data"]
        same = (d["commands_sha256"], d["steps"], d["step_dt"]) == (
            first["commands_sha256"],
            first["steps"],
            first["step_dt"],
        )
        frames = int(p["cap"].get(cv2.CAP_PROP_FRAME_COUNT))
        if not same or frames != d["steps"] or not d["pass"]:
            why = f"same commands {same}, frames {frames} of {d['steps']}, checks {d['pass']}"
            print(f"[stitch] {p['tag']}: not comparable ({why})")
            return 1
    steps, dt = first["steps"], first["step_dt"]
    w, h = int(panels[0]["cap"].get(cv2.CAP_PROP_FRAME_WIDTH)), int(panels[0]["cap"].get(cv2.CAP_PROP_FRAME_HEIGHT))
    trace = first["filmed_world_trace"]
    runs = segment_runs(trace["segment"])
    # a jump of the target: the first step whose target differs from the step before
    target = np.array(trace["q_target"])
    waypoint_run = next(r for r in runs if r[0] == "waypoints")
    jumps = [i for i in range(waypoint_run[1] + 1, waypoint_run[2]) if np.abs(target[i] - target[i - 1]).max() > 1e-6]
    top = max(max(p["data"]["filmed_world_trace"]["loop_speed"]) for p in panels)
    top = float(np.ceil(top * 10.0) / 10.0)
    sh = args.strip
    pad_top, pad_bottom = 22, 20

    def x_of(step: int) -> int:
        return int(round(step * (w - 1) / max(steps - 1, 1)))

    def y_of(speed: float) -> int:
        return int(round(pad_top + (1.0 - min(speed / top, 1.0)) * (sh - pad_top - pad_bottom)))

    strips = []
    for p in panels:
        t = p["data"]["filmed_world_trace"]
        s = np.full((sh, w, 3), 255, np.uint8)
        for _, a, _ in runs[1:]:
            cv2.line(s, (x_of(a), 0), (x_of(a), sh - 1), INK, 1)
        for i in jumps:
            cv2.line(s, (x_of(i), pad_top), (x_of(i), sh - pad_bottom), FAINT, 1)
        cv2.line(s, (0, y_of(0.0)), (w - 1, y_of(0.0)), FAINT, 1)
        pts = np.array([[x_of(i), y_of(v)] for i, v in enumerate(t["loop_speed"])], np.int32)
        cv2.polylines(s, [pts], False, INK, 1, cv2.LINE_AA)
        for i, force in enumerate(t["tree_force"]):
            if force > args.touch_n:
                cv2.line(s, (x_of(i), pad_top - 14), (x_of(i), pad_top - 6), HIT, 2)
        for name, a, b in runs:
            label = {"waypoints": "jumps to standing targets"}.get(name, name)
            size = cv2.getTextSize(label, FONT, 0.42, 1)[0]
            cv2.putText(s, label, (max(2, (x_of(a) + x_of(b) - size[0]) // 2), sh - 6), FONT, 0.42, INK, 1, cv2.LINE_AA)
        cv2.putText(s, f"mug speed, {top:g} m/s at the top", (4, 12), FONT, 0.42, INK, 1, cv2.LINE_AA)
        hit_label = "tree pressed"
        size = cv2.getTextSize(hit_label, FONT, 0.42, 1)[0]
        cv2.putText(s, hit_label, (w - size[0] - 4, 12), FONT, 0.42, HIT, 1, cv2.LINE_AA)
        strips.append(s)

    gap = 4
    width = len(panels) * w + (len(panels) - 1) * gap
    width += width % 2
    height = h + sh
    height += height % 2
    writer = imageio_ffmpeg.write_frames(
        args.out,
        (width, height),
        fps=round(1.0 / dt),
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "18"],
        macro_block_size=1,
    )
    writer.send(None)
    for i in range(steps):
        canvas = np.full((height, width, 3), 255, np.uint8)
        for k, p in enumerate(panels):
            ok, frame = p["cap"].read()
            if not ok:
                print(f"[stitch] {p['tag']}: frame {i} missing")
                return 1
            x0 = k * (w + gap)
            size = cv2.getTextSize(p["label"], FONT, 0.7, 2)[0]
            cv2.rectangle(frame, (6, 6), (size[0] + 18, size[1] + 20), PAPER, -1)
            cv2.putText(frame, p["label"], (12, size[1] + 13), FONT, 0.7, INK, 2, cv2.LINE_AA)
            strip = strips[k].copy()
            cv2.line(strip, (x_of(i), 0), (x_of(i), sh - 1), CURSOR, 2)
            canvas[:h, x0 : x0 + w] = frame
            canvas[h : h + sh, x0 : x0 + w] = strip
        writer.send(np.ascontiguousarray(canvas))
    writer.close()
    shape = f"{steps} frames at {round(1.0 / dt)} fps, {width} x {height}, speed scale {top:g} m/s"
    print(f"[stitch] {args.out}: {shape}, panels {[p['tag'] for p in panels]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
