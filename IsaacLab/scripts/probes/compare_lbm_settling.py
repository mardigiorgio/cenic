# SPDX-License-Identifier: BSD-3-Clause
"""Measure residual motion in the utensil holder while the robot stays at home.

Use the same basename for --trace and --output with trossen_lbm.sh settle.
The input JSON reports must have matching .npz files covering every world.
All statistics use the final second at the robot sample rate (30 Hz).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def distribution(values):
    return dict(zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]).tolist(), strict=True))


def residuals(state, offset):
    """Per-world RMS root speed and displacement about each world's own mean."""
    states = np.asarray(state, dtype=np.float64)
    if states.ndim != 3 or states.shape[-1] != 13 or not np.isfinite(states).all():
        raise ValueError("Expected finite [frame, world, 13] rigid-body states")
    rotation = Rotation.from_quat(states[..., 3:7].reshape(-1, 4))
    tip = states[..., :3] + rotation.apply(offset).reshape(states.shape[:2] + (3,))
    relative = tip - tip.mean(axis=0, keepdims=True)
    result = {}
    for name, values in (("speed_mm_s", states[..., 7:10]), ("position_mm", relative)):
        rms = 1000 * np.sqrt((values**2).sum(axis=-1).mean(axis=0))
        result[name] = distribution(rms)
    return result, tip.mean(axis=0) * 1000


def measure(path):
    report = json.loads(path.read_text())
    if (
        "UtensilSort" not in report["task"]
        or report["checkpoint"]
        or report["faults"]
        or not report["motion_audit"]["passed"]
        or report["motion_audit"]["max_command_rad_s"] != 0
    ):
        raise ValueError(f"Expected an idle, fault-free utensil fixture at {path}")
    fixed = {
        key: report[key]
        for key in ("task", "seed", "worlds", "initial_pose_sha256", "geometry_sha256", "mass_kg", "steps")
    }
    motion = report["motion"].copy()
    k = motion.pop("decimation")
    dt = motion.pop("physics_dt")
    fixed["controller"] = motion
    frames = round(1 / (k * dt))
    if frames != 30 or report["steps"] < 2 * frames:
        raise ValueError("Use a 30 Hz controller and at least two seconds of data")
    row = {"solver": report["solver"], "K": k, "dt_ms": dt * 1000}
    tips = {}
    with np.load(path.with_suffix(".npz")) as trace:
        if trace["alive"].shape != (report["steps"], report["worlds"]) or not trace["alive"].all():
            raise ValueError("Trace every world from start to finish using --trace_worlds NUM_ENVS")
        if trace["actions"].any():
            raise ValueError("Actions must be zero during the passive test")
        for label, name in (("fork", "object"), ("spoon", "spoon"), ("mug", "cup")):
            # The handles extend to +51 mm along local X. The mug rim is at +97 mm in Z.
            offset = [0.045, 0, 0] if label != "mug" else [0, 0, 0.097]
            row[label], tips[label] = residuals(trace[name][-frames:], offset)
    return fixed, row, tips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    trial, rows, positions = None, [], []
    print("Median across worlds of final-second RMS speed (mm/s) and position deviation (mm)")
    print("solver           K     fork       spoon        mug       fork tip   spoon tip   mug rim")
    for path in args.reports:
        fixed, row, tips = measure(path)
        if trial is not None and fixed != trial:
            raise ValueError("Initial poses, hulls, masses, controller, horizon, seed and worlds must match")
        trial = fixed
        rows.append(row)
        positions.append(tips)
        values = [row[obj][key]["median"] for key in ("speed_mm_s", "position_mm") for obj in ("fork", "spoon", "mug")]
        print(f"{row['solver']:<15} {row['K']:>2}", *(f"{v:>10.4f}" for v in values))
    pairs = []
    print("Matched mean positions (mm), median and p95 across worlds")
    for i, first in enumerate(positions):
        for j, second in enumerate(positions[i + 1 :], i + 1):
            pair = {"i": i, "j": j}
            for name in first:
                pair[name] = distribution(np.linalg.norm(first[name] - second[name], axis=-1))
            pairs.append(pair)
            fields = [f"{name} {pair[name]['median']:.2f}/{pair[name]['p95']:.2f}" for name in first]
            print(args.reports[i].stem, args.reports[j].stem, *fields)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(dict(trial=trial, rows=rows, paired_position_mm=pairs), indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
