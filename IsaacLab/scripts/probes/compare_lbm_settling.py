# SPDX-License-Identifier: BSD-3-Clause
"""Measure residual motion in the utensil holder while the robot stays at home.

Use the same basename for --trace and --output with trossen_lbm.sh settle.
The input JSON reports must have matching .npz files covering every world.
Use --start_s to inspect one second starting at a specific time (default: last second).
"""

import argparse
import json
from collections import defaultdict
from itertools import combinations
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


def window(steps, start_s):
    """The probe samples a pre-step state at time zero and every 1/30 s."""
    first = steps - 30 if start_s is None else 30 * start_s
    if first < 0 or first + 30 > steps:
        raise ValueError("Select a complete second within the recorded time range")
    return slice(first, first + 30)


def measure(path, start_s=None):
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
    if not np.isclose(k * dt, 1 / 30, atol=1e-10, rtol=0) or report["steps"] < 60:
        raise ValueError("Use a 30 Hz controller and at least two seconds of data")
    samples = window(report["steps"], start_s)
    fixed["start_s"] = samples.start / 30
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
            row[label], tips[label] = residuals(trace[name][samples], offset)
    return fixed, row, tips


def matched_positions(rows, positions):
    """Pool matched world distances across all distinct pairs of replicate runs."""
    groups = defaultdict(list)
    keys = [(r["solver"], r["K"]) for r in rows]
    for i, j in combinations(range(len(rows)), 2):
        groups[tuple(sorted((keys[i], keys[j])))].append((i, j))
    results = []
    for ((a, ka), (b, kb)), pairs in sorted(groups.items()):
        row = {"a": f"{a}/{ka}", "b": f"{b}/{kb}", "pairs": pairs}
        for name in positions[0]:
            distances = np.concatenate(
                [np.linalg.norm(positions[i][name] - positions[j][name], axis=-1) for i, j in pairs]
            )
            row[name] = dict(distribution(distances), fraction_over_10mm=float(np.mean(distances > 10)))
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start_s", type=int, help="First whole second to sample, measured from reset")
    args = parser.parse_args()
    if len({p.resolve() for p in args.reports}) != len(args.reports):
        parser.error("Use distinct trials for replicates")
    trial, rows, positions = None, [], []
    print("Median across worlds of one-second RMS speed (mm/s) and position deviation (mm)")
    print("solver           K     fork       spoon        mug       fork tip   spoon tip   mug rim")
    for path in args.reports:
        fixed, row, tips = measure(path, args.start_s)
        if trial is not None and fixed != trial:
            raise ValueError("Initial poses, hulls, masses, controller, horizon, seed and worlds must match")
        trial = fixed
        rows.append(dict(row, report=str(path)))
        positions.append(tips)
        values = [row[obj][key]["median"] for key in ("speed_mm_s", "position_mm") for obj in ("fork", "spoon", "mug")]
        print(f"{row['solver']:<15} {row['K']:>2}", *(f"{v:>10.4f}" for v in values))
    pairs = matched_positions(rows, positions)
    print(f"Start {trial['start_s']:g} s. Matched mean positions, median/p95 (mm) and percentage over 10 mm")
    for pair in pairs:
        fields = [
            f"{name} {pair[name]['median']:.2f}/{pair[name]['p95']:.2f} {pair[name]['fraction_over_10mm']:.1%}"
            for name in positions[0]
        ]
        print(pair["a"], pair["b"], len(pair["pairs"]), "pairs", *fields)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(dict(trial=trial, rows=rows, paired_position_mm=pairs), indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
