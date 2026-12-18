# SPDX-License-Identifier: BSD-3-Clause
"""Compare a frozen LBM actor under two or more physics resolutions.

The first file is a comparison point. No run is assumed to be ground truth.
"""

import argparse
import json
from pathlib import Path


def signature(report):
    """Only simulation resolution and solver may change within a comparison."""
    if not report["full_episode"] or not report.get("checkpoint_sha256"):
        raise ValueError("Expected a complete checkpoint evaluation")
    motion = report["motion"].copy()
    del motion["physics_dt"], motion["decimation"]
    results = report["outcomes"]
    if len(results) != report["worlds"] or set(results) - {"-", "+", "!"}:
        raise ValueError("Malformed per-world outcomes")
    if results.count("+") != report["successes"] or results.count("!") != report["faults"]:
        raise ValueError("Outcome totals disagree with the per-world results")
    return motion, {
        k: report[k]
        for k in (
            "task",
            "seed",
            "worlds",
            "steps",
            "checkpoint_sha256",
            "initial_pose_sha256",
            "geometry_sha256",
            "sampled",
            "mass_kg",
        )
    }


def compare(reference, other):
    if signature(reference) != signature(other):
        raise ValueError(
            "Mismatched checkpoint, geometry, poses, masses, controller, seed, worlds, horizon or action mode"
        )
    pairs = list(zip(reference["outcomes"], other["outcomes"], strict=True))
    return {
        "solver": other["solver"],
        "K": other["motion"]["decimation"],
        "worlds": len(pairs),
        "successes": other["successes"],
        "faults": other["faults"],
        "success_to_miss": pairs.count(("+", "-")),
        "miss_to_success": pairs.count(("-", "+")),
        "either_fault": sum("!" in pair for pair in pairs),
        "motion_audit_passed": other["motion_audit"]["passed"],
        "metrics": other["metrics"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text())
    rows = [compare(ref, ref)] + [compare(ref, json.loads(f.read_text())) for f in args.variants]
    print(ref["task"], ref["checkpoint"], "sampled" if ref["sampled"] else "mean")
    print("solver           K   success    faults   lost   gained   either_fault   audit")
    for row in rows:
        print(
            "{solver:<15} {K:>2}  {successes:>4}/{worlds:<4}  {faults:>5}  {success_to_miss:>5}  "
            "{miss_to_success:>7}  {either_fault:>13}   {motion_audit_passed}".format(**row)
        )
    if args.output:
        data = {"reference": str(args.reference), "trial": signature(ref)[1], "rows": rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
