# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The spread a checkpoint's input normalizer has recorded for each observation term.

The actor divides every input by the running standard deviation of all the values it has seen. A term whose spread is
set by a few runaway values (a mug falling without end) is divided by that spread, and the task's own variation of the
term shrinks with it. Reads the checkpoints only (no simulation): per term, the newest history entry's mean and
standard deviation per component.

``--layout`` gives the policy group's terms as name:components in order; the group's history length follows from the
normalizer's size. ``--max_std name:value`` fails (exit 1) when a component of that term has a larger spread.

    python scripts/probes/hang_obs_normalizer.py logs/rsl_rl/<exp>/<run>/model_100.pt --max_std object_position:0.3
"""

from __future__ import annotations

import argparse
import sys

import torch

STD_HANG_LAYOUT = (
    "joint_pos:8,joint_vel:8,contact:6,object_position:3,object_orientation:4,"
    "target_object_position:7,actions:8,action_anchor:6"
)


def term_statistics(state: dict, layout: list[tuple[str, int]]) -> dict[str, tuple[list[float], list[float]]]:
    """Mean and standard deviation per component of each term's newest history entry."""
    mean = next(v for k, v in state.items() if k.endswith("obs_normalizer._mean")).flatten()
    std = next(v for k, v in state.items() if k.endswith("obs_normalizer._std")).flatten()
    per_entry = sum(d for _, d in layout)
    if mean.numel() % per_entry:
        raise SystemExit(f"the normalizer holds {mean.numel()} inputs, not a multiple of the layout's {per_entry}")
    hist = mean.numel() // per_entry
    out, start = {}, 0
    for name, d in layout:
        newest = slice(start + (hist - 1) * d, start + hist * d)
        out[name] = ([float(x) for x in mean[newest]], [float(x) for x in std[newest]])
        start += hist * d
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--layout", type=str, default=STD_HANG_LAYOUT)
    parser.add_argument("--max_std", nargs="*", default=[], help="name:value bounds on a term's largest spread")
    parser.add_argument(
        "--part", type=str, default="actor_state_dict", choices=("actor_state_dict", "critic_state_dict")
    )
    args = parser.parse_args()
    layout = [(n, int(d)) for n, d in (item.split(":") for item in args.layout.split(","))]
    bounds = {n: float(v) for n, v in (item.split(":") for item in args.max_std)}
    ok = True
    for path in args.checkpoints:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        stats = term_statistics(ckpt[args.part], layout)
        print(f"== {path} (iteration {ckpt.get('iter')})")
        for name, (mean, std) in stats.items():
            flag = ""
            if name in bounds:
                good = max(std) <= bounds[name]
                ok &= good
                flag = f"  [{'PASS' if good else 'FAIL'}: largest spread {max(std):.3g} against {bounds[name]:g}]"
            print(f"  {name:24s} mean {[round(x, 3) for x in mean]} std {[round(x, 3) for x in std]}{flag}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
