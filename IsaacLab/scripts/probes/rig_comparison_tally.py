# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Success rates per policy from the hand-kept rig trial sheet, with intervals and a test.

The sheet (CSV) has one row per trial: time, policy, goal_time_periods, mug_ahead_cm,
mug_left_cm, success (1/0), note. Prints, per policy, trials / successes / rate with the
Wilson 95 % interval; for two policies also the difference of rates with its Wald 95 %
interval and Fisher's exact p (two-sided).

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/rig_comparison_tally.py --csv trials.csv [--goal_time 10]
"""

from __future__ import annotations

import argparse
import csv
import math
from itertools import combinations

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--csv", type=str, required=True)
parser.add_argument("--goal_time", type=float, default=None, help="keep only trials at this goal_time_periods")
args = parser.parse_args()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """P(table at least as extreme) for [[a, b], [c, d]] with fixed margins."""
    n = a + b + c + d
    r1, c1 = a + b, a + c

    def p_of(x: int) -> float:
        return math.exp(
            math.lgamma(r1 + 1)
            + math.lgamma(n - r1 + 1)
            + math.lgamma(c1 + 1)
            + math.lgamma(n - c1 + 1)
            - math.lgamma(n + 1)
            - math.lgamma(x + 1)
            - math.lgamma(r1 - x + 1)
            - math.lgamma(c1 - x + 1)
            - math.lgamma(n - r1 - c1 + x + 1)
        )

    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    p_obs = p_of(a)
    return min(1.0, sum(p_of(x) for x in range(lo, hi + 1) if p_of(x) <= p_obs * (1 + 1e-9)))


counts: dict[str, list[int]] = {}
with open(args.csv, newline="") as f:
    for row in csv.DictReader(f):
        if not row.get("policy") or row.get("success", "").strip() == "":
            continue
        if args.goal_time is not None and float(row.get("goal_time_periods") or "nan") != args.goal_time:
            continue
        k, n = counts.setdefault(row["policy"].strip(), [0, 0])
        counts[row["policy"].strip()] = [k + int(float(row["success"])), n + 1]

print("policy | trials | successes | rate | Wilson 95 %")
for name, (k, n) in counts.items():
    lo, hi = wilson(k, n)
    print(f"{name} | {n} | {k} | {k / n if n else 0:.2f} | [{lo:.2f}, {hi:.2f}]")
for (na, (ka, nna)), (nb, (kb, nnb)) in combinations(counts.items(), 2):
    if nna == 0 or nnb == 0:
        continue
    pa, pb = ka / nna, kb / nnb
    se = math.sqrt(pa * (1 - pa) / nna + pb * (1 - pb) / nnb)
    print(
        f"{na} minus {nb}: {pa - pb:+.2f} [{pa - pb - 1.96 * se:+.2f}, {pa - pb + 1.96 * se:+.2f}],"
        f" Fisher exact p = {fisher_two_sided(ka, nna - ka, kb, nnb - kb):.3f}"
    )
