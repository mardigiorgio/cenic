# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a campaign wave's W&B runs to CSV for plotting.

One wide CSV per task with every logged scalar per iteration (long on
iterations, wide on metrics), plus summary.csv with one row per run: final
values, discovery iterations, run state. Run names are parsed for the arm
(K1/K2/K4/adaptive) and seed.

  ~/Documents/code/icra2027/.venv/bin/python scripts/experiments/export_campaign_csv.py \
      --wave hull16-v3 --tasks slide lift --out ~/Documents/code/icra2027/part2/results/campaign_2026-09-05_v3
"""

from __future__ import annotations

import argparse
import csv
import os
import re

import wandb

PAT = re.compile(r"(icf|mujoco)-(fixed|adaptive)-(slide|lift|plate|flip|tree)(?:-(K[0-9]+))?-s([0-9]+)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entity", default="mdigiorgio")
    ap.add_argument("--wave", default="hull16-v3")
    ap.add_argument("--tasks", nargs="+", default=["slide", "lift"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    api = wandb.Api(timeout=180)
    summary_rows = []
    for task in args.tasks:
        runs = list(api.runs(f"{args.entity}/icra2027-{task}", filters={"tags": args.wave}, order="+created_at"))
        rows, keys = [], set()
        for r in runs:
            m = PAT.search(r.name)
            if not m:
                continue
            solver, mode, _, rung, seed = m.groups()
            arm = "adaptive" if mode == "adaptive" else rung
            hist = list(r.scan_history())
            first05 = first50 = None
            last = {}
            for h in hist:
                it = h.get("_step")
                if it is None:
                    continue
                row = {
                    "task": task,
                    "run": r.name,
                    "solver": solver,
                    "arm": arm,
                    "seed": int(seed),
                    "iteration": int(it),
                    "state": r.state,
                }
                for k, v in h.items():
                    if k.startswith("_") or not isinstance(v, (int, float)):
                        continue
                    row[k] = v
                    last[k] = v
                    keys.add(k)
                s = h.get("Metrics/success_rate")
                if s is not None:
                    if first05 is None and s > 0.05:
                        first05 = int(it)
                    if first50 is None and s > 0.5:
                        first50 = int(it)
                rows.append(row)
            summary_rows.append(
                {
                    "task": task,
                    "run": r.name,
                    "solver": solver,
                    "arm": arm,
                    "seed": int(seed),
                    "state": r.state,
                    "iterations": max((rw["iteration"] for rw in rows if rw["run"] == r.name), default=0),
                    "first_iter_success_gt_0.05": first05,
                    "first_iter_success_gt_0.5": first50,
                    "final_success_rate": last.get("Metrics/success_rate"),
                    "final_success_rate_physical": last.get("Metrics/success_rate_physical"),
                    "final_pad_force_peak_N": last.get("Metrics/object_pose/pad_force_peak"),
                    "final_mean_reward": last.get("Train/mean_reward"),
                    }
            )
            print(f"  {task} {r.name[-30:]:30s} {r.state:9s} rows {sum(1 for rw in rows if rw['run'] == r.name):4d}")
        fixed = ["task", "run", "solver", "arm", "seed", "iteration", "state"]
        cols = fixed + sorted(keys)
        path = os.path.join(args.out, f"{task}_history.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for rw in sorted(rows, key=lambda x: (x["arm"], x["seed"], x["iteration"])):
                w.writerow(rw)
        print(f"wrote {path}: {len(rows)} rows x {len(cols)} columns")
    spath = os.path.join(args.out, "summary.csv")
    with open(spath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        for rw in sorted(summary_rows, key=lambda x: (x["task"], x["arm"], x["seed"])):
            w.writerow(rw)
    print(f"wrote {spath}: {len(summary_rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
