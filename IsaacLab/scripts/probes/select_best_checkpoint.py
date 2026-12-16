# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pick the checkpoint of an rsl_rl run whose success held up, not the last one.

Distillation and PPO runs drift or collapse after their best stretch, so exporting the
last checkpoint ships whatever the run ended on. This reads the training stdout the
pipeline logs (``Learning iteration k/N`` headers and the ``Metrics/success_rate`` line
of each iteration), and for every saved ``model_<k>.pt`` scores the mean success over
the ``--window`` iterations ending at k. Prints the best checkpoint name (stdout, one
line) so a chain can substitute it, and the table on stderr.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/select_best_checkpoint.py \\
      --run logs/rsl_rl/trossen_mug_lift/<run> --log runlogs/.../queue.log [--window 20]

The log may hold several runs: ``--run`` narrows it to the block that starts after the
``--run``'s folder name is first printed, or pass ``--start_after`` with any marker line.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", type=str, required=True, help="run folder holding model_<k>.pt files")
parser.add_argument("--log", type=str, required=True, help="training stdout log")
parser.add_argument("--window", type=int, default=20, help="iterations averaged before each checkpoint")
parser.add_argument(
    "--start_after", type=str, default="", help="only read the log after this marker (default: the run folder's name)"
)
parser.add_argument("--min_iteration", type=int, default=0, help="ignore checkpoints below this iteration")
args = parser.parse_args()

marker = args.start_after or os.path.basename(os.path.normpath(args.run))
it_re = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
succ_re = re.compile(r"Metrics/success_rate:\s*([0-9.eE+-]+)")
term_re = re.compile(r"Episode_Termination/\w+:\s*([0-9.eE+-]+)")
success: dict[int, float] = {}
finished: dict[int, float] = {}  # sum of the termination fractions: 0 = no episode ended this iteration
armed = not marker
current = None
with open(args.log, "rb") as f:
    for raw in f:
        line = raw.decode("utf-8", "replace")
        if not armed:
            armed = marker in line
            continue
        m = it_re.search(line)
        if m:
            current = int(m.group(1))
            continue
        m = succ_re.search(line)
        if m and current is not None:
            success[current] = float(m.group(1))
        m = term_re.search(line)
        if m and current is not None:
            finished[current] = finished.get(current, 0.0) + float(m.group(1))
# An iteration in which no episode ended logs every episode metric as 0 (a resumed run starts
# with synchronized episodes, so most iterations are like that); those carry no information.
success = {k: v for k, v in success.items() if finished.get(k, 1.0) > 0}

ckpts = sorted(int(m.group(1)) for n in os.listdir(args.run) if (m := re.fullmatch(r"model_(\d+)\.pt", n)))
if not ckpts:
    sys.exit(f"no model_<k>.pt in {args.run}")
if not success:
    sys.exit(f"no Metrics/success_rate lines after marker {marker!r} in {args.log}")

rows = []
for k in ckpts:
    if k < args.min_iteration:
        continue
    vals = [success[i] for i in range(k - args.window + 1, k + 1) if i in success]
    if vals:
        rows.append((k, sum(vals) / len(vals), len(vals)))
if not rows:
    sys.exit("no checkpoint has logged iterations in its window")
best = max(rows, key=lambda r: (r[1], r[0]))
print("checkpoint  mean success over the window  iterations seen", file=sys.stderr)
for k, mean, n in rows:
    flag = "  <- best" if k == best[0] else ""
    print(f"model_{k}.pt  {mean:.3f}  {n}{flag}", file=sys.stderr)
print(f"model_{best[0]}.pt")
