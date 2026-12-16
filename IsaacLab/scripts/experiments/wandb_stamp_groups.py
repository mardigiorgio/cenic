# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stamp campaign runs so the W&B UI can GROUP them.

Tags are filterable but not groupable in W&B; grouping needs the run's
group/job_type attributes or a config column. This stamps every campaign
run (name icf-<fixed|adaptive>-<task>[-K*]-s42) with:
  config.exp_task = slide|lift|plate|flip|tree
  config.exp_rung = K1..K5 | K5wall | adaptive
  config.exp_wave = the campaign wave tag (e.g. hull16-v1, econ-v2), so waves split
and, where the API allows, run.group = task and run.job_type = rung.
Idempotent; safe to re-run while the campaign is producing new runs.

USAGE (single line)
  ~/Documents/code/icra2027/.venv/bin/python scripts/experiments/wandb_stamp_groups.py
"""

import re

import wandb

# IsaacLab prefixes the requested run name with its launch timestamp.
PAT = re.compile(r"(icf|mujoco)-(?:fixed|adaptive)-(slide|lift|plate|flip|tree)(?:-(K[0-9]+wall|K[0-9]+))?-s([0-9]+)$")


def main() -> int:
    api = wandb.Api()
    stamped = 0
    projects = ["mdigiorgio/icra2027"] + [
        f"mdigiorgio/icra2027-{t}" for t in ("slide", "lift", "plate", "flip", "tree")
    ]
    runs = []
    for proj in projects:
        try:
            runs.extend(api.runs(proj))
        except Exception:
            pass  # per-task project not created yet
    for r in runs:
        m = PAT.search(r.name or "")
        if not m:
            continue
        solver, task, rung, seed = m.groups()
        if rung is None:
            if "-adaptive-" not in (r.name or ""):
                continue  # fixed run without a rung: not a campaign name
            rung = "adaptive"
        changed = False
        if r.config.get("exp_task") != task:
            r.config["exp_task"] = task
            changed = True
        if r.config.get("exp_rung") != rung:
            r.config["exp_rung"] = rung
            changed = True
        if r.config.get("exp_k") != rung:
            r.config["exp_k"] = rung
            changed = True
        if r.config.get("exp_seed") != seed:
            r.config["exp_seed"] = seed
            changed = True
        if r.config.get("exp_solver") != solver:
            r.config["exp_solver"] = solver
            changed = True
        wave = next((t for t in (r.tags or []) if re.search(r"-v[0-9]+$", t)), None)
        if wave and r.config.get("exp_wave") != wave:
            r.config["exp_wave"] = wave
            changed = True
        try:
            if r.group != task:
                r.group = task
                changed = True
            if r.job_type != rung:
                r.job_type = rung
                changed = True
        except Exception:
            pass  # group/job_type not writable on this server version; config still is
        if changed:
            r.update()
            stamped += 1
            print(f"stamped {r.name}: exp_task={task} exp_rung={rung} tags={sorted(r.tags)}")
    print(f"done, {stamped} runs updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
