"""Differential oracle for contact-solve changes: 64 hard-clutter worlds,
3 boundaries, adaptive march. Prints SHA256 of the final joint state and
the controller decision counters. A refactor that only removes discarded
work must reproduce every line bit-for-bit; a line that moves means the
physics moved and the change reverts (or is justified as a numerics
change with Marco). Requires the icra2027 checkout (scene + bench harness).

Baseline, frozen 2026-09-02 on the untouched tree at 04eabc9:
  joint_q   49efe51e6258ba54     joint_qd  c84f691c5248de84
  accepted 11503  rejected 6540  floor 0  solve_fail 0  march_iters 331

    VIRTUAL_ENV=$PWD/../.venv ../.venv/bin/python repro/oracle_march_clutter.py
"""
import hashlib, pathlib, sys
import numpy as np
import warp as wp
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # the repository root holds part1
from part1.bench.four_arms import build_model, make_arm

N = 64
model = build_model(N, scene="hard-clutter")
arm = make_arm(model, "icf-adaptive", scene="hard-clutter", tol=1e-3, max_substeps=4096)
s0, s1, ctrl = model.state(), model.state(), model.control()
for _ in range(3):
    s0, s1 = arm.boundary(s0, s1, ctrl)
wp.synchronize()
sv = arm.solver
q, qd = s0.joint_q.numpy(), s0.joint_qd.numpy()
print("joint_q  ", hashlib.sha256(q.tobytes()).hexdigest()[:16])
print("joint_qd ", hashlib.sha256(qd.tobytes()).hexdigest()[:16])
for name in ("accepted_count", "rejected_count", "floor_count", "solve_fail_count",
             "newton_iter_sum", "ls_iter_sum"):
    a = getattr(sv, name).numpy()
    print(f"{name:18s} sum={int(a.sum())} sha={hashlib.sha256(a.tobytes()).hexdigest()[:12]}")
print("march_iters", int(sv._march_iters.numpy()[0]))
print(f"sanity: max|qd|={np.abs(qd).max():.3f} nan={np.isnan(q).any() or np.isnan(qd).any()}")
