"""Time the actual ICF patch builder or an adaptive boundary on a cube-plane scene.

Run the same script with each revision as the working directory (icf_warp_adaptive).
Example: python repro/bench_adaptive_contacts.py --stage boundary --device cuda:0 --graph
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import newton
import numpy as np
import warp as wp

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tests")]
import fixtures

from icf_warp import IcfAdaptiveParams, IcfParams, SolverICFAdaptive, solve
from icf_warp.patches import IcfContactPatches


def make_solver(model, params, dt):
    adaptive = IcfAdaptiveParams(dt_inner_init=dt)
    if model.device.is_cuda:
        return SolverICFAdaptive(model, params=params, adaptive=adaptive)
    # Warp forces CPU launch_tiled to one lane. Match the three kernel
    # factories' compile-time strides to that one lane on BOTH revisions.
    # Limit the override to construction of this small-scene benchmark.
    with patch.multiple(
        solve, _HESSIAN_TILE_THREADS=1, _ls_block_dim=lambda n, c: 1, single_tile_cholesky_block_dim=lambda n: 1
    ):
        return SolverICFAdaptive(model, params=params, adaptive=adaptive)


def run(args):
    newton.use_coord_layout_targets = True
    device = wp.get_device(args.device)
    n, cap, dt = args.worlds, args.capacity, 1.0 / 450
    scene = fixtures.free_cube(num_worlds=n, device=device, rigid_contact_max=n * cap)
    model, state, control = scene.newton_model, scene.newton_state, scene.newton_control
    q = state.joint_q.numpy().reshape(n, -1)
    q[:, 2] = 0.019  # 1 mm initial penetration
    state.joint_q.assign(q.flatten())
    state.joint_qd.zero_()
    state.clear_forces()
    params = IcfParams(max_rigid_contact=cap)
    if args.stage == "patch":
        ground, cubes = fixtures.find_shapes(model)
        entries = []
        for w in range(n):
            for i in range(args.contacts):
                x, y = (0.02 if i & 1 else -0.02), (0.02 if i & 2 else -0.02)
                entries.append((ground, cubes[w], (q[w, 0] + x, q[w, 1] + y, 0), (x, y, -0.02), (0, 0, 1)))
        contacts = fixtures.make_contacts(device, n * cap, entries)
        builder = IcfContactPatches(model, params=params)
        dt_world = fixtures.dt_world(model, dt)

        def step():
            builder.compute(state, contacts, control=control, dt=dt_world)
    else:
        solver = make_solver(model, params, dt)
        builder = solver.contact_patches
        pipeline = scene.collision_pipeline()
        contacts = pipeline.contacts()
        solver.attach_collision_pipeline(pipeline)
        out = model.state()

        def step():
            # Keep the input pose fixed across samples. The solver owns the
            # internal geometry queries, including the final sensor readout.
            solver.step(state, out, control, contacts, dt)

    for _ in range(args.warmup):
        step()
    wp.synchronize_device(device)
    if args.graph:
        with wp.ScopedCapture(device=device) as capture:
            step()

        def timed():
            wp.capture_launch(capture.graph)
    else:
        timed = step
    timed()
    wp.synchronize_device(device)
    times = []
    for _ in range(args.samples):
        start = time.perf_counter_ns()
        for _ in range(args.batch):
            timed()
        wp.synchronize_device(device)
        times.append((time.perf_counter_ns() - start) / (1e6 * args.batch))

    totals = builder.env_pair_total_wp.numpy()
    report = dict(
        vars(args),
        median_ms=float(np.median(times)),
        samples_ms=times,
        pairs=int(totals.sum()),
        scan_capacity=builder._last_scatter_dim,
    )
    if args.stage == "patch":
        assert np.all(totals == args.contacts)
    else:
        stats = solver.status_summary()
        assert stats["boundaries"] == args.warmup + 1 + args.samples * args.batch
        assert not stats["diverged_worlds"] and not stats["solve_failures"], stats
        assert totals.sum() > 0
        report["status"] = stats
        report["cpu_single_lane"] = device.is_cpu
        arrays = (
            out.joint_q,
            out.joint_qd,
            solver._ideal_dt,
            solver._last_dt_accepted,
            solver.accepted_count,
            solver.rejected_count,
            solver.diverged,
            solver._sim_time,
        )
        digest = hashlib.sha256()
        for a in arrays:
            data = a.numpy()
            assert np.all(np.isfinite(data))
            digest.update(data.tobytes())
        report["state_sha256"] = digest.hexdigest()
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("patch", "boundary"), default="patch")
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--contacts", type=int, default=4, help="contacts per world for patch only")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--batch", type=int, default=3)
    options = parser.parse_args()
    if min(options.worlds, options.capacity, options.warmup, options.samples, options.batch) <= 0:
        parser.error("sizes, warmup, samples and batch must be positive")
    if options.stage == "patch" and not 0 <= options.contacts <= options.capacity:
        parser.error("expected 0 <= contacts <= capacity")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    with wp.ScopedDevice(options.device):
        run(options)
