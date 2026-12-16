"""Benchmark ICF against Newton's own solvers on the same example.

    uv run python benchmark_newton.py --example pyramid --solvers icf,mujoco
    uv run python benchmark_newton.py --example robot_g1 --solvers icf,mujoco \
        --world-count 256 --frames 500

The world count is set with the example's own `--world-count` flag, which is
forwarded through to its parser like any other unrecognized flag.

Each solver gets its own freshly-built copy of the example, so they run the
identical model, world count and timestep; the only difference is the solver
class. Reported numbers are wall-clock over `--frames` example steps after
`--warmup` untimed steps (which absorb kernel compilation and CUDA graph
capture), with a device sync around the timed region.

Every solver, ICF included, runs under the example's own CUDA graph capture, so
the comparison is like-for-like.
"""

from __future__ import annotations

import argparse
import statistics
import time
import traceback

import warp as wp

from run_newton_example import SOLVER_CHOICES, build_example, solver_kwargs_for


def _solver_memory_bytes(example) -> int | None:
    """Total bytes of solver-owned buffers, when the solver reports them."""
    solver = getattr(example, "solver", None)
    report = getattr(solver, "report_buffer_bytes", None)
    if report is None:
        return None
    try:
        return int(sum(report().values()))
    except Exception:  # noqa: BLE001 - memory reporting is optional, never fatal
        return None


def _time_example(example, frames: int, warmup: int) -> tuple[float, list[float]]:
    """Run `example.step()`; return (total seconds over `frames`, per-step secs)."""
    device = wp.get_device()
    for _ in range(warmup):
        example.step()
    wp.synchronize_device(device)

    per_step = []
    start = time.perf_counter()
    for _ in range(frames):
        t0 = time.perf_counter()
        example.step()
        wp.synchronize_device(device)
        per_step.append(time.perf_counter() - t0)
    wp.synchronize_device(device)
    return time.perf_counter() - start, per_step


def _run_one(name, solver, example_argv, frames, warmup, max_rigid_contact):
    kwargs = solver_kwargs_for(max_rigid_contact)
    example, _ = build_example(name, solver, kwargs, example_argv)

    total, per_step = _time_example(example, frames, warmup)
    model = getattr(example, "model", None)
    return {
        "worlds": int(getattr(model, "world_count", 1) or 1),
        "steps_per_s": frames / total if total > 0 else float("nan"),
        "ms_per_step": 1000.0 * total / frames,
        "ms_median": 1000.0 * statistics.median(per_step),
        "memory": _solver_memory_bytes(example),
    }


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "n/a"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GiB"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--example", default="pyramid", help="Newton example to benchmark.")
    p.add_argument(
        "--solvers",
        default="mujoco,icf",
        help=f"Comma-separated solvers to compare. Choices: {', '.join(SOLVER_CHOICES)}.",
    )
    p.add_argument("--frames", type=int, default=200, help="Timed example steps.")
    p.add_argument("--warmup", type=int, default=20, help="Untimed steps before timing.")
    p.add_argument("--max-rigid-contact", type=int, default=128, help="ICF per-world contact capacity.")
    return p


def main() -> None:
    ours, example_argv = build_parser().parse_known_args()
    # Benchmarks are headless; let an explicit --viewer in example_argv win.
    if "--viewer" not in example_argv:
        example_argv = ["--viewer", "null", *example_argv]

    solvers = [s.strip() for s in ours.solvers.split(",") if s.strip()]
    for s in solvers:
        if s not in SOLVER_CHOICES:
            raise SystemExit(f"Unknown solver {s!r}; choose from {', '.join(SOLVER_CHOICES)}.")

    rows = []
    for solver in solvers:
        label = solver
        print(f"running {label} ...", flush=True)
        try:
            r = _run_one(
                ours.example, solver, list(example_argv),
                ours.frames, ours.warmup, ours.max_rigid_contact,
            )
            rows.append((label, r, None))
        except Exception as exc:  # noqa: BLE001 - one bad solver must not kill the sweep
            traceback.print_exc()
            rows.append((label, None, f"{type(exc).__name__}: {exc}"))

    print(f"\nexample={ours.example}  frames={ours.frames}  warmup={ours.warmup}  mode=graph-captured")
    header = f"{'solver':<18} {'worlds':>7} {'steps/s':>10} {'ms/step':>9} {'median':>9} {'solver mem':>12}"
    print(header)
    print("-" * len(header))
    for label, r, err in rows:
        if err is not None:
            print(f"{label:<18} {'FAILED':>7}  {err[:55]}")
            continue
        print(
            f"{label:<18} {r['worlds']:>7} {r['steps_per_s']:>10.1f} "
            f"{r['ms_per_step']:>9.3f} {r['ms_median']:>9.3f} {_fmt_bytes(r['memory']):>12}"
        )

    ok = [(lbl, r) for lbl, r, e in rows if r is not None]
    if len(ok) > 1:
        base_label, base = ok[0]
        print(f"\nrelative to {base_label}:")
        for label, r in ok[1:]:
            speedup = r["steps_per_s"] / base["steps_per_s"]
            print(f"  {label:<18} {speedup:.2f}x")


if __name__ == "__main__":
    main()
