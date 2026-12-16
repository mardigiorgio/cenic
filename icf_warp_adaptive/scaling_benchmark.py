"""Scaling sweep: ICF vs MuJoCo over a logarithmic range of world counts.

    uv run python scaling_benchmark.py
    uv run python scaling_benchmark.py --examples robot_g1,robot_h1 --max-worlds 256
    uv run python scaling_benchmark.py --plot-only          # redraw from the CSV

Runs every (example, world count, solver) combination through the same timing
path `benchmark_newton.py` uses, writes one CSV row per combination, and plots
step time, throughput and the ICF/MuJoCo speed ratio against world count.

The sweep is strictly sequential and runs in a single process: one example is
built, timed and released before the next is built, so at most one scene is
resident on the GPU at a time. Rows are appended to the CSV as they finish, so
an interrupted sweep keeps everything it measured; `--resume` picks it back up.

Each result therefore costs a fresh example build (and, the first time round, a
Warp kernel compile). That is the price of not holding two scenes at once.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
import traceback
from pathlib import Path

import warp as wp

from benchmark_newton import _run_one
from run_newton_example import SOLVER_CHOICES

# The rows of docs/performance.md that run under *both* ICF and MuJoCo and
# survive 1024 worlds -- exactly those with a "Speed (1024 worlds)" number.
# Everything else in that table is out of scope for a scaling sweep: it has no
# `--world-count` flag (basic_pendulum, robot_anymal_c_walk, ...), it OOMs well
# before 1024 (robot_panda_hydro, nut_bolt_hydro), or one of the two solvers
# does not run it at all.
DEFAULT_EXAMPLES = ("basic_urdf", "robot_g1", "robot_h1", "robot_anymal_d", "nut_bolt_sdf")

DEFAULT_OUTDIR = Path("docs/scaling")
CSV_NAME = "scaling_results.csv"

CSV_FIELDS = (
    "example",
    "solver",
    "worlds",
    "status",
    "steps_per_s",
    "ms_per_step",
    "ms_median",
    "world_steps_per_s",
    "solver_bytes",
    "error",
)

# ---------------------------------------------------------------------------
# Plot styling
#
# Categorical slots 1-5 of the validated default palette -- blue, orange, aqua,
# yellow, magenta -- in that order. On a light surface the worst adjacent pair
# is dE 9.1 under protanopia and 19.6 under normal vision, both clear of the
# floors. Three of the five sit below 3:1 contrast against the surface, which
# obliges the "relief" rule: every chart here labels its lines directly as well
# as carrying a legend, so no series is identified by colour alone.
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8985"
GRID = "#e6e5e1"
AXIS = "#c9c8c3"

CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")

# Solver identity is fixed, so the colour follows the solver and not its rank in
# whatever subset of a sweep happens to have succeeded.
SOLVER_COLORS = {
    "icf": CATEGORICAL[0],
    "mujoco": CATEGORICAL[1],
    "xpbd": CATEGORICAL[2],
    "featherstone": CATEGORICAL[3],
    "semi_implicit": CATEGORICAL[4],
}


def world_counts(min_worlds: int, max_worlds: int, factor: int) -> list[int]:
    """Logarithmically spaced world counts, `min_worlds` to `max_worlds`."""
    if min_worlds < 1 or max_worlds < min_worlds or factor < 2:
        raise SystemExit("need 1 <= --min-worlds <= --max-worlds and --step-factor >= 2")
    counts, n = [], min_worlds
    while n < max_worlds:
        counts.append(n)
        n *= factor
    counts.append(max_worlds)  # always land exactly on the endpoint
    return sorted(set(counts))


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------


def _release_gpu() -> None:
    """Hand the just-finished example's device memory back before the next build.

    Warp frees a `wp.array`'s block when the Python object is collected, but the
    CUDA memory pool holds the block for reuse unless its release threshold is
    zero (set in `main`). Collecting first and then synchronizing is what
    actually returns it to the driver, which is what keeps a 1024-world scene
    from having to coexist with the previous one on a 12 GB card.
    """
    gc.collect()
    wp.synchronize_device(wp.get_device())


def _row(example: str, solver: str, worlds: int, **kw) -> dict:
    row = {f: "" for f in CSV_FIELDS}
    row.update(example=example, solver=solver, worlds=worlds, **kw)
    return row


def run_sweep(
    examples,
    solvers,
    worlds,
    *,
    frames,
    warmup,
    max_rigid_contact,
    extra_argv,
    csv_path: Path,
    done: set,
) -> list[dict]:
    """Time every (example, worlds, solver), appending each result to the CSV."""
    rows: list[dict] = []
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()

        for example in examples:
            # A solver that fails at N worlds fails harder at 2N -- almost always
            # out of memory -- so drop it from the rest of this example's ladder
            # rather than spending a build on each remaining rung.
            exhausted: dict[str, str] = {}
            for n in worlds:
                for solver in solvers:
                    key = (example, solver, n)
                    if key in done:
                        print(f"  skip (already in csv)  {example:<16} {solver:<8} {n:>5}", flush=True)
                        continue
                    if solver in exhausted:
                        row = _row(example, solver, n, status="skipped", error=exhausted[solver])
                        print(f"  skip (failed lower)    {example:<16} {solver:<8} {n:>5}", flush=True)
                        rows.append(row)
                        writer.writerow(row)
                        fh.flush()
                        continue

                    print(f"  running                {example:<16} {solver:<8} {n:>5} ...", flush=True)
                    argv = ["--viewer", "null", "--world-count", str(n), *extra_argv]
                    t0 = time.perf_counter()
                    try:
                        r = _run_one(example, solver, argv, frames, warmup, max_rigid_contact)
                        row = _row(
                            example,
                            solver,
                            # The example decides the real world count; ask the
                            # model rather than trusting the flag took effect.
                            int(r["worlds"]),
                            status="ok",
                            steps_per_s=f"{r['steps_per_s']:.6g}",
                            ms_per_step=f"{r['ms_per_step']:.6g}",
                            ms_median=f"{r['ms_median']:.6g}",
                            world_steps_per_s=f"{r['steps_per_s'] * int(r['worlds']):.6g}",
                            solver_bytes="" if r["memory"] is None else str(r["memory"]),
                        )
                        print(
                            f"    -> {r['steps_per_s']:8.1f} steps/s  {r['ms_per_step']:8.3f} ms/step"
                            f"   ({time.perf_counter() - t0:.0f}s wall)",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001 - one bad point must not end the sweep
                        traceback.print_exc()
                        err = f"{type(exc).__name__}: {exc}"[:200]
                        row = _row(example, solver, n, status="failed", error=err)
                        exhausted[solver] = f"failed at {n} worlds"
                        print(f"    -> FAILED  {err}", flush=True)

                    rows.append(row)
                    writer.writerow(row)
                    fh.flush()
                    _release_gpu()
    return rows


def read_csv(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _ok_series(rows, example, solver) -> tuple[list[int], dict[str, list[float]]]:
    """Successful points for one (example, solver), sorted by world count."""
    pts = [
        r
        for r in rows
        if r["example"] == example and r["solver"] == solver and r["status"] == "ok" and r["steps_per_s"]
    ]
    pts.sort(key=lambda r: int(r["worlds"]))
    # A sweep re-run without --resume appends a second row for the same point;
    # keep the newest so a curve never doubles back on itself.
    pts = list({int(r["worlds"]): r for r in pts}.values())
    x = [int(r["worlds"]) for r in pts]
    y = {
        "steps_per_s": [float(r["steps_per_s"]) for r in pts],
        "ms_per_step": [float(r["ms_per_step"]) for r in pts],
        "world_steps_per_s": [float(r["world_steps_per_s"]) for r in pts],
    }
    return x, y


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8.5, length=3, width=0.8)


def _log2_worlds_axis(ax, worlds, *, narrow=False) -> None:
    """Tick once per world count, labelled with the count itself.

    `narrow` thins the labels to every other tick, keeping the last: a full
    octave ladder runs 1..1024, and eleven labels collide on a subplot four
    inches wide. The ticks and gridlines all stay.
    """
    from matplotlib.ticker import FixedFormatter, FixedLocator

    step = 2 if narrow and len(worlds) > 8 else 1
    labels = [str(w) if (len(worlds) - 1 - i) % step == 0 else "" for i, w in enumerate(worlds)]
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(worlds))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))


def _fmt_value(v, _pos=None) -> str:
    """Plain number for a log tick: 0.25, 2.6, 47, 1.2k, 340k."""
    if v <= 0:
        return ""
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if v >= scale:
            return f"{v / scale:.3g}{suffix}"
    return f"{v:.3g}"


def _ladder(mantissas, lo, hi) -> list[float]:
    """Values `m * 10**e` for m in `mantissas` that land inside [lo, hi]."""
    e0, e1 = math.floor(math.log10(lo)), math.floor(math.log10(hi))
    out = (m * 10.0**e for e in range(e0, e1 + 1) for m in mantissas)
    return sorted(v for v in out if lo * 0.999 <= v <= hi * 1.001)


def _log_ticks(lo, hi, target=7) -> list[float]:
    """The finest 1-2-5 style ladder over [lo, hi] with at most `target` ticks."""
    chosen: list[float] = []
    for mantissas in ((1,), (1, 3), (1, 2, 5), (1, 2, 3, 5), (1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9)):
        ticks = _ladder(mantissas, lo, hi)
        if len(ticks) > target:
            break
        chosen = ticks
    return chosen


def _plain_log_yaxis(ax, values) -> None:
    """Log y axis with plain decimal labels on an explicit tick ladder.

    Matplotlib's own log locator is not usable here: it writes `2.66 x 10^0`
    for a millisecond count, and it changes behaviour when the data spans less
    than a decade -- which some of these panels do and others do not, so a grid
    of subplots ends up with visibly different tick styles. Choosing the ladder
    outright keeps every panel labelled the same way.
    """
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ax.set_yscale("log")
    lo, hi = min(values), max(values)
    ax.yaxis.set_major_locator(FixedLocator(_log_ticks(lo * 0.97, hi * 1.03)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_value))


def _place_end_labels(ax, items, *, min_px=15.0) -> None:
    """Direct-label each series just past its last point, dodging collisions.

    `items` is [(x, y, text)] in data coordinates. Series that finish on top of
    each other -- two solvers within a percent of each other is the normal case
    here -- get pushed apart vertically so both labels stay readable.

    Text stays in ink, never the series colour: the line's own end carries
    identity. That is also what satisfies the sub-3:1 contrast relief rule for
    the aqua/yellow/magenta slots. Call after the layout is final, since the
    dodge is computed against the axes' actual size.
    """
    if not items:
        return
    ys = [ax.transData.transform((x, y))[1] for x, y, _ in items]
    placed = dict.fromkeys(range(len(items)), 0.0)
    prev = None
    for i in sorted(range(len(items)), key=lambda i: ys[i]):
        target = ys[i] if prev is None else max(ys[i], prev + min_px)
        placed[i] = target
        prev = target
    for i, (x, y, text) in enumerate(items):
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(5, (placed[i] - ys[i]) * 72.0 / ax.figure.dpi),
            textcoords="offset points",
            color=INK_SECONDARY,
            fontsize=8,
            va="center",
            ha="left",
            clip_on=False,
        )


def _shrink_to_fit(fig, texts) -> None:
    """Step a figure-level label's size down until it fits the figure width.

    A one-column sweep produces a figure narrow enough for the subtitle to run
    off the right edge; the same string fits easily on a three-column one.
    Measuring beats guessing a per-layout font size.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    limit = fig.get_figwidth() * fig.dpi * 0.97
    for text in texts:
        while text.get_fontsize() > 6.0 and text.get_window_extent(renderer=renderer).width > limit:
            text.set_fontsize(text.get_fontsize() - 0.5)


def _header(fig, title, sub_lines, *, legend_row: bool) -> tuple[float, float]:
    """Left-aligned title block; returns the (bottom, top) rect for the axes.

    Positioned in inches converted to figure fractions rather than in fixed
    fractions, so the block does not collide with the axes on a one-subplot
    figure and does not float away from them on a six-subplot one.
    """
    h = fig.get_figheight()
    texts = [fig.text(0.012, 1 - 0.30 / h, title, fontsize=13, color=INK, ha="left", va="center")]
    for i, line in enumerate(sub_lines):
        texts.append(fig.text(0.012, 1 - (0.56 + 0.20 * i) / h, line, fontsize=8.5,
                              color=INK_MUTED, ha="left", va="center"))
    _shrink_to_fit(fig, texts)
    top = 1 - (0.62 + 0.20 * len(sub_lines)) / h
    return ((0.45 / h) if legend_row else (0.10 / h), top)


def _grid_figure(rows, examples, solvers, key, ylabel, title, note, subtitle, path: Path) -> None:
    """One subplot per example, one line per solver, log-log."""
    import matplotlib.pyplot as plt

    ncols = min(3, len(examples))
    nrows = math.ceil(len(examples) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.3 * ncols, 3.4 * nrows + 1.2), squeeze=False, facecolor=SURFACE
    )
    flat = [ax for row in axes for ax in row]
    pending: list[tuple] = []

    for i, (ax, example) in enumerate(zip(flat, examples)):
        _style_axes(ax)
        all_worlds: set[int] = set()
        seen: list[float] = []
        labels: list[tuple[int, float, str]] = []
        for solver in solvers:
            x, y = _ok_series(rows, example, solver)
            if not x:
                continue
            all_worlds.update(x)
            seen.extend(y[key])
            color = SOLVER_COLORS.get(solver, CATEGORICAL[-1])
            ax.plot(x, y[key], color=color, linewidth=1.8, marker="o", markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=solver, zorder=3)
            labels.append((x[-1], y[key][-1], solver))
        pending.append((ax, labels))
        if seen:
            _plain_log_yaxis(ax, seen)
            _log2_worlds_axis(ax, sorted(all_worlds), narrow=True)
        else:
            ax.text(0.5, 0.5, "no successful runs", transform=ax.transAxes,
                    ha="center", va="center", color=INK_MUTED, fontsize=9)
        ax.set_title(example, fontsize=10.5, color=INK, pad=8, loc="left")
        ax.set_xlabel("worlds", fontsize=9, color=INK_SECONDARY)
        if i % ncols == 0:
            ax.set_ylabel(ylabel, fontsize=9, color=INK_SECONDARY)
        # Room for the direct labels hanging off the right edge.
        ax.margins(x=0.18)

    for ax in flat[len(examples):]:
        ax.axis("off")

    handles = [
        plt.Line2D([], [], color=SOLVER_COLORS.get(s, CATEGORICAL[-1]), linewidth=1.8,
                   marker="o", markersize=5, label=s)
        for s in solvers
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=len(solvers), frameon=False,
        fontsize=9, labelcolor=INK_SECONDARY, bbox_to_anchor=(0.5, 0.004),
    )
    bottom, top = _header(fig, title, (note, subtitle), legend_row=True)
    fig.tight_layout(rect=(0, bottom, 1, top))
    for ax, labels in pending:  # after tight_layout: the dodge needs final axes sizes
        _place_end_labels(ax, labels)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def _speedup_figure(rows, examples, subtitle, path: Path) -> None:
    """ICF steps/s divided by MuJoCo steps/s, one line per example."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

    fig, ax = plt.subplots(figsize=(8.6, 5.6), facecolor=SURFACE)
    _style_axes(ax)

    all_worlds: set[int] = set()
    ratios: list[float] = []
    labelled: list[tuple[int, float, str]] = []
    for i, example in enumerate(examples):
        xi, yi = _ok_series(rows, example, "icf")
        xm, ym = _ok_series(rows, example, "mujoco")
        icf = dict(zip(xi, yi["steps_per_s"]))
        muj = dict(zip(xm, ym["steps_per_s"]))
        shared = sorted(set(icf) & set(muj))
        if not shared:
            continue
        r = [icf[w] / muj[w] for w in shared]
        all_worlds.update(shared)
        ratios.extend(r)
        ax.plot(shared, r, color=CATEGORICAL[i % len(CATEGORICAL)], linewidth=1.8,
                marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=example, zorder=3)
        labelled.append((shared[-1], r[-1], example))

    if not ratios:
        raise SystemExit("no example has both icf and mujoco results to compare")

    ax.axhline(1.0, color=AXIS, linewidth=1.0, zorder=2)
    ax.annotate("parity", xy=(1.0, 1.0), xycoords=("axes fraction", "data"),
                xytext=(5, 0), textcoords="offset points", color=INK_MUTED,
                fontsize=8, va="center", clip_on=False)

    lo, hi = min(ratios), max(ratios)
    ticks = _log_ticks(lo * 0.97, hi * 1.03)
    if len(ticks) >= 2:
        # A log ratio axis puts 2x and 0.5x the same distance either side of parity.
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}x"))
    else:
        # Every example landed within a few percent of parity, too narrow a band
        # for the ladder to place a tick in. A log axis buys no symmetry over a
        # range that short either, so go linear and let the axis be labelled.
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}x"))
        ax.margins(y=0.12)
    _log2_worlds_axis(ax, sorted(all_worlds))
    ax.margins(x=0.16)

    ax.set_xlabel("worlds", fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("ICF steps/s / MuJoCo steps/s", fontsize=9, color=INK_SECONDARY)
    if len(labelled) > 1:  # one series is named by the title; two or more need a legend
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=min(len(labelled), 5),
            frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
        )
    bottom, top = _header(
        fig,
        "ICF speed relative to MuJoCo",
        ("above the parity line, ICF is faster", subtitle),
        legend_row=len(labelled) > 1,
    )
    fig.tight_layout(rect=(0, bottom, 1, top))
    _place_end_labels(ax, labelled)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def make_plots(rows, examples, solvers, outdir: Path, subtitle: str) -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless: these are files, never a window
    outdir.mkdir(parents=True, exist_ok=True)

    # Keep only examples that actually produced a point, in the requested order.
    have = [e for e in examples if any(r["example"] == e and r["status"] == "ok" for r in rows)]
    if not have:
        raise SystemExit("no successful runs to plot")

    _grid_figure(
        rows, have, solvers, "ms_per_step", "ms per step (log)",
        "Step time vs world count",
        "wall-clock milliseconds per example step - lower is better; both axes log",
        subtitle,
        outdir / "scaling_step_time.png",
    )
    _grid_figure(
        rows, have, solvers, "world_steps_per_s", "world-steps / s (log)",
        "Throughput vs world count",
        "worlds simulated per second (worlds x steps/s) - higher is better; both axes log",
        subtitle,
        outdir / "scaling_throughput.png",
    )
    if "icf" in solvers and "mujoco" in solvers:
        _speedup_figure(rows, have, subtitle, outdir / "scaling_speedup.png")


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def print_table(rows, examples, solvers) -> None:
    worlds = sorted({int(r["worlds"]) for r in rows if r["status"] == "ok"})
    if not worlds:
        print("no successful runs")
        return
    width = max(9, max(len(str(w)) for w in worlds) + 2)
    print("\nsteps/s by world count")
    header = f"{'example':<16} {'solver':<8}" + "".join(f"{w:>{width}}" for w in worlds)
    print(header)
    print("-" * len(header))
    for example in examples:
        for solver in solvers:
            x, y = _ok_series(rows, example, solver)
            got = dict(zip(x, y["steps_per_s"]))
            if not got:
                continue
            cells = "".join(
                f"{got[w]:>{width}.1f}" if w in got else f"{'-':>{width}}" for w in worlds
            )
            print(f"{example:<16} {solver:<8}{cells}")
        if "icf" in solvers and "mujoco" in solvers:
            xi, yi = _ok_series(rows, example, "icf")
            xm, ym = _ok_series(rows, example, "mujoco")
            icf, muj = dict(zip(xi, yi["steps_per_s"])), dict(zip(xm, ym["steps_per_s"]))
            if set(icf) & set(muj):
                cells = "".join(
                    f"{icf[w] / muj[w]:>{width - 1}.2f}x" if w in icf and w in muj else f"{'-':>{width}}"
                    for w in worlds
                )
                print(f"{'':<16} {'ratio':<8}{cells}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--examples",
        default=",".join(DEFAULT_EXAMPLES),
        help=f"Comma-separated examples to sweep (default: {', '.join(DEFAULT_EXAMPLES)}).",
    )
    p.add_argument("--solvers", default="icf,mujoco", help="Comma-separated solvers to compare.")
    p.add_argument("--min-worlds", type=int, default=2, help="First world count in the ladder.")
    p.add_argument("--max-worlds", type=int, default=4096, help="Last world count in the ladder.")
    p.add_argument("--step-factor", type=int, default=2, help="Ratio between successive world counts.")
    p.add_argument("--frames", type=int, default=200, help="Timed example steps per point.")
    p.add_argument("--warmup", type=int, default=20, help="Untimed steps before timing.")
    p.add_argument("--max-rigid-contact", type=int, default=256, help="ICF per-world contact capacity.")
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Where the CSV and plots go.")
    p.add_argument("--csv", type=Path, default=None, help="CSV path (default: <outdir>/scaling_results.csv).")
    p.add_argument("--resume", action="store_true", help="Skip points already present in the CSV.")
    p.add_argument("--plot-only", action="store_true", help="Re-plot an existing CSV; run nothing.")
    return p


def main() -> None:
    ours, extra_argv = build_parser().parse_known_args()

    examples = [e.strip() for e in ours.examples.split(",") if e.strip()]
    solvers = [s.strip() for s in ours.solvers.split(",") if s.strip()]
    for s in solvers:
        if s not in SOLVER_CHOICES:
            raise SystemExit(f"Unknown solver {s!r}; choose from {', '.join(SOLVER_CHOICES)}.")
    worlds = world_counts(ours.min_worlds, ours.max_worlds, ours.step_factor)
    csv_path = ours.csv or (ours.outdir / CSV_NAME)

    subtitle = f"{ours.frames} timed steps after {ours.warmup} warmup, graph-captured"

    if ours.plot_only:
        rows = read_csv(csv_path)
        if not rows:
            raise SystemExit(f"nothing to plot: {csv_path} is missing or empty")
        print_table(rows, examples, solvers)
        make_plots(rows, examples, solvers, ours.outdir, subtitle)
        return

    # Hand freed blocks straight back to the driver instead of parking them in
    # the pool. Without this the previous scene's arena stays reserved and the
    # next, larger, world count has that much less to allocate from.
    device = wp.get_device()
    if device.is_cuda and wp.is_mempool_supported(device):
        wp.set_mempool_release_threshold(device, 0)

    done = set()
    if ours.resume:
        for r in read_csv(csv_path):
            if r["status"] in ("ok", "failed"):
                done.add((r["example"], r["solver"], int(r["worlds"])))
        print(f"resuming: {len(done)} points already in {csv_path}")

    print(
        f"sweep: {len(examples)} examples x {len(worlds)} world counts x {len(solvers)} solvers"
        f"\nworlds: {', '.join(str(w) for w in worlds)}\ncsv:    {csv_path}",
        flush=True,
    )
    t0 = time.perf_counter()
    run_sweep(
        examples, solvers, worlds,
        frames=ours.frames, warmup=ours.warmup, max_rigid_contact=ours.max_rigid_contact,
        extra_argv=extra_argv, csv_path=csv_path, done=done,
    )
    print(f"\nsweep finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    rows = read_csv(csv_path)  # includes anything a --resume run inherited
    print_table(rows, examples, solvers)
    make_plots(rows, examples, solvers, ours.outdir, subtitle)


if __name__ == "__main__":
    sys.exit(main())
