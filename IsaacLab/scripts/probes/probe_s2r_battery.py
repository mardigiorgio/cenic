# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2real battery for a vision student: the pre-deployment transfer predictor.

One policy checkpoint is rolled out through a grid of worlds and the success rate
of every cell is reported with a Wilson 95 % interval. The grid follows what the
transfer literature validates as predictive (Muratore et al. 2021, Simulation
Optimization Bias; Kadian et al. 2020, sim-vs-real correlation; Humanoid-Gym's
cross-simulator screen):

* ``nominal`` and ``fresh_seed_*``: the training randomization under the training
  seed and under fresh draws. Their difference is the SOB gap: a policy that only
  works on the worlds it saw is exploiting the simulator.
* ``no_dr``: the nominal (un-randomized) dynamics; the single world the DR is
  centred on.
* ``wide_dr``: every randomization range widened 1.5x about its centre.
* single-axis perturbations outside the training ranges, one physical uncertainty
  each: mug friction low/high, mug mass light/heavy, soft servo gains, slower servo
  velocity caps, 1 and 2 control steps of action latency, camera pose bias, harsher
  image augmentation, doubled proprioceptive noise.
* ``mujoco_K6``: the same policy under the other solver (fixed MuJoCo, six 1/180 s
  substeps per 30 Hz boundary); a cross-simulator screen, reported apart because
  neither solver is the rig.

Every cell carries the rig's servo velocity caps (S2R_CAPS in the pipeline), so the
numbers describe the rig's actuators, not the unconstrained sim arm.

The parent process runs one Kit process per cell (a crashed cell is retried and
never takes the others down), gathers the per-cell JSON and writes ``battery.md`` +
``battery.json`` with the verdict. Usage (from the IsaacLab root, icra2027 venv):

  python scripts/probes/probe_s2r_battery.py --task IsaacContrib-MugHang-Trossen-DistillVision-v0 \\
      --load_run <run> --checkpoint model_1999.pt --out /tmp/battery_tree

``--cells`` restricts the grid, ``--num_envs``/``--episodes`` set the sample size
(96 episodes = a +-0.1 interval at p = 0.5).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time


def _velocity_caps() -> dict:
    """The sim2real servo caps, read from the task config after Kit is up."""
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import S2R_VELOCITY_CAPS

    return dict(S2R_VELOCITY_CAPS)


BOUNDARY = {"icf-adaptive": (1.0 / 90.0, 3), "mujoco": (1.0 / 180.0, 6)}
CRASH_CODES = {134, 139, 245, 250, -6, -11}

# name -> (group, description). Groups: base (in-distribution), ood (single-axis
# perturbation, physically plausible on the rig), solver (cross-simulator).
CELLS = {
    "nominal": ("base", "training DR, training seed"),
    "fresh_seed_1": ("base", "training DR, fresh draws (seed 1001)"),
    "fresh_seed_2": ("base", "training DR, fresh draws (seed 1002)"),
    "no_dr": ("base", "nominal dynamics, no dynamics randomization"),
    "wide_dr": ("ood", "every randomization range widened 1.5x"),
    "friction_low": ("ood", "mug friction 0.12, table 0.20 (20 % below the trained bracket)"),
    "friction_high": ("ood", "mug friction 0.45, table 0.9 (above the trained range)"),
    "mass_light": ("ood", "mug mass x0.7"),
    "mass_heavy": ("ood", "mug mass x1.4"),
    "servo_soft": ("ood", "arm stiffness and damping x0.6"),
    "servo_stiff": ("ood", "no gravity sag: arm stiffness x10, damping x3.2 (the rig's integrator holds the setpoint)"),
    "servo_slow": ("ood", "servo velocity caps x0.7"),
    "servo_lag5": (
        "ood",
        "setpoints reached over 5 control periods (goal_time 167 ms): first-order lag beta 0.2 per step",
    ),
    "servo_stiff_lag5": ("ood", "no gravity sag plus the goal_time-5 lag: the rig's deployed loop (2026-09-13)"),
    "servo_stiff_lag10": (
        "ood",
        "no gravity sag plus the goal_time-10 lag (beta 0.17 per step, fitted on the rig): the deployed loop",
    ),
    "latency_1": ("ood", "actions applied one control step late (33 ms)"),
    "latency_2": ("ood", "actions applied two control steps late (67 ms)"),
    "camera_bias": ("ood", "camera pose jitter 1 cm / 4 deg (2x the trained)"),
    "visual_hard": ("ood", "image augmentation 2x (gain, contrast, brightness, shift, noise)"),
    "obs_noise_2x": ("ood", "proprioceptive observation noise x2"),
    "tree_shift": ("ood", "tree placed 4 cm / 20 deg off nominal (2x the trained), tree tasks only"),
    "blind": ("diag", "cameras zeroed: success must COLLAPSE, or the student never looked"),
    "mujoco_K6": ("solver", "training DR under fixed MuJoCo, 6 x 1/180 s"),
}
PLAUSIBLE = [n for n, (g, _) in CELLS.items() if g == "ood"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--episodes", type=int, default=96)
parser.add_argument("--video_length", type=int, default=240, help="frames of the env-0 clip per cell; 0 = no clip")
parser.add_argument("--cells", type=str, default="all", help="comma-separated cell names or 'all'")
parser.add_argument("--retries", type=int, default=6)
parser.add_argument("--cell", type=str, default=None, help=argparse.SUPPRESS)
args_cli, extra = parser.parse_known_args()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval: (p, lo, hi)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


# --------------------------------------------------------------------------- parent

# OpenUSD's physics import segfaults nondeterministically with an unlimited
# worker pool (same constraint as the campaign launcher): one worker thread.
# TROSSEN_RAILS=1 loads the rig USD with the table rails, the world every student was
# trained in (the pipeline exports it; without it the rail-less rig loads).
CHILD_ENV = dict(os.environ, PXR_WORK_THREAD_LIMIT="1", TROSSEN_RAILS="1")


def _wait_gpu_release(pid: int, timeout_s: float = 300.0) -> None:
    """A finished Kit process can hold its GPU memory for seconds after it exits; a
    fresh boot into that window dies. Wait until the pid is off the compute list."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            break
        if str(pid) not in out.split():
            break
        time.sleep(5)
    time.sleep(20)


def run_parent() -> int:
    cells = (
        [n for n, (g, _) in CELLS.items() if g != "placement"]
        if args_cli.cells == "all"
        else [c.strip() for c in args_cli.cells.split(",")]
    )
    unknown = [c for c in cells if c not in CELLS]
    if unknown:
        raise SystemExit(f"unknown cells {unknown}; known: {list(CELLS)}")
    os.makedirs(args_cli.out, exist_ok=True)
    results: dict[str, dict] = {}
    for cell in cells:
        path = os.path.join(args_cli.out, f"{cell}.json")
        if os.path.exists(path):
            with open(path) as f:
                results[cell] = json.load(f)
            print(f"[battery] {cell}: cached ({results[cell]['successes']}/{results[cell]['episodes']})", flush=True)
            continue
        if cell == "tree_shift" and "MugHang" not in args_cli.task:
            print(f"[battery] {cell}: skipped (no tree in {args_cli.task})", flush=True)
            continue
        for attempt in range(1, args_cli.retries + 1):
            log = os.path.join(args_cli.out, f"{cell}.try{attempt}.log")
            cmd = [sys.executable, os.path.abspath(__file__), "--cell", cell] + sys.argv[1:]
            t0 = time.time()
            with open(log, "w") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=CHILD_ENV)
                rc = proc.wait()
            dt = time.time() - t0
            _wait_gpu_release(proc.pid)
            if rc == 0 and os.path.exists(path):
                with open(path) as f:
                    results[cell] = json.load(f)
                r = results[cell]
                print(
                    f"[battery] {cell}: {r['successes']}/{r['episodes']} = {r['p']:.3f} "
                    f"[{r['lo']:.2f}, {r['hi']:.2f}]  ({dt / 60:.1f} min)",
                    flush=True,
                )
                break
            print(f"[battery] {cell}: try {attempt} exit {rc} after {dt / 60:.1f} min (log {log})", flush=True)
            if rc not in CRASH_CODES:
                break
        else:
            print(f"[battery] {cell}: GAVE UP", flush=True)
    write_report(results)
    return 0


def write_report(results: dict[str, dict]) -> None:
    def cell_p(name: str) -> float | None:
        r = results.get(name)
        return None if r is None or r["episodes"] == 0 else r["p"]

    nominal = cell_p("nominal")
    fresh = [p for p in (cell_p("fresh_seed_1"), cell_p("fresh_seed_2")) if p is not None]
    sob_gap = None if nominal is None or not fresh else nominal - sum(fresh) / len(fresh)
    plausible = [(n, cell_p(n)) for n in PLAUSIBLE if cell_p(n) is not None]
    worst = min(plausible, key=lambda t: t[1]) if plausible else None
    mujoco = cell_p("mujoco_K6")
    blind = cell_p("blind")
    # Verdict thresholds (ours, stated so they can be argued with): the
    # pessimistic prediction is the worst single-axis perturbation cell, the
    # optimistic one the nominal cell; a SOB gap beyond the interval half-width
    # of a 96-episode cell (~0.1) means the policy leans on the sampled worlds.
    if nominal is None or worst is None:
        verdict = "INCOMPLETE"
    elif sob_gap is not None and sob_gap > 0.15:
        verdict = "NO-GO: simulator exploitation (SOB gap > 0.15)"
    elif worst[1] >= 0.6:
        verdict = "GO"
    elif worst[1] >= 0.3:
        verdict = f"CAUTION: weakest axis {worst[0]}"
    else:
        verdict = f"NO-GO: fails under {worst[0]}"
    lines = [
        f"# Sim2real battery: {args_cli.task}",
        "",
        f"Checkpoint: {args_cli.load_run} / {args_cli.checkpoint}. Episodes per cell: {args_cli.episodes} "
        f"({args_cli.num_envs} envs). Servo caps on every cell. Success = task_complete termination "
        "(tree) or the held-delivery success metric (slide). Interval = Wilson 95 %.",
        "",
        "| cell | group | description | success | 95 % interval | mean ep. steps |",
        "|---|---|---|---|---|---|",
    ]
    for name, (group, desc) in CELLS.items():
        r = results.get(name)
        if r is None:
            lines.append(f"| {name} | {group} | {desc} | not run | | |")
            continue
        lines.append(
            f"| {name} | {group} | {desc} | {r['successes']}/{r['episodes']} = {r['p']:.2f} "
            f"| [{r['lo']:.2f}, {r['hi']:.2f}] | {r['mean_ep_steps']:.0f} |"
        )
    lines += ["", "## Prediction", ""]
    if nominal is not None:
        lines.append(f"- Optimistic (nominal): {nominal:.2f}")
    if sob_gap is not None:
        lines.append(f"- SOB gap (nominal minus fresh seeds): {sob_gap:+.2f}")
    if worst is not None:
        lines.append(f"- Pessimistic (worst plausible perturbation, {worst[0]}): {worst[1]:.2f}")
    if mujoco is not None:
        lines.append(f"- Cross-solver (MuJoCo K6): {mujoco:.2f} (reported apart: neither solver is the rig)")
    if blind is not None and nominal is not None:
        uses = "USES its cameras" if blind < 0.5 * nominal else "is BLIND (memorized trajectory)"
        lines.append(f"- Blind test (cameras zeroed): {blind:.2f} vs nominal {nominal:.2f}: the student {uses}")
    lines += ["", f"**Verdict: {verdict}**", ""]
    lines.append(
        "Thresholds: GO when the worst plausible cell is at least 0.6 and the SOB gap is at most 0.15; "
        "CAUTION down to 0.3; NO-GO below, or on a SOB gap above 0.15."
    )
    md = "\n".join(lines) + "\n"
    with open(os.path.join(args_cli.out, "battery.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args_cli.out, "battery.json"), "w") as f:
        json.dump(
            {
                "task": args_cli.task,
                "load_run": args_cli.load_run,
                "checkpoint": args_cli.checkpoint,
                "cells": results,
                "nominal": nominal,
                "sob_gap": sob_gap,
                "worst_plausible": worst,
                "mujoco_K6": mujoco,
                "verdict": verdict,
            },
            f,
            indent=1,
        )
    print(md, flush=True)


# --------------------------------------------------------------------------- cell


def _scale_range(rng, k: float, floor: float | None = None):
    lo, hi = rng
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    lo2, hi2 = c - k * h, c + k * h
    if floor is not None:
        lo2 = max(lo2, floor)
    return (lo2, hi2)


def _scale_log_range(rng, k: float):
    lo, hi = rng
    return (lo**k, hi**k)


def _scale_noise(term, k: float) -> None:
    n = getattr(term, "noise", None)
    if n is not None and hasattr(n, "n_min"):
        n.n_min, n.n_max = n.n_min * k, n.n_max * k


def _student_terms(env_cfg):
    grp = getattr(env_cfg.observations, "student", None)
    if grp is None:
        return []
    return [v for v in vars(grp).values() if hasattr(v, "func")]


def _image_terms(env_cfg):
    out = []
    for name in ("cam_high", "cam_low", "cam_wrist"):
        grp = getattr(env_cfg.observations, name, None)
        if grp is not None and hasattr(grp, "image"):
            out.append(grp.image)
    return out


def _set_fixed(env_cfg, event: str, **ranges) -> None:
    term = getattr(env_cfg.events, event, None)
    if term is None:
        raise KeyError(f"event {event} missing on {type(env_cfg).__name__}")
    for key, value in ranges.items():
        term.params[key] = value


def _cell_no_dr(env_cfg) -> None:
    ev = env_cfg.events
    for name in ("mug_material", "mug_mass", "mug_com", "table_material", "arm_gains", "gripper_gains"):
        if hasattr(ev, name):
            setattr(ev, name, None)
    if hasattr(ev, "randomize_arm_start"):
        ev.randomize_arm_start = None
    if hasattr(ev, "reset_object_position"):
        ev.reset_object_position.params["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "yaw")}


def _cell_wide_dr(env_cfg, k: float = 1.5) -> None:
    ev = env_cfg.events
    for name in ("mug_material", "table_material"):
        t = getattr(ev, name)
        for key in ("static_friction_range", "dynamic_friction_range"):
            t.params[key] = _scale_range(t.params[key], k, floor=0.02)
    ev.mug_mass.params["mass_distribution_params"] = _scale_log_range(ev.mug_mass.params["mass_distribution_params"], k)
    ev.mug_com.params["com_range"] = {a: _scale_range(r, k) for a, r in ev.mug_com.params["com_range"].items()}
    for name in ("arm_gains", "gripper_gains"):
        t = getattr(ev, name)
        for key in ("stiffness_distribution_params", "damping_distribution_params"):
            t.params[key] = _scale_log_range(t.params[key], k)
    if hasattr(ev, "randomize_arm_start"):
        ev.randomize_arm_start.params["position_range"] = _scale_range(
            ev.randomize_arm_start.params["position_range"], k
        )
    if hasattr(ev, "reset_object_position"):
        pr = ev.reset_object_position.params["pose_range"]
        ev.reset_object_position.params["pose_range"] = {a: _scale_range(r, k) for a, r in pr.items()}
    if hasattr(ev, "visual_camera_jitter"):
        ev.visual_camera_jitter.params["pos_m"] *= k
        ev.visual_camera_jitter.params["rot_deg"] *= k
    _scale_images(env_cfg, k)
    for t in _student_terms(env_cfg):
        _scale_noise(t, k)


def _scale_images(env_cfg, k: float) -> None:
    for t in _image_terms(env_cfg):
        for key in ("color_gain", "contrast", "brightness", "shift_px", "noise_std"):
            t.params[key] *= k


def _cell_tree_shift(env_cfg) -> None:
    term = getattr(env_cfg.events, "reset_tree_pose", None)
    if term is None:
        raise KeyError("tree_shift needs a scene with the free tree (reset_tree_pose event)")
    term.params["pose_range"] = {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "yaw": (-0.35, 0.35)}


def _cell_blind(env_cfg) -> None:
    from isaaclab_tasks.contrib.trossen_mug_slide import visual_dr

    for t in _image_terms(env_cfg):
        t.func = visual_dr.image_zero


def _cell_camera_bias(env_cfg) -> None:
    env_cfg.events.visual_camera_jitter.params["pos_m"] = 0.01
    env_cfg.events.visual_camera_jitter.params["rot_deg"] = 4.0


# Cells that only rewrite event ranges: name -> (event, fixed params).
FIXED_CELLS = {
    "friction_low": [
        ("mug_material", {"static_friction_range": (0.12, 0.12), "dynamic_friction_range": (0.12, 0.12)}),
        ("table_material", {"static_friction_range": (0.20, 0.20), "dynamic_friction_range": (0.20, 0.20)}),
    ],
    "friction_high": [
        ("mug_material", {"static_friction_range": (0.45, 0.45), "dynamic_friction_range": (0.45, 0.45)}),
        ("table_material", {"static_friction_range": (0.9, 0.9), "dynamic_friction_range": (0.9, 0.9)}),
    ],
    "mass_light": [("mug_mass", {"mass_distribution_params": (0.7, 0.7)})],
    "mass_heavy": [("mug_mass", {"mass_distribution_params": (1.4, 1.4)})],
    "servo_soft": [
        ("arm_gains", {"stiffness_distribution_params": (0.6, 0.6), "damping_distribution_params": (0.6, 0.6)})
    ],
    "servo_stiff": [
        ("arm_gains", {"stiffness_distribution_params": (10.0, 10.0), "damping_distribution_params": (3.2, 3.2)})
    ],
    "servo_stiff_lag5": [
        ("arm_gains", {"stiffness_distribution_params": (10.0, 10.0), "damping_distribution_params": (3.2, 3.2)})
    ],
    "servo_stiff_lag10": [
        ("arm_gains", {"stiffness_distribution_params": (10.0, 10.0), "damping_distribution_params": (3.2, 3.2)})
    ],
}
# Cells that change the rollout, not the world: name -> knob overrides.
KNOB_CELLS = {
    "fresh_seed_1": {"seed": 1001},
    "fresh_seed_2": {"seed": 1002},
    "servo_slow": {"cap_scale": 0.7},
    "servo_lag5": {"lag_beta": 0.2},
    "servo_stiff_lag5": {"lag_beta": 0.2},
    "servo_stiff_lag10": {"lag_beta": 0.17},
    "latency_1": {"latency": 1},
    "latency_2": {"latency": 2},
    "mujoco_K6": {"solver": "mujoco"},
}
CFG_CELLS = {
    "no_dr": _cell_no_dr,
    "wide_dr": _cell_wide_dr,
    "camera_bias": _cell_camera_bias,
    "blind": _cell_blind,
    "tree_shift": _cell_tree_shift,
    "visual_hard": lambda cfg: _scale_images(cfg, 2.0),
    "obs_noise_2x": lambda cfg: [_scale_noise(t, 2.0) for t in _student_terms(cfg)],
}


def _pin_mug(dx_env: float, dy_env: float):
    """Pin the mug's spawn to one offset from its mark (env frame), yaw 0."""

    def apply(env_cfg) -> None:
        pose = dict(env_cfg.events.reset_object_position.params["pose_range"])
        pose["x"], pose["y"], pose["yaw"] = (dx_env, dx_env), (dy_env, dy_env), (0.0, 0.0)
        env_cfg.events.reset_object_position.params["pose_range"] = pose

    return apply


# Placement map of the rig's deployed loop (no gravity sag, goal_time-5 lag) over the mug's
# spawn box, in the rig frame: "ahead" is the arm's +x (env -y), "left" the arm's +y (env +x).
# Run only by name: they answer where the mug must sit, not whether the student is a candidate.
for _prefix, _beta, _loop in (("rig_mug", 0.2, "goal_time-5"), ("rig10_mug", 0.17, "goal_time-10")):
    for _ahead_cm in (-4, 0, 4):
        for _left_cm in (-4, 0, 4):
            _name = f"{_prefix}_a{_ahead_cm:+d}_l{_left_cm:+d}"
            CELLS[_name] = (
                "placement",
                f"rig loop (no sag, {_loop} lag), mug pinned {_ahead_cm:+d} cm ahead / {_left_cm:+d} cm left of mark",
            )
            FIXED_CELLS[_name] = FIXED_CELLS["servo_stiff"]
            KNOB_CELLS[_name] = {"lag_beta": _beta}
            CFG_CELLS[_name] = _pin_mug(_left_cm / 100.0, -_ahead_cm / 100.0)


def apply_cell(env_cfg, cell: str) -> dict:
    """Modify ``env_cfg`` in place for ``cell``; return the rollout knobs."""
    knobs = {"solver": "icf-adaptive", "seed": 42, "latency": 0, "cap_scale": 1.0, "lag_beta": 1.0}
    if cell == "nominal":
        return knobs
    matched = False
    if cell in KNOB_CELLS:
        knobs.update(KNOB_CELLS[cell])
        matched = True
    if cell in FIXED_CELLS:
        for event, params in FIXED_CELLS[cell]:
            _set_fixed(env_cfg, event, **params)
        matched = True
    if cell in CFG_CELLS:
        CFG_CELLS[cell](env_cfg)
        matched = True
    if not matched:
        raise KeyError(cell)
    return knobs


def run_cell() -> int:
    cell = args_cli.cell
    if "physics=newton" not in extra:
        extra.append("physics=newton")
    sys.argv = [sys.argv[0]] + extra

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import torch
    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab.sensors import TiledCameraCfg

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs, load_rsl_rl_checkpoint

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    # The student's world randomizes action delay and lag; the battery owns that
    # axis, so every cell pins it. latency_k cells delay the applied TARGET by k
    # steps through the same term (the rig's physics: the policy still sees its own
    # fresh last action); worlds without the term fall back to a raw-action queue,
    # which also stales the last-action observation.
    knobs = apply_cell(env_cfg, cell)
    for name in ("arm_action", "gripper_action"):
        term = getattr(env_cfg.actions, name, None)
        if term is not None and hasattr(term, "max_delay"):
            term.min_delay = term.max_delay = knobs["latency"]
            term.lag_beta_range = (knobs["lag_beta"], knobs["lag_beta"])
            knobs["latency_via"] = "action_term"
    if knobs.get("latency_via") == "action_term":
        knobs["latency"] = 0  # the term applies it; the rollout loop must not
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = knobs["seed"]
    apply_solver_choice(env_cfg, knobs["solver"])
    dt, dec = BOUNDARY[knobs["solver"]]
    env_cfg.sim.dt, env_cfg.decimation, env_cfg.sim.render_interval = dt, dec, dec
    for name, cap in _velocity_caps().items():
        env_cfg.scene.robot.actuators[name].velocity_limit_sim = cap * knobs["cap_scale"]
    clip_dir = os.path.join(args_cli.out, "clips", cell)
    if args_cli.video_length > 0:
        env_cfg.scene.view_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/cam_high_link/cam_high_color_frame/cam_high",
            offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="opengl"),
            data_types=["rgb"],
            spawn=None,
            width=640,
            height=480,
        )
        env_cfg.video_recorders = [
            VideoRecorderCfg(
                source="sensor:view_cam", output_dir=clip_dir, video_length=args_cli.video_length, video_interval=10**9
            )
        ]
    run_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    kwargs = filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict())
    runner_cls = DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner
    runner = runner_cls(env, kwargs, log_dir=None, device=agent_cfg.device)
    load_rsl_rl_checkpoint(runner, os.path.join(run_dir, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    tm = u.termination_manager
    names = list(tm._term_names)
    counts = {n: 0 for n in names}
    use_term = "task_complete" in names
    finished = 0
    successes = 0.0
    ep_steps_sum = 0
    ep_len = torch.zeros(u.num_envs, dtype=torch.long, device=u.device)
    max_steps = int((args_cli.episodes // u.num_envs + 3) * u.max_episode_length)
    queue: list[torch.Tensor] = []
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(max_steps):
            act = policy(obs)
            if knobs["latency"] > 0:
                queue.append(act.clone())
                # Until the pipeline is full the fresh action goes through: a zero
                # action is a real joint target, not "no motion".
                if len(queue) > knobs["latency"]:
                    act = queue.pop(0)
            obs, _, dones, extras = env.step(act)
            ep_len += 1
            done_mask = dones > 0
            ndone = int(done_mask.sum())
            if ndone:
                d = tm._term_dones
                for i, n in enumerate(names):
                    counts[n] += int(d[:, i].sum())
                if use_term:
                    successes += float(d[:, names.index("task_complete")].sum())
                else:
                    successes += float(extras["log"].get("Metrics/success_rate", 0.0)) * ndone
                ep_steps_sum += int(ep_len[done_mask].sum())
                ep_len[done_mask] = 0
                finished += ndone
            if finished >= args_cli.episodes:
                break
    k = int(round(successes))
    p, lo, hi = wilson(k, finished)
    clips = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(clip_dir) for f in fs if f.endswith(".mp4"))
    result = {
        "cell": cell,
        "group": CELLS[cell][0],
        "description": CELLS[cell][1],
        "knobs": knobs,
        "episodes": finished,
        "successes": k,
        "p": p,
        "lo": lo,
        "hi": hi,
        "mean_ep_steps": ep_steps_sum / max(finished, 1),
        "terminations": counts,
        "clips": clips,
    }
    print(f"BATTERY_RESULT {json.dumps(result)}")
    with open(os.path.join(args_cli.out, f"{cell}.json"), "w") as f:
        json.dump(result, f, indent=1)
    env.close()
    simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cell() if args_cli.cell else run_parent())
