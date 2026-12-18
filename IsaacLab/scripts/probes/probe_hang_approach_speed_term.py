# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checks of the hang's approach-speed charge (standard_hang.loop_approach_overspeed) against known truth.

Run with ``S2R_HANG_APPROACH_SPEED_COST_PER_M`` set, so the task config carries the term; the probe fixes its weight
at -1 (the term's value is then read from the reward manager as it is billed) and removes its ramp.

Part A, the rule itself (``approach_overspeed``) on points moved by hand, in branch frames drawn at random:

- a point run straight down the branch axis onto the tip at constant speed is billed the closed form of the rule,
  ``(v - floor)^2 * time_to_branch / (2 v)`` metres, within the step discretisation;
- a point run along the branch at a constant lateral offset is billed ``v - floor - offset / time_to_branch`` each step;
- a point at or below the floor speed, a point at rest, and a point far from the branch at any carry speed are billed
  nothing; a point far beyond the tip on the axis line is billed nothing (the distance is to the segment);
- the excess of a one-step jump is the cap.

Part B, the term in the env, on held starts of ``--start_level`` commanded at once to the arm pose of
``--target_level`` (the limiter then carries the mug toward the branch at its full speed), with the term's window
after the release set to ``--window_s``:

- the value the reward manager bills equals the rule fed with the loop centre recomputed here from the mug's pose
  (own quaternion code) on every step the grasp holds or held within the window, and zero on every other step; this
  with the hand closed throughout, and with the hand opened in mid-carry;
- with the hand closed the loop is billed in most worlds (the motion does exceed the allowance);
- with the hand opened in mid-carry, steps inside the window are billed in most worlds, and in most worlds the mug
  still exceeds the allowance on steps after the window, which are billed nothing;
- after a reset in mid-motion the first step bills nothing.

``--mutant`` breaks the term on purpose; the probe must then fail.

    S2R_HANG_APPROACH_SPEED_COST_PER_M=1 ./isaaclab.sh -p scripts/probes/probe_hang_approach_speed_term.py \
--solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--start_level", type=int, default=5)
parser.add_argument("--target_level", type=int, default=3)
parser.add_argument("--move_s", type=float, default=1.5)
parser.add_argument("--open_at_s", type=float, default=0.4, help="when the opened run lets go [s]")
parser.add_argument("--window_s", type=float, default=0.1, help="the term's window after the release in this probe [s]")
parser.add_argument("--tol", type=float, default=0.01, help="relative tolerance on the closed form")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--mutant",
    type=str,
    default="",
    choices=[
        "",
        "line_not_segment",
        "distance_ignored",
        "time_multiplied",
        "no_gate",
        "window_ignored",
        "mug_origin",
        "reset_billed",
    ],
)
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import gymnasium as gym
    import numpy as np
    import torch

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_tree import standard_hang as hang
    from isaaclab_tasks.contrib.trossen_mug_tree.mdp import _LOOP_CENTER_B, branch_frame
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (
        HANG_APPROACH_SPEED_FLOOR,
        HANG_APPROACH_TIME_S,
        HANG_HELD_STARTS_PATH,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    rule = hang.approach_overspeed
    mutant = args_cli.mutant
    if mutant == "line_not_segment":
        hang.approach_overspeed = lambda a, b, b0, ax, s, f, t, dt, cap=2.0: rule(
            a, b, b0, ax, (-1e6, 1e6), f, t, dt, cap
        )
    elif mutant == "distance_ignored":
        hang.approach_overspeed = lambda a, b, b0, ax, s, f, t, dt, cap=2.0: rule(a, b, b0, ax, s, f, 1e9, dt, cap)
    elif mutant == "time_multiplied":
        hang.approach_overspeed = lambda a, b, b0, ax, s, f, t, dt, cap=2.0: rule(a, b, b0, ax, s, f, 1.0 / t, dt, cap)
    elif mutant == "mug_origin":
        hang._loop_centre = lambda env: env.scene["object"].data.root_pos_w.torch - env.scene.env_origins
    f_rule = hang.approach_overspeed

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    if getattr(env_cfg.rewards, "approach_speed", None) is None:
        print("[approach-speed] the task config has no approach_speed term: set S2R_HANG_APPROACH_SPEED_COST_PER_M")
        return 2
    with open(HANG_HELD_STARTS_PATH) as f:
        all_starts = json.load(f)
    starts = [st for st in all_starts if st["level"] == args_cli.start_level]
    target = next(st for st in all_starts if st["level"] == args_cli.target_level)
    checks: dict[str, bool] = {}
    info: dict = {"mutant": mutant}

    # ---- Part A: the rule on points moved by hand ----
    g = torch.Generator().manual_seed(args_cli.seed)
    dt = 1.0 / 30.0
    s_range = (-0.005, 0.105)

    def frames(m: int):
        ax = torch.nn.functional.normalize(torch.randn(m, 3, generator=g), dim=-1)
        b0 = torch.randn(m, 3, generator=g)
        side = torch.nn.functional.normalize(torch.linalg.cross(ax, torch.randn(m, 3, generator=g)), dim=-1)
        return b0, ax, side

    worst = 0.0
    ok = True
    for v, floor, tau in ((0.4, 0.08, 0.6), (0.3, 0.05, 0.8), (0.5, 0.1, 0.3), (0.2, 0.08, 0.6)):
        b0, ax, _ = frames(16)
        reach = (v - floor) * tau
        start = s_range[1] + reach + 0.2
        # a step far shorter than the control step: the rule does not depend on it, and the sum then is the integral
        fine = dt / 20.0
        steps = int(round((start - s_range[1]) / (v * fine)))
        billed = torch.zeros(16, dtype=torch.float64)
        prev = (b0 + start * ax).double()
        for k in range(1, steps + 1):
            now = (b0 + (start - k * v * fine) * ax).double()
            billed += f_rule(prev, now, b0.double(), ax.double(), s_range, floor, tau, fine) * fine
            prev = now
        want = (v - floor) ** 2 * tau / (2.0 * v)
        err = float(((billed - want).abs() / want).max())
        worst = max(worst, err)
        ok &= err <= args_cli.tol
    checks["A_closed_form_of_a_straight_run_onto_the_tip"] = bool(ok)
    info["A_closed_form_worst_relative_error"] = round(worst, 4)

    b0, ax, side = frames(16)
    v, floor, tau, offset = 0.3, 0.08, 0.6, 0.03
    p_a = b0 + 0.02 * ax + offset * side
    p_b = p_a + v * dt * ax
    got = f_rule(p_a, p_b, b0, ax, s_range, floor, tau, dt)
    checks["A_constant_offset_along_the_branch"] = bool(((got - (v - floor - offset / tau)).abs() < 1e-4).all())

    zero = True
    p_a = b0 + 0.05 * ax + 0.01 * side
    zero &= bool((f_rule(p_a, p_a + 0.08 * dt * side, b0, ax, s_range, 0.08, 0.6, dt) == 0).all())
    zero &= bool((f_rule(p_a, p_a, b0, ax, s_range, 0.08, 0.6, dt) == 0).all())
    far = b0 + 0.05 * ax + 0.6 * side
    zero &= bool((f_rule(far, far + 0.6 * dt * ax, b0, ax, s_range, 0.08, 0.6, dt) == 0).all())
    checks["A_nothing_at_the_floor_at_rest_or_far_away"] = zero
    beyond = b0 + 1.0 * ax
    checks["A_distance_is_to_the_segment"] = bool(
        (f_rule(beyond, beyond + 0.6 * dt * ax, b0, ax, s_range, 0.08, 0.6, dt) == 0).all()
    )
    jump = f_rule(p_a, p_a + 1.0 * side, b0, ax, s_range, 0.08, 0.6, dt, 2.0)
    checks["A_a_jump_is_billed_the_cap"] = bool(((jump - 2.0).abs() < 1e-6).all())

    # ---- Part B: the term in the env ----
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum.grow_held = None
        env_cfg.curriculum.approach_speed_ramp = None
        env_cfg.rewards.approach_speed.weight = -1.0
        env_cfg.rewards.approach_speed.params["release_window_s"] = (
            0.0 if mutant == "window_ignored" else args_cli.window_s
        )
        if mutant == "no_gate":
            env_cfg.rewards.approach_speed.params["sensor_name"] = None
        env_cfg.events.reset_held_start.params["fraction"] = 1.0
        env_cfg.events.reset_held_start.params["trajectory"] = starts
        env_cfg.episode_length_s = 600.0
        if env_cfg.terminations.tree_toppled is not None:
            env_cfg.terminations.tree_toppled.params.update(max_tilt=1.0e3, max_shift=1.0e3)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        obj = u.scene["object"]
        origins = u.scene.env_origins
        am = u.action_manager
        arm_term = am.get_term("arm_action")
        names = list(am.active_terms)
        dims = am.action_term_dim
        i_arm, i_grip = names.index("arm_action"), names.index("gripper_action")
        arm_cols = slice(sum(dims[:i_arm]), sum(dims[: i_arm + 1]))
        grip_cols = slice(sum(dims[:i_grip]), sum(dims[: i_grip + 1]))
        scale = torch.as_tensor(arm_term._scale, device=dev, dtype=torch.float32).reshape(-1, dims[i_arm])[0]
        q_start = torch.tensor([starts[0]["pose"][name] for name in arm_term._joint_names], device=dev)
        q_target = torch.tensor([target["pose"][name] for name in arm_term._joint_names], device=dev)
        rm = u.reward_manager
        i_term = rm.active_terms.index("approach_speed")
        term = rm.get_term_cfg("approach_speed")
        params = term.params
        if mutant == "reset_billed":
            # the term keeps its stored position over a reset and no longer sees a first step
            term.func.reset = lambda env_ids=None: None
            original_call = hang.loop_approach_overspeed.__call__

            def unmasked(self, env, *a, **k):
                buf = env.episode_length_buf
                env.episode_length_buf = buf + 1
                try:
                    return original_call(self, env, *a, **k)
                finally:
                    env.episode_length_buf = buf

            hang.loop_approach_overspeed.__call__ = unmasked
        steps = int(round(args_cli.move_s / u.step_dt))
        window_steps = int(round(args_cli.window_s / u.step_dt))
        loop_b = np.array(_LOOP_CENTER_B, dtype=np.float64)

        def loop_here() -> torch.Tensor:
            """The loop centre from the mug's pose with this probe's own rotation (xyzw quaternion)."""
            p = (obj.data.root_pos_w.torch - origins).double().cpu().numpy()
            q = obj.data.root_quat_w.torch.double().cpu().numpy()
            qv, qw = q[:, :3], q[:, 3:4]
            t = 2.0 * np.cross(qv, loop_b[None])
            rotated = loop_b[None] + qw * t + np.cross(qv, t)
            return torch.tensor(p + rotated, device=dev, dtype=torch.float32)

        def run(open_at: int | None = None, reset_at: int | None = None):
            """Per step: what the manager billed, what the rule gives on the recomputed loop, steps since the grasp
            last held (this probe's own count), and whether the step is the first after a reset."""
            env.reset()
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, arm_cols] = (q_target - q_start) / scale
            prev = loop_here()
            since = torch.full((n,), 1 << 20, device=dev, dtype=torch.long)
            first = True
            rows = []
            for k in range(steps):
                if reset_at is not None and k == reset_at:
                    env.reset()
                    prev = loop_here()
                    since[:] = 1 << 20
                    first = True
                act[:, grip_cols] = 1.0 if open_at is not None and k >= open_at else -1.0
                env.step(act)
                now = loop_here()
                billed = -rm._step_reward[:, i_term].clone()
                held = std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5
                since = torch.where(held, torch.zeros_like(since), since + 1)
                b0, ax = branch_frame(u, params["branch_base_env"], params["branch_axis_env"], now)
                want = rule(
                    prev,
                    now,
                    b0,
                    ax,
                    params["s_range"],
                    HANG_APPROACH_SPEED_FLOOR,
                    HANG_APPROACH_TIME_S,
                    u.step_dt,
                    params["cap"],
                )
                rows.append((billed, want, since.clone(), first))
                prev = now
                first = False
            return rows

        def compare(rows):
            """Worst gap between the billing and the rule inside the window, and the most billed outside it."""
            gap, outside = 0.0, 0.0
            for billed, want, since, first in rows:
                if first:
                    continue
                inside = since <= window_steps
                gap = max(gap, float(((billed - want).abs() * inside).max()))
                outside = max(outside, float((billed * ~inside).max()))
            return gap, outside

        closed = run()
        gap, outside = compare(closed)
        paid_worlds = torch.stack([(b > 0.01) & (s == 0) for b, _, s, f in closed if not f]).any(dim=0)
        checks["B_closed_billed_equals_the_rule_on_the_recomputed_loop"] = bool(gap < 2e-3 and outside == 0.0)
        checks["B_closed_the_commanded_carry_is_billed"] = bool(paid_worlds.float().mean() > 0.5)
        info["B_closed_worst_gap_m_s"] = round(gap, 5)
        info["B_closed_worlds_billed"] = int(paid_worlds.sum())
        info["B_closed_billed_m_per_world_median"] = round(
            float(torch.stack([b for b, _, _, _ in closed]).sum(dim=0).median()) * float(u.step_dt), 4
        )

        opened = run(open_at=int(round(args_cli.open_at_s / u.step_dt)))
        gap, outside = compare(opened)
        in_window = torch.stack([(b > 0.01) & (s > 0) & (s <= window_steps) for b, _, s, f in opened if not f]).any(
            dim=0
        )
        after = torch.stack([(w > 0.05) & (s > window_steps) & (s < 1 << 19) for _, w, s, f in opened if not f]).any(
            dim=0
        )
        checks["B_opened_billed_equals_the_rule_inside_the_window_and_nothing_after"] = bool(
            gap < 2e-3 and outside == 0.0
        )
        checks["B_opened_the_window_after_the_release_is_billed"] = bool(in_window.float().mean() > 0.5)
        checks["B_opened_the_mug_still_exceeds_the_allowance_after_the_window"] = bool(after.float().mean() > 0.5)
        info["B_opened_worst_gap_m_s"] = round(gap, 5)
        info["B_opened_most_billed_outside_the_window"] = round(outside, 5)
        info["B_opened_worlds_billed_in_the_window"] = int(in_window.sum())
        info["B_opened_worlds_exceeding_after_the_window"] = int(after.sum())

        again = run(reset_at=steps // 3)
        first_after = again[steps // 3][0]
        checks["B_first_step_after_a_reset_bills_nothing"] = bool((first_after == 0).all())
        info["B_first_step_after_reset_max"] = round(float(first_after.max()), 5)

        env.close()
    ok = all(checks.values())
    print("[approach-speed] info:", info, flush=True)
    print("[approach-speed] checks:", checks, "ALL PASS" if ok else "FAIL", flush=True)
    if args_cli.out:
        with open(args_cli.out, "w") as f:
            json.dump({"info": info, "checks": checks, "pass": ok}, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
