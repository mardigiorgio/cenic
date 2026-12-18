# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The charge on force against the tree (trossen_mug_tree.mdp.tree_contact_excess over the mug's and the arm's tree
sensors), against a hung mug pressed down by a known force.

The rig-standard hang with the charge switched on (S2R_HANG_TREE_LOAD_COST above 0), every world started from the
recorded state with the mug hanging at rest and the arm at home. A mug at rest that touches neither the table nor the
arm is held up by the tree alone, so the tree carries the mug's weight and whatever else pushes the mug down, however
the mug sits on it. The tree is given the heavy end of its mass schedule, so a press on the mug moves the mug and not
the tree (a light tree tips under a mug pressed out past its base, which is the tree's physics and not this term's):

1. at rest: the mug's tree sensor reads the mug's weight, the arm's reads nothing, and both terms are zero (the
   weight is under the allowance);
2. pressed: a downward force F at the mug's centre of mass, a different F per world from zero up, raised over a
   second and held: the tree's force on the mug is vertical, and wherever the mug comes to rest on the tree its
   sensor reads weight + F, its term reads weight + F - allowance from zero up to cap - allowance and no further,
   raised to the charge's power; the same function with a lower allowance and cap does the same about those, plain
   and raised to a second power; the arm's term stays zero and the tree stands where it stood;
3. billing: at the ramp's end weight the reward manager bills the worlds pressed past the allowance, each the cost
   times its term, and no other.

  S2R_HANG_TREE_LOAD_COST=10 TROSSEN_RAILS=1 ./isaaclab.sh -p scripts/probes/probe_tree_load_term.py physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

import warp as wp

wp.config.enable_backward = False

TASK = "IsaacContrib-MugHang-Trossen-Std-v0"
GRAVITY = 9.81

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--press_max_n", type=float, default=70.0, help="largest downward force on a mug [N]")
parser.add_argument(
    "--low_allowance_cap_n", type=float, nargs=2, default=(2.0, 8.0), help="the second allowance and cap [N]"
)
parser.add_argument(
    "--second_power", type=float, default=2.0, help="power of the term's second form, checked beside the charge's own"
)
parser.add_argument("--table_clearance_m", type=float, default=0.005, help="a mug this far above the table is off it")
parser.add_argument("--tolerance", type=float, default=0.05, help="relative tolerance on a force reading")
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
    import torch

    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import (
        MUG_RIM_HEIGHT,
        MUG_RIM_RADIUS,
    )
    from isaaclab_tasks.contrib.trossen_mug_slide.mdp import _sensor_force_mag
    from isaaclab_tasks.contrib.trossen_mug_tree import mdp as tree_mdp
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (
        _HANG_HELD_STARTS,
        HANG_TREE_LOAD_ALLOWANCE_N,
        HANG_TREE_LOAD_CAP_N,
        HANG_TREE_LOAD_COST,
        HANG_TREE_LOAD_POWER,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    if HANG_TREE_LOAD_COST <= 0.0:
        raise SystemExit("the charge is off: run with S2R_HANG_TREE_LOAD_COST above 0")
    allowance, cap, power = HANG_TREE_LOAD_ALLOWANCE_N, HANG_TREE_LOAD_CAP_N, HANG_TREE_LOAD_POWER

    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        env_cfg.episode_length_s = 600.0
        if env_cfg.terminations.tree_toppled is not None:
            env_cfg.terminations.tree_toppled.params.update(max_tilt=1.0e3, max_shift=1.0e3)
        mass_params = env_cfg.events.tree_mass.params
        mass_params["end_range"] = tuple(mass_params["start_range"])
        table_z = float(env_cfg.scene.object.init_state.pos[2])
        rim_height, rim_radius = MUG_RIM_HEIGHT, MUG_RIM_RADIUS
        # every world from the recorded state with the mug hanging at rest and the arm at home
        env_cfg.events.reset_held_start.params["fraction"] = 1.0
        env_cfg.events.reset_held_start.params["trajectory"] = [st for st in _HANG_HELD_STARTS if st["level"] == -1]
        env_cfg.events.reset_held_start.params["skip_env_ids"] = ()
        env = gym.make(TASK, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        am = u.action_manager
        rm = u.reward_manager
        terms = list(am.active_terms)
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        a1 = a0 + am.action_term_dim[terms.index("arm_action")]
        arm = am.get_term("arm_action")
        robot = u.scene["robot"]
        tree = u.scene["tree"]
        mug = u.scene["object"]
        idx = torch.arange(n, device=dev)

        def quantiles(x):
            if x.numel() == 0:
                return []
            return [round(float(v), 4) for v in torch.quantile(x.float(), torch.tensor([0.0, 0.5, 1.0], device=dev))]

        def up_tilt(q):
            return torch.acos((1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)).clamp(-1.0, 1.0))

        def term(name):
            cfg = rm.get_term_cfg(name)
            return tree_mdp.tree_contact_excess(u, **cfg.params)

        def mug_lowest():
            """Height above the table of the lowest point of the mug's body, a cylinder from its base centre along
            its axis."""
            q = mug.data.root_quat_w.torch
            axis_z = 1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)
            base_z = mug.data.root_pos_w.torch[:, 2] - u.scene.env_origins[:, 2] - table_z
            low_end = torch.minimum(base_z, base_z + rim_height * axis_z)
            return low_end - rim_radius * torch.sqrt((1.0 - axis_z**2).clamp(min=0.0))

        def press(force_n):
            # A downward force at the mug's centre of mass, written like any other wrench (zero included). Its
            # world-frame components go in as a body-frame force: this backend hands the composed body-frame wrench to
            # a solver that reads it in the world frame, so a force written as global acts turned back by the mug's
            # orientation. The pressed check fails if that stops being so (the tree's force on the mug must be
            # vertical).
            force = torch.zeros(n, 1, 3, device=dev)
            force[:, 0, 2] = -force_n
            mug.permanent_wrench_composer.set_forces_and_torques_index(
                forces=force, torques=torch.zeros(n, 1, 3, device=dev), is_global=False
            )

        ended = torch.zeros(n, dtype=torch.bool, device=dev)

        def run(act, steps, each=None):
            for k in range(steps):
                if each is not None:
                    each(k)
                _, _, done, trunc, _ = u.step(act)
                ended.__ior__(done | trunc)

        def averaged(act, steps, force_n):
            """Mean over ``steps`` control steps, under the press ``force_n``, of the two sensors' readings, the two
            terms, the mug's term with the low allowance and cap, the horizontal part of the tree's force on the
            mug, and the low term raised to the second power."""
            acc = torch.zeros(7, n, device=dev)

            def each(_):
                press(force_n)
                acc[0] += _sensor_force_mag(u, "object_tree_contact")
                acc[1] += _sensor_force_mag(u, "arm_tree_contact")
                acc[2] += term("tree_load_mug")
                acc[3] += term("tree_load_arm")
                acc[4] += tree_mdp.tree_contact_excess(u, "object_tree_contact", threshold=low_allowance, cap=low_cap)
                net = u.scene.sensors["object_tree_contact"].data.force_matrix_w.torch.sum(dim=2).reshape(n, -1, 3)
                acc[5] += torch.linalg.vector_norm(net.sum(dim=1)[:, :2], dim=-1)
                acc[6] += tree_mdp.tree_contact_excess(
                    u, "object_tree_contact", threshold=low_allowance, cap=low_cap, power=second_power
                )

            run(act, steps, each=each)
            return acc / steps

        for name in ("tree_load_mug", "tree_load_arm"):
            if name not in rm.active_terms:
                raise SystemExit(f"the reward manager has no term {name}")
        report = {
            "task": TASK,
            "solver": args_cli.solver,
            "num_envs": n,
            "allowance_n": allowance,
            "cap_n": cap,
            "power": power,
            "second_power": args_cli.second_power,
        }
        fails = []
        tol = args_cli.tolerance
        low_allowance, low_cap = args_cli.low_allowance_cap_n
        second_power = args_cli.second_power

        def charged(load_n, allowance_n, cap_n, power_):
            """The term under a load: the load's excess over the allowance, counted up to the cap, raised to the
            power."""
            return (load_n - allowance_n).clamp(min=0.0, max=cap_n - allowance_n) ** power_

        def outside(value, load_n, allowance_n, cap_n, power_):
            """How far a term's value lies outside what a load known within the tolerance allows: the term rises
            with the load, so it lies between the terms of the load's lower and upper bound."""
            slack = tol * load_n + 0.05
            low = charged(load_n - slack, allowance_n, cap_n, power_)
            high = charged(load_n + slack, allowance_n, cap_n, power_)
            return torch.maximum(low - value, value - high).clamp(min=0.0)

        u.reset()
        no_press = torch.zeros(n, device=dev)
        press(no_press)
        q_hold = robot.data.joint_pos.torch[:, arm._joint_ids].clone()
        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, a0:a1] = (q_hold - arm._offset) / arm._scale
        second = int(round(1.0 / u.step_dt))
        run(act, second)
        weight = mug.data.body_mass.torch.reshape(n, -1).sum(dim=1) * GRAVITY
        mug_p0 = mug.data.root_pos_w.torch.clone()
        tree_p0 = tree.data.root_pos_w.torch.clone()
        tree_q0 = tree.data.root_quat_w.torch.clone()

        # 1. at rest
        rest = averaged(act, second // 3, no_press)
        report["at_rest"] = {
            "mug_weight_n_min_median_max": quantiles(weight),
            "mug_sensor_over_weight_min_median_max": quantiles(rest[0] / weight),
            "arm_sensor_n_max": round(float(rest[1].max()), 4),
            "mug_term_max": round(float(rest[2].max()), 4),
            "arm_term_max": round(float(rest[3].max()), 4),
            "mug_speed_m_s_max": round(float(torch.linalg.vector_norm(mug.data.root_lin_vel_w.torch, dim=-1).max()), 4),
        }
        if float((rest[0] / weight - 1.0).abs().max()) > tol:
            fails.append(
                f"at rest: the mug's tree sensor reads {float((rest[0] / weight).min()):.3f}..{float((rest[0] / weight).max()):.3f} of the mug's weight"
            )
        if float(rest[1].max()) > 0.01:
            fails.append(f"at rest: the arm's tree sensor reads {float(rest[1].max()):.3f} N with the arm at home")
        if float(weight.max()) < allowance and float(torch.maximum(rest[2], rest[3]).max()) > 0.0:
            fails.append("at rest: a term is above zero under a load below the allowance")

        # 2. pressed
        force = args_cli.press_max_n * idx.float() / max(n - 1, 1)
        run(act, second, each=lambda k: press(force * (k + 1) / second))
        run(act, second, each=lambda k: press(force))
        held = averaged(act, second // 3, force)
        load = weight + force
        expected = charged(load, allowance, cap, power)
        expected_low = charged(load, low_allowance, low_cap, 1.0)
        expected_low_powered = charged(load, low_allowance, low_cap, second_power)
        moved = torch.linalg.vector_norm(mug.data.root_pos_w.torch - mug_p0, dim=-1)
        speed = torch.linalg.vector_norm(mug.data.root_lin_vel_w.torch, dim=-1)
        clearance = mug_lowest()
        # held up by the tree alone: at rest, clear of the table, the arm at home and the episode still running
        on_tree = (speed < 0.02) & (clearance > args_cli.table_clearance_m) & ~ended
        tree_slide = torch.linalg.vector_norm((tree.data.root_pos_w.torch - tree_p0)[:, :2], dim=-1)
        tree_lean = (up_tilt(tree.data.root_quat_w.torch) - up_tilt(tree_q0)).abs()
        for i in range(0, n, max(n // 16, 1)):
            print(
                f"[tree-load] world {i:3d} press {float(force[i]):5.1f} N: mug moved {float(moved[i]) * 1e3:6.1f} mm,"
                f" speed {float(speed[i]):.3f} m/s, {float(clearance[i]) * 1e3:6.1f} mm above the table, sensor"
                f" {float(held[0][i]):6.2f} N, term {float(held[2][i]):5.2f}, tree slide"
                f" {float(tree_slide[i]) * 1e3:5.2f} mm, lean {float(tree_lean[i]):.4f} rad",
                flush=True,
            )
        report["pressed"] = {
            "press_n_min_median_max": quantiles(force),
            "worlds_at_rest_on_the_tree": int(on_tree.sum()),
            "largest_press_at_rest_on_the_tree_n": round(float(force[on_tree].max()), 2)
            if bool(on_tree.any())
            else None,
            "mug_moved_m_min_median_max": quantiles(moved[on_tree]),
            "mug_sensor_over_weight_plus_press_min_median_max": quantiles((held[0] / load)[on_tree]),
            "horizontal_part_of_the_trees_force_n_max": round(float(held[5][on_tree].max()), 4)
            if bool(on_tree.any())
            else None,
            "horizontal_part_over_load_max_above_1_n": round(float((held[5] / load)[on_tree & (load > 1.0)].max()), 4)
            if bool((on_tree & (load > 1.0)).any())
            else None,
            "mug_term_minus_expected_n_min_median_max": quantiles((held[2] - expected)[on_tree]),
            "worlds_past_the_allowance": int((on_tree & (load > allowance + 0.5)).sum()),
            "mug_term_largest": round(float(held[2][on_tree].max()), 3) if bool(on_tree.any()) else None,
            "worlds_past_the_cap": int((on_tree & (load > cap + 0.5)).sum()),
            "low_term_minus_expected_n_min_median_max": quantiles((held[4] - expected_low)[on_tree]),
            "low_term_largest": round(float(held[4][on_tree].max()), 3) if bool(on_tree.any()) else None,
            "worlds_past_the_low_cap": int((on_tree & (load > low_cap + 0.5)).sum()),
            "low_powered_term_minus_expected_min_median_max": quantiles((held[6] - expected_low_powered)[on_tree]),
            "low_powered_term_largest": round(float(held[6][on_tree].max()), 3) if bool(on_tree.any()) else None,
            "arm_term_max": round(float(held[3].max()), 4),
            "tree_mass_kg_min_median_max": quantiles(tree.data.body_mass.torch.reshape(n, -1).sum(dim=1)),
            "tree_slide_m_max": round(float(tree_slide.max()), 5),
            "tree_lean_rad_max": round(float(tree_lean.max()), 5),
            "worlds_ended": int(ended.sum()),
        }
        if int(on_tree.sum()) < int(0.9 * n):
            fails.append(f"pressed: only {int(on_tree.sum())} of {n} mugs are at rest on the tree")
        if bool(on_tree.any()):
            ratio = (held[0] / load)[on_tree]
            if float((ratio - 1.0).abs().max()) > tol:
                fails.append(
                    f"pressed: the mug's tree sensor reads {float(ratio.min()):.3f}..{float(ratio.max()):.3f} of weight plus press"
                )
            if float((held[5] - 0.02 * load)[on_tree].max()) > 0.01:
                fails.append(
                    f"pressed: the tree's force on the mug is not vertical (up to {float(held[5][on_tree].max()):.2f} N sideways)"
                )
            if float(outside(held[2], load, allowance, cap, power)[on_tree].max()) > 1e-4:
                fails.append("pressed: the mug's term is not weight plus press less the allowance, to the power")
            if not bool((on_tree & (load > allowance + 0.5)).any()):
                fails.append("pressed: no press at rest on the tree passed the allowance, raise --press_max_n")
            if not bool((on_tree & (load > cap + 0.5)).any()):
                fails.append("pressed: no press at rest on the tree passed the cap, raise --press_max_n")
            elif float(held[2][on_tree].max()) > (cap - allowance) ** power * (1.0 + 1e-5) + 1e-3:
                fails.append(
                    f"pressed: the mug's term exceeds cap less allowance ({float(held[2][on_tree].max()):.2f})"
                )
            if float(outside(held[4], load, low_allowance, low_cap, 1.0)[on_tree].max()) > 1e-4:
                fails.append("pressed: with the low allowance and cap the term is not the excess up to the cap")
            if float(outside(held[6], load, low_allowance, low_cap, second_power)[on_tree].max()) > 1e-4:
                fails.append("pressed: the low term at the second power is not the excess up to the cap, to that power")
            if float(held[6][on_tree].max()) > (low_cap - low_allowance) ** second_power * (1.0 + 1e-5) + 1e-3:
                fails.append(
                    f"pressed: the low term at the second power exceeds its cap ({float(held[6][on_tree].max()):.2f})"
                )
            if not bool((on_tree & (load > low_cap + 0.5)).any()):
                fails.append("pressed: no press at rest on the tree passed the low cap")
            elif float(held[4][on_tree].max()) > low_cap - low_allowance + 1e-3:
                fails.append(f"pressed: the low term exceeds cap less allowance ({float(held[4][on_tree].max()):.2f})")
        if float(held[3].max()) > 0.0:
            fails.append("pressed: the arm's term is above zero with the arm at home")
        if float(tree_slide.max()) > 0.003 or float(tree_lean.max()) > 0.03:
            fails.append(
                f"pressed: the heavy tree moved under a press on the mug (slide {float(tree_slide.max()):.4f} m, lean {float(tree_lean.max()):.3f} rad)"
            )

        # 3. billing at the ramp's end weight
        i_mug = rm.active_terms.index("tree_load_mug")
        rm.get_term_cfg("tree_load_mug").weight = -HANG_TREE_LOAD_COST
        run(act, 2, each=lambda k: press(force))
        billed = rm._step_reward[:, i_mug].clone()
        under = on_tree & (load < allowance - 0.5)
        over = on_tree & (load > allowance + 0.5)
        report["billing"] = {
            "cost_per_newton_to_the_power_second": HANG_TREE_LOAD_COST,
            "power": power,
            "billed_per_second_over_cost_times_excess_min_median_max": quantiles(
                (billed / (-HANG_TREE_LOAD_COST * expected.clamp(min=1e-6)))[over]
            ),
            "billed_under_the_allowance_max_abs": round(float(billed[under].abs().max()), 5)
            if bool(under.any())
            else None,
        }
        if bool(under.any()) and float(billed[under].abs().max()) > 0.0:
            fails.append("billing: a world loaded under the allowance is billed")
        if bool(over.any()):
            rate = (billed / (-HANG_TREE_LOAD_COST * expected.clamp(min=1e-6)))[over]
            if float((rate - 1.0).abs().max()) > 2.0 * tol * power:
                fails.append(
                    f"billing: the pressed worlds are billed {float(rate.min()):.3f}..{float(rate.max()):.3f} of cost times the term"
                )
        press(no_press)
        report["fails"] = fails

        for section in ("at_rest", "pressed", "billing"):
            print(f"[tree-load] {section}:", flush=True)
            for key, val in report[section].items():
                print(f"[tree-load]    {key}: {val}", flush=True)
        print(f"[tree-load] {'ALL PASS' if not fails else 'FAIL: ' + '; '.join(fails)}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
