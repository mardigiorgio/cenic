# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How easily the free mug tree tips over, against the balance of a rigid body of the asset's own shape and mass.

The tree task's tree over N worlds, the arm parked at home and held there, the tree's own termination switched off.
The reference values are TRI's SDF (base radius s, height z of the centre of mass, inertia per unit mass, branch
heights), never the built model:

1. values: mass, centre of mass and inertia per world as the simulation holds them; the centre of mass and the
   inertia per unit mass must be the SDF's whatever mass the world drew;
2. force calibration: an upward force of half the tree's weight leaves it standing, and one and a half times its
   weight lifts it g t^2 / 4 in t seconds, so the force the later tests ask for is the force the solver applies to the
   mass the world drew;
3. tilt and release: leaned about a point of its base rim and let go, the tree comes back upright below atan(s / z)
   and falls over above it, in every direction around the base;
4. push: a horizontal force through the trunk at the height h of each branch pair, raised slowly. A tree that
   friction holds (mu > s / h) first moves by tipping, at F = m g s / h; one it does not hold slides first, at
   mu m g, which is lower. So no tree may still stand untouched past m g s / h, and the base radius a tip implies,
   F h / (m g), must be the SDF's;
5. press: a downward force on the goal branch, raised slowly. At a point inside the base's radius no force tips the
   tree; at a point a distance r > s from the trunk axis it tips at F = m g s / (r - s), so the base radius the tip
   implies, F r / (m g + F), must be the SDF's.

Every direction of tilt and push points away from the robot, in a fan about the line from the robot's base through
the tree, so a falling tree meets nothing but the table.

  TROSSEN_RAILS=1 ./isaaclab.sh -p scripts/probes/probe_tree_tipping.py --solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET

import warp as wp

wp.config.enable_backward = False

TASK = "IsaacContrib-MugHang-Trossen-Std-v0"
GRAVITY = 9.81

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=96)
parser.add_argument(
    "--tree_mass_kg",
    type=float,
    nargs=2,
    default=None,
    help="the tree's mass bracket in kg, in place of the task's real-weight bracket",
)
parser.add_argument("--tilt_range", type=float, nargs=2, default=(0.50, 1.00), help="release angles [rad]")
parser.add_argument("--tilt_band", type=float, default=0.04, help="undecided band around atan(s / z) [rad]")
parser.add_argument("--ramp_s", type=float, default=12.0, help="seconds a force takes to reach its ceiling")
parser.add_argument("--ceiling", type=float, default=1.5, help="force ceiling over the tipping force")
parser.add_argument(
    "--radius_tolerance", type=float, default=0.05, help="relative tolerance on the base radius a tip implies"
)
parser.add_argument("--fan_deg", type=float, default=100.0, help="half-width of the fan of directions [deg]")
parser.add_argument("--press_inside_n", type=float, default=40.0, help="ceiling of the press inside the base [N]")
parser.add_argument(
    "--press_inside_tilt", type=float, default=0.03, help="lean a tree may take under the press inside the base [rad]"
)
parser.add_argument(
    "--press_radii",
    type=float,
    nargs=2,
    default=(0.054, 0.098),
    help="distances of the two press points from the trunk axis [m]: one inside the base's radius, one outside",
)
parser.add_argument("--moved_tilt", type=float, default=0.005, help="tilt that counts as tipping begun [rad]")
parser.add_argument("--moved_slide", type=float, default=0.003, help="slide that counts as sliding begun [m]")
parser.add_argument("--mu_bracket", type=float, nargs=2, default=(0.05, 1.5))
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def sdf_reference(path: str) -> dict:
    """The tree as TRI's SDF states it: inertial values, the base cylinder's radius, the branch pairs' heights."""
    link = ET.parse(path).getroot().find("model").find("link")
    inertial = link.find("inertial")
    inertia = inertial.find("inertia")
    ref = {
        "mass": float(inertial.find("mass").text),
        "com_z": float(inertial.find("pose").text.split()[2]),
        "ixx": float(inertia.find("ixx").text),
        "iyy": float(inertia.find("iyy").text),
        "izz": float(inertia.find("izz").text),
    }
    heights = set()
    for col in link.findall("collision"):
        name = col.get("name")
        if name == "base_col":
            ref["base_radius"] = float(col.find("geometry").find("cylinder").find("radius").text)
        elif name.endswith("_branch_col"):
            heights.add(round(float(col.find("pose").text.split()[2]), 4))
    ref["branch_heights"] = sorted(heights)
    return ref


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab_tasks.contrib.trossen_mug_tree.assets import MUG_TREE_SDF_PATH, TREE_MASS_KG
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    ref = sdf_reference(MUG_TREE_SDF_PATH)
    s, z_com = ref["base_radius"], ref["com_z"]
    tilt_critical = math.atan2(s, z_com)

    env_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        env_cfg.episode_length_s = 600.0
        # the arm at home, away from the tree, and the tree free to fall without ending the episode
        env_cfg.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        env_cfg.events.reset_held_start.params["fraction"] = 0.0
        if env_cfg.terminations.tree_toppled is not None:
            env_cfg.terminations.tree_toppled.params.update(max_tilt=1.0e3, max_shift=1.0e3)
        mass_params = env_cfg.events.tree_mass.params
        mass_params["start_range"] = tuple(mass_params["end_range"])
        if args_cli.tree_mass_kg is not None:
            mass_params["start_range"] = tuple(m / TREE_MASS_KG for m in args_cli.tree_mass_kg)
            mass_params["end_range"] = mass_params["start_range"]
        env = gym.make(TASK, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        am = u.action_manager
        terms = list(am.active_terms)
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        a1 = a0 + am.action_term_dim[terms.index("arm_action")]
        arm = am.get_term("arm_action")
        robot = u.scene["robot"]
        tree = u.scene["tree"]
        mug = u.scene["object"]
        z_axis = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
        idx = torch.arange(n, device=dev)

        def quantiles(x, q=(0.0, 0.5, 1.0)):
            if x.numel() == 0:
                return []
            return [round(float(v), 4) for v in torch.quantile(x.float(), torch.tensor(q, device=x.device))]

        def qmul(a, b):
            # Hamilton product a * b of (x, y, z, w) quaternions
            ax, ay, az, aw = a.unbind(-1)
            bx, by, bz, bw = b.unbind(-1)
            return torch.stack(
                [
                    aw * bx + ax * bw + ay * bz - az * by,
                    aw * by - ax * bz + ay * bw + az * bx,
                    aw * bz + ax * by - ay * bx + az * bw,
                    aw * bw - ax * bx - ay * by - az * bz,
                ],
                dim=-1,
            )

        def qrot(q, v):
            # v turned by the (x, y, z, w) quaternion q
            t = 2.0 * torch.linalg.cross(q[..., :3], v)
            return v + q[..., 3:4] * t + torch.linalg.cross(q[..., :3], t)

        def axis_angle(axis, angle):
            half = 0.5 * angle.unsqueeze(-1)
            return torch.cat([axis * torch.sin(half), torch.cos(half)], dim=-1)

        def up_tilt(q):
            # angle between the body's z axis and the world's
            return torch.acos((1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)).clamp(-1.0, 1.0))

        # the helpers against a turn whose result is known: z leaned by an angle toward d is z cos + d sin
        lean = torch.tensor([0.3, 0.9], device=dev)
        toward = torch.tensor([[1.0, 0.0, 0.0], [0.6, -0.8, 0.0]], device=dev)
        up = torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(2, 3)
        turned = qrot(axis_angle(torch.linalg.cross(up, toward), lean), up)
        expect = up * torch.cos(lean).unsqueeze(-1) + toward * torch.sin(lean).unsqueeze(-1)
        assert float((turned - expect).abs().max()) < 1e-6, "quaternion helpers do not lean z toward d"
        assert float((up_tilt(axis_angle(torch.linalg.cross(up, toward), lean)) - lean).abs().max()) < 1e-5
        ident = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=dev).expand(2, 4)
        assert float((qmul(axis_angle(toward, lean), ident) - axis_angle(toward, lean)).abs().max()) < 1e-6

        def release():
            # a zero wrench, written like any other: a composer that is only reset writes nothing
            zero = torch.zeros(n, 1, 3, device=dev)
            tree.permanent_wrench_composer.set_forces_and_torques_index(forces=zero, torques=zero, is_global=False)

        def start():
            u.reset()
            release()
            q_hold = robot.data.joint_pos.torch[:, arm._joint_ids].clone()
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, a0:a1] = (q_hold - arm._offset) / arm._scale
            ended = torch.zeros(n, dtype=torch.bool, device=dev)
            run(act, 15, ended)
            return act, ended

        def run(act, steps, ended, each=None):
            for k in range(steps):
                if each is not None:
                    each(k)
                _, _, term, trunc, _ = u.step(act)
                ended |= term | trunc

        def tree_mass():
            return tree.data.body_mass.torch.reshape(n, -1).sum(dim=1).clone()

        def apply(force_w, point_b):
            """A world-frame force on the tree at a body-frame point, as the force at the centre of mass and its
            moment about it, written every control step it acts in (the moment arm turns with the tree).

            The world-frame components go in as a body-frame wrench: this backend hands the composed body-frame
            wrench to a solver that reads it in the world frame, so a wrench written as global acts turned back by
            the body's orientation. The force calibration fails if that stops being so."""
            q = tree.data.root_quat_w.torch
            arm_w = qrot(q, point_b - tree.data.body_com_pos_b.torch.reshape(n, 3))
            tree.permanent_wrench_composer.set_forces_and_torques_index(
                forces=force_w.reshape(n, 1, 3).contiguous(),
                torques=torch.linalg.cross(arm_w, force_w).reshape(n, 1, 3).contiguous(),
                is_global=False,
            )

        def fan(slot):
            """World directions away from the robot, one of eight per ``slot``, and the azimuth each has in the tree's
            own frame (where on the base rim the tree pivots)."""
            away = (tree.data.root_pos_w.torch - robot.data.root_pos_w.torch)[:, :2]
            offset = math.radians(args_cli.fan_deg) * ((slot % 8).float() / 3.5 - 1.0)
            angle = torch.atan2(away[:, 1], away[:, 0]) + offset
            d_w = torch.stack([torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)], dim=-1)
            q = tree.data.root_quat_w.torch
            d_b = qrot(torch.cat([-q[:, :3], q[:, 3:4]], dim=-1), d_w)
            return d_w, torch.atan2(d_b[:, 1], d_b[:, 0])

        report = {"task": TASK, "solver": args_cli.solver, "num_envs": n, "reference_sdf": ref}
        report["reference_sdf"]["critical_tilt_rad"] = round(tilt_critical, 4)
        fails = []

        # 1. values
        act, ended = start()
        mass = tree_mass()
        com_b = tree.data.body_com_pos_b.torch.reshape(n, 3)
        inertia = tree.data.body_inertia.torch.reshape(n, 3, 3)
        eig = torch.linalg.eigvalsh(0.5 * (inertia + inertia.transpose(1, 2)))
        per_mass_axis = eig[:, 0] / mass
        per_mass_side = 0.5 * (eig[:, 1] + eig[:, 2]) / mass
        ref_axis = ref["izz"] / ref["mass"]
        ref_side = 0.5 * (ref["ixx"] + ref["iyy"]) / ref["mass"]
        report["values"] = {
            "mass_kg_min_median_max": quantiles(mass),
            "com_height_m_min_median_max": quantiles(com_b[:, 2]),
            "com_offset_from_the_axis_m_max": round(float(torch.linalg.vector_norm(com_b[:, :2], dim=-1).max()), 5),
            "inertia_about_the_trunk_per_kg_over_sdf_min_median_max": quantiles(per_mass_axis / ref_axis),
            "inertia_across_the_trunk_per_kg_over_sdf_min_median_max": quantiles(per_mass_side / ref_side),
            "robot_base_xy_m": [round(float(v), 3) for v in (robot.data.root_pos_w.torch - u.scene.env_origins)[0, :2]],
            "mug_xy_m": [round(float(v), 3) for v in (mug.data.root_pos_w.torch - u.scene.env_origins)[0, :2]],
            "tree_xy_m": [round(float(v), 3) for v in (tree.data.root_pos_w.torch - u.scene.env_origins)[0, :2]],
        }
        if float((com_b[:, 2] - z_com).abs().max()) > 0.002 or float(com_b[:, :2].abs().max()) > 0.001:
            fails.append("values: the centre of mass is not the SDF's")
        for name, ratio in (("about", per_mass_axis / ref_axis), ("across", per_mass_side / ref_side)):
            if float((ratio - 1.0).abs().max()) > 0.03:
                fails.append(
                    f"values: inertia {name} the trunk per unit mass is {float(ratio.min()):.3f}..{float(ratio.max()):.3f} of the SDF's"
                )

        # 2. force calibration, the force at the centre of mass
        centre = tree.data.body_com_pos_b.torch.reshape(n, 3).clone()
        p0 = tree.data.root_pos_w.torch.clone()
        apply(z_axis * (0.5 * mass * GRAVITY).unsqueeze(-1), centre)
        run(act, int(round(0.5 / u.step_dt)), ended)
        held = (tree.data.root_pos_w.torch[:, 2] - p0[:, 2]).clone()
        steps = int(round(0.2 / u.step_dt))
        # one and a half weights up and half a weight along world x: the tree stands turned about the vertical, so a
        # force applied in its own frame would carry it off along another line
        x_axis = torch.zeros(n, 3, device=dev)
        x_axis[:, 0] = 1.0
        p_held = tree.data.root_pos_w.torch.clone()
        apply((1.5 * z_axis + 0.5 * x_axis) * (mass * GRAVITY).unsqueeze(-1), centre)
        run(act, steps, ended)
        rise = (tree.data.root_pos_w.torch[:, 2] - p0[:, 2] - held)[~ended]
        rise_expected = 0.25 * GRAVITY * (steps * u.step_dt) ** 2
        drift = (tree.data.root_pos_w.torch - p_held)[~ended]
        release()
        report["force_calibration"] = {
            "height_change_under_half_the_weight_m_min_median_max": quantiles(held[~ended]),
            "rise_under_one_and_a_half_weights_over_expected_min_median_max": quantiles(rise / rise_expected),
            "drift_along_x_under_half_a_weight_over_expected_min_median_max": quantiles(drift[:, 0] / rise_expected),
            "drift_across_x_over_expected_max_abs": round(float((drift[:, 1] / rise_expected).abs().max()), 4),
            "tree_yaw_rad_min_median_max": quantiles(
                2.0 * torch.atan2(tree.data.root_quat_w.torch[:, 2], tree.data.root_quat_w.torch[:, 3])
            ),
            "worlds_ended": int(ended.sum()),
        }
        if (
            float((drift[:, 0] / rise_expected - 1.0).abs().max()) > 0.07
            or float((drift[:, 1] / rise_expected).abs().max()) > 0.05
        ):
            fails.append("force calibration: half a weight along world x does not carry the tree g t^2 / 4 along x")
        if float(held[~ended].abs().max()) > 0.001:
            fails.append("force calibration: half the tree's weight, upward, moves it")
        if float((rise / rise_expected - 1.0).abs().max()) > 0.07:
            fails.append(
                f"force calibration: one and a half weights lift the tree {float((rise / rise_expected).min()):.3f}..{float((rise / rise_expected).max()):.3f} of g t^2 / 4"
            )

        # 3. tilt and release
        act, ended = start()
        p0 = tree.data.root_pos_w.torch.clone()
        q0 = tree.data.root_quat_w.torch.clone()
        d_w, azimuth = fan(idx)
        lo, hi = args_cli.tilt_range
        angle = lo + (hi - lo) * idx.float() / max(n - 1, 1)
        pose = torch.cat(
            [
                p0
                + d_w * (s * (1.0 - torch.cos(angle))).unsqueeze(-1)
                + z_axis * (s * torch.sin(angle) + 0.001).unsqueeze(-1),
                qmul(axis_angle(torch.linalg.cross(z_axis, d_w), angle), q0),
            ],
            dim=-1,
        )
        tree.write_root_pose_to_sim_index(root_pose=pose)
        tree.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
        run(act, 1, ended)
        tilt_peak = up_tilt(tree.data.root_quat_w.torch).clone()
        tilt_first = tilt_peak.clone()

        def watch_tilt(_):
            torch.maximum(tilt_peak, up_tilt(tree.data.root_quat_w.torch), out=tilt_peak)

        run(act, int(round(4.0 / u.step_dt)), ended, each=watch_tilt)
        tilt_end = up_tilt(tree.data.root_quat_w.torch)
        fell = ((tilt_peak > angle + 0.3) | (tilt_end > angle + 0.2)) & ~ended
        back = (tilt_end < 0.05) & ~fell & ~ended
        report["tilt_and_release"] = {
            "critical_tilt_expected_rad": round(tilt_critical, 4),
            "largest_tilt_that_came_back_rad": round(float(angle[back].max()), 4) if bool(back.any()) else None,
            "smallest_tilt_that_fell_rad": round(float(angle[fell].min()), 4) if bool(fell.any()) else None,
            "came_back": int(back.sum()),
            "fell": int(fell.sum()),
            "neither": int((~back & ~fell & ~ended).sum()),
            "tilt_one_step_after_release_minus_set_rad_min_median_max": quantiles((tilt_first - angle)[~ended]),
            "worlds_ended": int(ended.sum()),
            "per_world": {
                "tilt_rad": [round(float(v), 4) for v in angle],
                "azimuth_in_the_tree_rad": [round(float(v), 4) for v in azimuth],
                "tilt_at_the_end_rad": [round(float(v), 4) for v in tilt_end],
                "fell": [bool(v) for v in fell],
                "came_back": [bool(v) for v in back],
            },
        }
        if float((tilt_first - angle)[~ended].abs().max()) > 0.05:
            fails.append("tilt and release: the tree is not at the tilt it was set to one step after the release")
        below = (angle < tilt_critical - args_cli.tilt_band) & ~ended
        above = (angle > tilt_critical + args_cli.tilt_band) & ~ended
        if bool((below & ~back).any()):
            fails.append(
                f"tilt and release: {int((below & ~back).sum())} of {int(below.sum())} trees released below the critical tilt did not come back upright (from {float(angle[below & ~back].min()):.3f} rad)"
            )
        if bool((above & ~fell).any()):
            fails.append(
                f"tilt and release: {int((above & ~fell).sum())} of {int(above.sum())} trees released above the critical tilt did not fall (up to {float(angle[above & ~fell].max()):.3f} rad)"
            )

        def ramp(force_dir_w, point_b, ceiling_n):
            """Raise a force along ``force_dir_w`` at ``point_b`` to ``ceiling_n`` over the ramp; the force at which
            each tree first tips or slides, and which of the two it was."""
            act, ended = start()
            p_rest = tree.data.root_pos_w.torch.clone()
            q_rest = tree.data.root_quat_w.torch.clone()
            mass_now = tree_mass()
            dir_w = force_dir_w()
            total = int(round(args_cli.ramp_s / u.step_dt))
            first = torch.full((n,), -1, dtype=torch.long, device=dev)
            tipped = torch.zeros(n, dtype=torch.bool, device=dev)
            tilt_peak = torch.zeros(n, device=dev)
            slide_peak = torch.zeros(n, device=dev)
            ceil = ceiling_n(mass_now)

            def each(k):
                tilt = up_tilt(tree.data.root_quat_w.torch) - up_tilt(q_rest)
                slide = torch.linalg.vector_norm((tree.data.root_pos_w.torch - p_rest)[:, :2], dim=-1)
                torch.maximum(tilt_peak, tilt, out=tilt_peak)
                torch.maximum(slide_peak, slide, out=slide_peak)
                tips = tilt > args_cli.moved_tilt
                new = (first < 0) & (tips | (slide > args_cli.moved_slide))
                first[new] = k
                tipped[new] = tips[new]
                apply(dir_w * (ceil * (k + 1) / total).unsqueeze(-1), point_b)

            run(act, total, ended, each=each)
            release()
            # the force in effect over the step before the motion was seen
            force_at = ceil * first.clamp(min=0).float() / total
            return {
                "mass": mass_now,
                "moved": (first >= 0) & ~ended,
                "tipped": tipped & ~ended,
                "force": force_at,
                "ceiling": ceil,
                "tilt_peak": tilt_peak,
                "slide_peak": slide_peak,
                "ended": ended,
            }

        # 4. push
        heights = torch.tensor(ref["branch_heights"], device=dev)
        h = heights[idx % len(ref["branch_heights"])]
        point = torch.stack([torch.zeros_like(h), torch.zeros_like(h), h], dim=-1)
        res = ramp(
            lambda: fan(idx // len(ref["branch_heights"]))[0], point, lambda m: args_cli.ceiling * m * GRAVITY * s / h
        )
        tip_force = res["mass"] * GRAVITY * s / h
        ratio = res["force"] / tip_force
        mu_implied = res["force"] / (res["mass"] * GRAVITY)
        radius_implied = res["force"] * h / (res["mass"] * GRAVITY)
        rows = {}
        for k, hk in enumerate(ref["branch_heights"]):
            grp = (idx % len(ref["branch_heights"]) == k) & ~res["ended"]
            tips, slides = grp & res["moved"] & res["tipped"], grp & res["moved"] & ~res["tipped"]
            rows[f"{hk:.3f}"] = {
                "base_radius_over_height": round(s / hk, 3),
                "worlds": int(grp.sum()),
                "tipped_first": int(tips.sum()),
                "slid_first": int(slides.sum()),
                "never_moved": int((grp & ~res["moved"]).sum()),
                "tipping_force_expected_n_min_median_max": quantiles(tip_force[grp]),
                "force_at_first_tip_n_min_median_max": quantiles(res["force"][tips]),
                "base_radius_implied_by_the_tips_m_min_median_max": quantiles(radius_implied[tips]),
                "force_at_first_slide_over_tipping_force_min_median_max": quantiles(ratio[slides]),
                "friction_implied_by_the_slides_min_median_max": quantiles(mu_implied[slides]),
            }
        report["push"] = {"by_height_m": rows, "worlds_ended": int(res["ended"].sum())}
        alive = ~res["ended"]
        tol = args_cli.radius_tolerance
        if bool((alive & ~res["moved"]).any()):
            fails.append(
                f"push: {int((alive & ~res['moved']).sum())} trees neither tipped nor slid at {args_cli.ceiling} times their tipping force"
            )
        late = alive & res["moved"] & (ratio > 1.0 + tol)
        if bool(late.any()):
            fails.append(
                f"push: {int(late.sum())} trees first moved above their tipping force (up to {float(ratio[late].max()):.2f} of it)"
            )
        early = alive & res["moved"] & res["tipped"] & (ratio < 1.0 - tol)
        if bool(early.any()):
            fails.append(
                f"push: {int(early.sum())} trees tipped as if their base were narrower (implied radius down to {float(radius_implied[early].min()):.4f} m, the SDF's is {s} m)"
            )
        slid = alive & res["moved"] & ~res["tipped"]
        if bool(slid.any()) and (
            float(mu_implied[slid].min()) < args_cli.mu_bracket[0]
            or float(mu_implied[slid].max()) > args_cli.mu_bracket[1]
        ):
            fails.append(
                f"push: the slides imply friction {float(mu_implied[slid].min()):.3f}..{float(mu_implied[slid].max()):.3f}, outside {args_cli.mu_bracket}"
            )

        # 5. press, on the goal branch's side of the trunk (the tree's +x)
        r_in, r_out = args_cli.press_radii
        if not r_in < s < r_out:
            raise ValueError(f"press radii {r_in}, {r_out} must straddle the base radius {s}")
        outside = idx % 2 == 1
        radius = torch.where(outside, torch.full((n,), r_out, device=dev), torch.full((n,), r_in, device=dev))
        point = torch.stack(
            [radius, torch.zeros_like(radius), torch.full_like(radius, ref["branch_heights"][0])], dim=-1
        )
        res = ramp(
            lambda: -z_axis,
            point,
            lambda m: torch.where(
                outside, args_cli.ceiling * m * GRAVITY * s / (r_out - s), torch.full_like(m, args_cli.press_inside_n)
            ),
        )
        tip_force = res["mass"] * GRAVITY * s / (r_out - s)
        radius_implied = res["force"] * r_out / (res["mass"] * GRAVITY + res["force"])
        out_grp, in_grp = outside & ~res["ended"], ~outside & ~res["ended"]
        report["press"] = {
            "outside_the_base": {
                "distance_from_the_axis_m": r_out,
                "worlds": int(out_grp.sum()),
                "tipped": int((out_grp & res["moved"] & res["tipped"]).sum()),
                "never_moved": int((out_grp & ~res["moved"]).sum()),
                "tipping_force_expected_n_min_median_max": quantiles(tip_force[out_grp]),
                "force_at_first_tip_n_min_median_max": quantiles(res["force"][out_grp & res["moved"]]),
                "base_radius_implied_by_the_tips_m_min_median_max": quantiles(radius_implied[out_grp & res["moved"]]),
            },
            "inside_the_base": {
                "distance_from_the_axis_m": r_in,
                "worlds": int(in_grp.sum()),
                "press_ceiling_n": args_cli.press_inside_n,
                "press_ceiling_over_the_trees_weight_min_median_max": quantiles(
                    args_cli.press_inside_n / (res["mass"][in_grp] * GRAVITY)
                ),
                "largest_tilt_rad_min_median_max": quantiles(res["tilt_peak"][in_grp]),
                "largest_slide_m_min_median_max": quantiles(res["slide_peak"][in_grp]),
            },
            "worlds_ended": int(res["ended"].sum()),
        }
        gave = in_grp & ((res["tilt_peak"] > args_cli.press_inside_tilt) | (res["slide_peak"] > args_cli.moved_slide))
        if bool(gave.any()):
            fails.append(
                f"press: {int(gave.sum())} of {int(in_grp.sum())} trees tipped or slid under a press inside the base's radius (lean up to {float(res['tilt_peak'][in_grp].max()):.3f} rad, slide up to {float(res['slide_peak'][in_grp].max()):.4f} m)"
            )
        off = out_grp & (~res["moved"] | ~res["tipped"] | ((radius_implied / s - 1.0).abs() > tol))
        if bool(off.any()):
            seen = radius_implied[out_grp & res["moved"]]
            span = f"{float(seen.min()):.4f}..{float(seen.max()):.4f} m" if seen.numel() else "none moved"
            fails.append(
                f"press: {int(off.sum())} of {int(out_grp.sum())} trees did not tip as a base of radius {s} m does under a press outside it (implied radius {span})"
            )
        report["fails"] = fails

        for section in ("reference_sdf", "values", "force_calibration", "tilt_and_release", "push", "press"):
            print(f"[tree-tipping] {section}:", flush=True)
            for key, val in report[section].items():
                if key == "per_world":
                    continue
                if isinstance(val, dict):
                    for sub, row in val.items():
                        print(f"[tree-tipping]    {key} {sub}: {row}", flush=True)
                else:
                    print(f"[tree-tipping]    {key}: {val}", flush=True)
        print(f"[tree-tipping] {'ALL PASS' if not fails else 'FAIL: ' + '; '.join(fails)}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
