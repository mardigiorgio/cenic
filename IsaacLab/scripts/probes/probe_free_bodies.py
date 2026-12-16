# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The free bodies of the two rig-standard tasks, read from the built physics model and tested by moving them.

The board task's board and rack, or the tree task's mug and tree, over N worlds with the arm parked at home and held
there:

1. values: each body's mass, the friction of its colliders and its placement, as the worlds drew them;
2. rest: two seconds leave every body where it stood;
3. gravity: raised 3 cm and let go, every body is falling two steps later and is back at its rest height at the end;
4. slide: given 0.2 m/s along the table, every body moves, stops, and the distance it took is the one a friction
   coefficient inside a plausible bracket gives (v^2 / (2 g d); a body bolted down does not move, a body without
   friction does not stop).

  TROSSEN_RAILS=1 ./isaaclab.sh -p scripts/probes/probe_free_bodies.py --task tree --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

import warp as wp

wp.config.enable_backward = False

TASKS = {
    "board": ("IsaacContrib-BoardPick-Trossen-v0", ("object", "rack"), ("board", "rack")),
    "tree": ("IsaacContrib-MugHang-Trossen-Std-v0", ("object", "tree"), ("mug", "tree")),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, required=True, choices=sorted(TASKS))
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--raise_m", type=float, default=0.03)
parser.add_argument("--kick_m_s", type=float, default=0.2)
parser.add_argument(
    "--mu_bracket", type=float, nargs=2, default=(0.05, 1.5), help="the slide's implied friction must land inside"
)
parser.add_argument(
    "--physics_hz",
    type=float,
    default=0.0,
    help="override the physics step rate [Hz] at the same control rate: collision detection runs once per physics step (0: the task's own)",
)
parser.add_argument(
    "--contacts_out",
    type=str,
    default="",
    help="npz: the contact points on every body at rest (body-frame point, world normal, stiffness, partner), per world",
)
parser.add_argument(
    "--trace_out",
    type=str,
    default="",
    help="npz: every body's pose and velocity at each control step of the slide, per world",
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
    import torch
    from isaaclab_newton.physics import NewtonManager

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    task_id, names, labels = TASKS[args_cli.task]
    env_cfg, _ = resolve_task_config(task_id, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        if args_cli.physics_hz > 0.0:
            control_dt = env_cfg.sim.dt * env_cfg.decimation
            env_cfg.decimation = int(round(control_dt * args_cli.physics_hz))
            env_cfg.sim.dt = control_dt / env_cfg.decimation
            env_cfg.sim.render_interval = env_cfg.decimation
        # the arm at home, away from every body
        env_cfg.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        env_cfg.events.reset_held_start.params["fraction"] = 0.0
        if args_cli.task == "tree":
            env_cfg.events.tree_mass.params["start_range"] = tuple(env_cfg.events.tree_mass.params["end_range"])
        env = gym.make(task_id, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        origins = u.scene.env_origins
        am = u.action_manager
        terms = list(am.active_terms)
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        a1 = a0 + am.action_term_dim[terms.index("arm_action")]
        arm = am.get_term("arm_action")
        robot = u.scene["robot"]
        bodies = [u.scene[nm] for nm in names]
        q3 = torch.tensor([0.0, 0.5, 1.0], device=dev)

        def spread(x):
            return [round(float(v), 4) for v in torch.quantile(x.float(), q3)]

        def yaw(q):
            return torch.atan2(2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2))

        def up_tilt(q):
            # angle between the body's z axis and the world's
            return torch.acos((1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)).clamp(-1.0, 1.0))

        def start():
            u.reset()
            q_hold = robot.data.joint_pos.torch[:, arm._joint_ids].clone()
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, a0:a1] = (q_hold - arm._offset) / arm._scale
            return act

        # the task's charge on pushing the body it must leave alone: the reward term, and the body it reads
        push_term, push_label = {"board": ("rack_push", "rack"), "tree": ("tree_push", "tree")}[args_cli.task]
        rm = u.reward_manager
        push_idx = rm.active_terms.index(push_term)
        push_weight = rm.get_term_cfg(push_term).weight
        billed = torch.zeros(n, device=dev)
        trace = None

        def run(act, steps, ended):
            for _ in range(steps):
                _, _, term, trunc, _ = u.step(act)
                ended |= term | trunc
                # the path the charge billed this step [m]: its reward over its weight
                billed.add_(
                    torch.where(ended, torch.zeros_like(billed), rm._step_reward[:, push_idx] * u.step_dt / push_weight)
                )
                if trace is not None:
                    trace.append(
                        torch.stack(
                            [
                                torch.cat(
                                    [
                                        b.data.root_pos_w.torch - origins,
                                        b.data.root_quat_w.torch,
                                        b.data.root_lin_vel_w.torch,
                                        b.data.root_ang_vel_w.torch,
                                    ],
                                    dim=-1,
                                )
                                for b in bodies
                            ],
                            dim=0,
                        ).cpu()
                    )

        report = {"task": task_id, "num_envs": n, "bodies": {}}
        fails = []

        # 1. values
        act = start()
        for body, label in zip(bodies, labels):
            mass = body.data.body_mass.torch.reshape(n, -1).sum(dim=1)
            mu = wp.to_torch(body._root_view.get_attribute("shape_material_mu", NewtonManager.get_model())).reshape(
                n, -1
            )
            p = body.data.root_pos_w.torch - origins
            row = {
                "class": type(body).__name__,
                "mass_kg_min_median_max": spread(mass),
                "collider_friction_min_median_max": spread(mu.reshape(-1)),
                "colliders": int(mu.shape[1]),
                "placement_x_m_min_median_max": spread(p[:, 0]),
                "placement_y_m_min_median_max": spread(p[:, 1]),
                "rest_height_m_min_median_max": spread(p[:, 2]),
                "yaw_rad_min_median_max": spread(yaw(body.data.root_quat_w.torch)),
            }
            report["bodies"][label] = row
            if not bool((mass > 0).all()):
                fails.append(f"{label}: a world has no mass")

        # 2. rest
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        run(act, 15, ended)
        p0 = [b.data.root_pos_w.torch.clone() for b in bodies]
        q0 = [b.data.root_quat_w.torch.clone() for b in bodies]
        billed.zero_()
        run(act, int(round(2.0 / u.step_dt)), ended)
        # a body nothing pushes is billed nothing
        report["push_charge"] = {
            "term": push_term,
            "body": push_label,
            "weight": push_weight,
            "billed_at_rest_m_min_median_max": spread(billed[~ended]),
        }
        if float(billed[~ended].max()) > 5e-4:
            fails.append(
                f"{push_term}: bills {float(billed[~ended].max()) * 1000:.2f} mm of path for a {push_label} at rest for 2 s"
            )
        for body, label, pa, qa in zip(bodies, labels, p0, q0):
            drift = torch.linalg.vector_norm(body.data.root_pos_w.torch - pa, dim=-1)[~ended]
            turn = (up_tilt(body.data.root_quat_w.torch) - up_tilt(qa)).abs()[~ended]
            report["bodies"][label]["rest_drift_m_min_median_max"] = spread(drift)
            report["bodies"][label]["rest_tilt_change_rad_min_median_max"] = spread(turn)
            if float(drift.max()) > 0.002 or float(turn.max()) > 0.01:
                fails.append(
                    f"{label}: does not stay at rest (drift {float(drift.max()):.4f} m, tilt {float(turn.max()):.4f} rad)"
                )
        report["rest_worlds_ended"] = int(ended.sum())
        if args_cli.contacts_out:
            import numpy as np  # noqa: PLC0415

            # the collision pipeline's contacts at rest, for each of the task's bodies: the Newton body nearest the
            # body's root in each world, and every contact one of its shapes is in
            model, state, con = NewtonManager.get_model(), NewtonManager.get_state_0(), NewtonManager.get_contacts()
            count = int(con.rigid_contact_count.numpy()[0])
            sh0, sh1 = con.rigid_contact_shape0.numpy()[:count], con.rigid_contact_shape1.numpy()[:count]
            pt0, pt1 = con.rigid_contact_point0.numpy()[:count], con.rigid_contact_point1.numpy()[:count]
            nrm = con.rigid_contact_normal.numpy()[:count]
            stiff = (
                con.rigid_contact_stiffness.numpy()[:count]
                if con.rigid_contact_stiffness is not None
                else np.zeros(count)
            )
            shape_body = model.shape_body.numpy()
            body_world = model.body_world.numpy()
            body_pos = state.body_q.numpy()[:, :3]
            body_com = model.body_com.numpy()
            rows = {
                "label": [],
                "world": [],
                "point_b": [],
                "normal_w": [],
                "stiffness": [],
                "partner_body": [],
                "com_b": [],
            }
            for body, label in zip(bodies, labels):
                root = body.data.root_pos_w.torch.cpu().numpy()
                for w in range(n):
                    cand = np.nonzero(body_world == w)[0]
                    b = cand[np.argmin(np.linalg.norm(body_pos[cand] - root[w], axis=1))]
                    b0, b1 = shape_body[sh0], shape_body[sh1]
                    for side, own, other, pts in ((0, b0, b1, pt0), (1, b1, b0, pt1)):
                        for i in np.nonzero(own == b)[0]:
                            rows["label"].append(label)
                            rows["world"].append(w)
                            rows["point_b"].append(pts[i])
                            rows["normal_w"].append(nrm[i] if side == 0 else -nrm[i])
                            rows["stiffness"].append(stiff[i])
                            rows["partner_body"].append(int(other[i]))
                            rows["com_b"].append(body_com[b])
            np.savez(
                args_cli.contacts_out,
                **{k: np.array(v) for k, v in rows.items()},
                labels=np.array(labels),
                quat=torch.stack([b.data.root_quat_w.torch for b in bodies], dim=0).cpu().numpy(),
                contact_count=count,
                contact_max=int(con.rigid_contact_max),
            )

        # 3. gravity: every body raised together, so the board stays in its slot's line and the mug beside the tree
        act = start()
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        run(act, 15, ended)
        rest = [b.data.root_pos_w.torch.clone() for b in bodies]
        for body in bodies:
            pose = torch.cat([body.data.root_pos_w.torch, body.data.root_quat_w.torch], dim=-1).clone()
            pose[:, 2] += args_cli.raise_m
            body.write_root_pose_to_sim_index(root_pose=pose)
            body.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
        run(act, 2, ended)
        falling = [b.data.root_lin_vel_w.torch[:, 2].clone() for b in bodies]
        run(act, int(round(2.0 / u.step_dt)), ended)
        for body, label, pr, vz in zip(bodies, labels, rest, falling):
            dz = (body.data.root_pos_w.torch[:, 2] - pr[:, 2])[~ended]
            report["bodies"][label]["falling_speed_two_steps_after_release_m_s_min_median_max"] = spread(vz[~ended])
            report["bodies"][label]["height_above_rest_after_the_drop_m_min_median_max"] = spread(dz)
            if not bool((vz[~ended] < -0.05).all()):
                fails.append(f"{label}: not falling after the release in {int((vz[~ended] >= -0.05).sum())} worlds")
            if float(dz.abs().max()) > 0.006:
                fails.append(
                    f"{label}: not back at its rest height after the drop (off by up to {float(dz.abs().max()):.4f} m)"
                )
        report["gravity_worlds_ended"] = int(ended.sum())

        # 4. slide: every body kicked together along the table
        act = start()
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        run(act, 15, ended)
        p0 = [b.data.root_pos_w.torch.clone() for b in bodies]
        q0 = [b.data.root_quat_w.torch.clone() for b in bodies]
        vel = torch.zeros(n, 6, device=dev)
        vel[:, 0] = args_cli.kick_m_s
        for body in bodies:
            body.write_root_velocity_to_sim_index(root_velocity=vel)
        billed.zero_()
        trace = [] if args_cli.trace_out else None
        run(act, int(round(2.0 / u.step_dt)), ended)
        if trace is not None:
            import numpy as np  # noqa: PLC0415

            # [step, body, world, 13]: position (env frame), quaternion, linear and angular velocity
            np.savez(
                args_cli.trace_out,
                trace=torch.stack(trace, dim=0).numpy(),
                bodies=np.array(labels),
                step_dt=float(u.step_dt),
                start_pos=torch.stack([pa - origins for pa in p0], dim=0).cpu().numpy(),
                start_quat=torch.stack(q0, dim=0).cpu().numpy(),
                friction=np.stack(
                    [
                        wp.to_torch(b._root_view.get_attribute("shape_material_mu", NewtonManager.get_model()))
                        .reshape(n, -1)
                        .mean(dim=1)
                        .cpu()
                        .numpy()
                        for b in bodies
                    ]
                ),
            )
            trace = None
        # a kicked body slides a measured distance and stops: the charge must bill that distance (a path is never
        # shorter than the straight line between its ends, and a slide along one line is not much longer), plus its
        # share of the turn
        kicked = bodies[labels.index(push_label)]
        k0, kq0 = p0[labels.index(push_label)], q0[labels.index(push_label)]
        slid = torch.linalg.vector_norm(kicked.data.root_pos_w.torch - k0, dim=-1)[~ended]
        yawed = ((yaw(kicked.data.root_quat_w.torch) - yaw(kq0) + torch.pi).remainder(2.0 * torch.pi) - torch.pi).abs()[
            ~ended
        ]
        bill = billed[~ended]
        report["push_charge"]["slide_m_min_median_max"] = spread(slid)
        report["push_charge"]["billed_for_the_slide_m_min_median_max"] = spread(bill)
        report["push_charge"]["billed_over_slide_min_median_max"] = spread(bill / slid.clamp(min=1e-6))
        report["push_charge"]["billed_minus_slide_minus_a_tenth_of_the_yaw_m_min_median_max"] = spread(
            bill - slid - 0.1 * yawed
        )
        if bool((bill < slid - 2e-4).any()):
            fails.append(
                f"{push_term}: bills less than the {push_label}'s slide in {int((bill < slid - 2e-4).sum())} worlds (as little as {float((bill / slid.clamp(min=1e-6)).min()):.2f} of it)"
            )
        if bool((bill > 1.25 * slid + 0.1 * yawed + 2e-3).any()):
            fails.append(
                f"{push_term}: bills more than 1.25 of the {push_label}'s slide plus its turn in {int((bill > 1.25 * slid + 0.1 * yawed + 2e-3).sum())} worlds (up to {float((bill / slid.clamp(min=1e-6)).max()):.2f} of it)"
            )
        for body, label, pa, qa in zip(bodies, labels, p0, q0):
            d = torch.linalg.vector_norm((body.data.root_pos_w.torch - pa)[:, :2], dim=-1)[~ended]
            turned = (yaw(body.data.root_quat_w.torch) - yaw(qa) + torch.pi).remainder(2.0 * torch.pi) - torch.pi
            report["bodies"][label]["yaw_change_in_the_slide_rad_min_median_max"] = spread(turned[~ended])
            report["bodies"][label]["tilt_after_the_slide_rad_min_median_max"] = spread(
                up_tilt(body.data.root_quat_w.torch)[~ended]
            )
            report["bodies"][label]["sideways_share_of_the_slide_min_median_max"] = spread(
                (
                    (body.data.root_pos_w.torch - pa)[:, 1].abs()
                    / torch.linalg.vector_norm((body.data.root_pos_w.torch - pa)[:, :2], dim=-1).clamp(min=1e-6)
                )[~ended]
            )
            speed = torch.linalg.vector_norm(body.data.root_lin_vel_w.torch, dim=-1)[~ended]
            mu_eff = args_cli.kick_m_s**2 / (2.0 * 9.81 * d.clamp(min=1e-6))
            report["bodies"][label]["slide_distance_m_min_median_max"] = spread(d)
            report["bodies"][label]["speed_at_the_end_m_s_min_median_max"] = spread(speed)
            report["bodies"][label]["friction_implied_by_the_slide_min_median_max"] = spread(mu_eff)
            report["bodies"][label]["friction_implied_by_the_slide_p10_p90"] = [
                round(float(v), 4) for v in torch.quantile(mu_eff, torch.tensor([0.1, 0.9], device=dev))
            ]
            report["bodies"][label]["slide_distance_per_world_m"] = [round(float(v), 4) for v in d]
            report["bodies"][label]["collider_friction_mean_per_world"] = [
                round(float(v), 4)
                for v in wp.to_torch(body._root_view.get_attribute("shape_material_mu", NewtonManager.get_model()))
                .reshape(n, -1)
                .mean(dim=1)[~ended]
            ]
            # the board rides in the rack's slot, so its slide is the rack's: only the bodies standing on the table
            # are held to the bracket
            if label != "board":
                if float(d.min()) < 0.0005:
                    fails.append(f"{label}: does not move when kicked ({float(d.min()):.5f} m)")
                if float(speed.max()) > 0.005:
                    fails.append(f"{label}: does not stop after the kick ({float(speed.max()):.4f} m/s)")
                lo, hi = args_cli.mu_bracket
                if float(mu_eff.min()) < lo or float(mu_eff.max()) > hi:
                    fails.append(
                        f"{label}: slide implies friction {float(mu_eff.min()):.3f}..{float(mu_eff.max()):.3f}, outside {lo}..{hi}"
                    )
        report["slide_worlds_ended"] = int(ended.sum())
        report["fails"] = fails

        for label, row in report["bodies"].items():
            print(f"[free-bodies] {label}:", flush=True)
            for key, val in row.items():
                if key.endswith("per_world_m") or key.endswith("per_world"):
                    continue
                print(f"[free-bodies]    {key}: {val}", flush=True)
        print(
            f"[free-bodies] worlds that ended during a test: rest {report['rest_worlds_ended']}, gravity {report['gravity_worlds_ended']}, slide {report['slide_worlds_ended']}",
            flush=True,
        )
        print(f"[free-bodies] {'ALL PASS' if not fails else 'FAIL: ' + '; '.join(fails)}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
