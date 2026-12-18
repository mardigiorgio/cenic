# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scripted mug-on-tree hang from the table, through the action manager, and held start states along its carry.

The rig-standard hang with the tree and the mug at their nominal spots (their placement events zeroed; the mass,
friction, gain and move-law randomization on, the tree's mass drawn from its end-of-curriculum bracket), every reset
at the deep pre-grasp of the reset bank, the held-start event and the curricula off, the tree's topple termination
replaced by the same thresholds read per step (so a disturbed tree stays observable). No policy: the script sends joint
targets as actions, action = (target - the arm term's offset) / its scale, so the command limiter, the firmware move
law and the binary gripper act on every command as they do in training.

One pass, from a reset, is a schedule of rest-to-rest joint moves (constant acceleration, cruise, constant
deceleration) and dwells:

1. close: the binary gripper closes at the pre-grasp, arm still.
2. raise: the TCP goes straight up (IK on the vendor URDF chain, orientation kept) to ``--raise_low_m``, dwells, then
   to ``--raise_m``, dwells.
3. carry to the level-5 arm pose of the start file. ``straight``: one joint-space line. ``via``: the wrist joints
   interpolate linearly while the three shoulder joints keep the mug's centre (the median grasp of one preliminary
   close) on the straight line between its raised and level-5 positions; the path is the joint-space polyline through
   ``--carry_segments`` evenly spaced knots of that construction.
4. ladder: the level 5, 4, 3, 2, 1, 0 arm poses in turn down to ``--ladder_end``, then a settle there; the release
   below starts from that level.
5. release: the gripper opens with the arm still for ``--open_wait_s``, then the pass's retreat: ``still`` (none),
   ``ladder`` (back through the level 1, 2, 3 poses), ``sweep`` (joint 0 turned by ``--sweep_rad``, which carries the
   fingers back out of the mug about the base axis), ``diag`` (both at once); the arm then holds.

Every world runs the schedule on its own clock: the clock advances one scheduled step per control step while the arm
is within a tolerance of the scheduled target (``--gate_move`` in a move, ``--gate_dwell`` in a dwell) and slows to a
stop at twice that error. The limiter settles each world's joints at a speed of its own, so a slow world stays on the
scheduled joint path and takes longer; the time each world needs is a result. A pass ends when every world has had
``--release_s`` since its opening.

Read every step, per world: arm joint positions and velocities, carriage joints, the limiter's command, the mug's pose
in the env frame and in the TCP frame, the clamp gate and per-pad forces, the branch threading, the tree's tilt and
shift, the contact forces arm-tree, mug-tree, mug-table, arm-table and arm-links-on-mug, any termination, and each
condition of the hang's success term with its latch. Reported per phase: how long it took across worlds, worlds still
holding at its end (clamp gate, mug within ``--max_drift`` of its seated place in the hand), the mug's slip in the hand
since the end of the close, the tree's disturbance, contact force peaks, the smallest gap of a mug proxy (wall
cylinder plus handle points) to the tree's collision cylinders at the tree's nominal pose and to the table top,
tracking error, and the phase at which each lost world was lost; per pass: the time from the close to the opening, the
hung-latch count within ``--release_s`` of the opening and when it latched, the wrist-roll speed each world's limiter
settled at during the carry, and the ratio of the joint velocity the limiter reads to the joint's mean velocity over
the period.

Held start states: in the pass with the highest latch count, the latched world whose mug path is nearest the median of
the latched worlds gives the measured arm joints, carriage joints and mug pose at the end of the close (clamped on the
table), of the low raise's dwell, of the raise's dwell, and where the measured wrist roll crosses 0.2, 0.4, 0.6, 0.8 of
its travel in the carry. They are appended to the start file's levels 0-5 as levels 6.. in order of distance from the
goal and written to ``--out_json``.

    ./isaaclab.sh -p scripts/probes/probe_hang_scripted_carry.py --solver icf-adaptive physics=newton
    ./isaaclab.sh -p scripts/probes/probe_hang_scripted_carry.py --passes via:sweep --speed 1.5 --close_s 0.5 --dwell_s 0.1 --settle_s 0.3 --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--starts", type=str, default="", help="start file with the level 0-5 poses; default: the task's own"
)
parser.add_argument(
    "--passes",
    type=str,
    nargs="+",
    default=["via:sweep", "via:still", "via:ladder", "via:diag", "straight:sweep"],
    help="carry:release per pass",
)
parser.add_argument(
    "--close_s",
    type=float,
    default=1.0,
    help="durations below are the schedule's; a world takes longer where its limiter is slower",
)
parser.add_argument("--raise_low_m", type=float, default=0.03)
parser.add_argument("--raise_m", type=float, default=0.10)
parser.add_argument("--raise_low_s", type=float, default=0.5)
parser.add_argument("--raise_s", type=float, default=1.0)
parser.add_argument("--dwell_s", type=float, default=0.2, help="dwell after each raise and at level 5")
parser.add_argument("--carry_s", type=float, default=5.5)
parser.add_argument("--carry_segments", type=int, default=5)
parser.add_argument(
    "--ladder_s", type=float, nargs=5, default=[0.7, 0.7, 0.7, 0.7, 0.6], help="level 5-4, 4-3, 3-2, 2-1, 1-0"
)
parser.add_argument(
    "--ladder_end", type=int, default=0, choices=(0, 1, 2), help="the ladder's last level, where the gripper opens"
)
parser.add_argument("--settle_s", type=float, default=0.4, help="at the ladder's last level before the opening")
parser.add_argument("--open_wait_s", type=float, default=0.3, help="arm still after the opening, before a retreat")
parser.add_argument("--retreat_s", type=float, default=0.6, help="per retreat knot")
parser.add_argument(
    "--release_s", type=float, default=4.0, help="time every world gets after its opening; the latch counts within it"
)
parser.add_argument("--sweep_rad", type=float, default=-0.2, help="joint 0 turn of the sweep retreat")
parser.add_argument("--speed", type=float, default=1.0, help="divides every scheduled move duration")
parser.add_argument("--ramp", type=float, default=0.3, help="share of a motion spent accelerating (and decelerating)")
parser.add_argument(
    "--gate_move",
    type=float,
    default=0.05,
    help="[rad] tracking error up to which a world's clock runs at full rate in a move",
)
parser.add_argument("--gate_dwell", type=float, default=0.02, help="[rad] the same in a dwell")
parser.add_argument("--max_pass_s", type=float, default=40.0)
parser.add_argument(
    "--max_drift", type=float, default=0.03, help="[m] mug displacement in the hand that still counts held"
)
parser.add_argument(
    "--record_pass", type=int, default=-1, help="pass that gives the recorded levels; -1: highest latch count"
)
parser.add_argument(
    "--urdf",
    type=str,
    default=os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "vendor",
            "trossen_arm_description",
            "urdf",
            "generated",
            "stationary_ai.urdf",
        )
    ),
)
parser.add_argument("--out_json", type=str, default="", help="start file with the recorded levels appended")
parser.add_argument("--report", type=str, default="", help="full measurement record (JSON)")
parser.add_argument("--npz", type=str, default="", help="per-step arrays of every pass")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

ARM = [f"follower_left_joint_{i}" for i in range(6)]
TABLE_TOP_Z = 0.02  # [m] the table guard's top face
MUG_RADIUS = 0.04  # [m] wall
MUG_HEIGHT = 0.097  # [m] rim
HANDLE_X = (0.045, 0.058, 0.066)  # [m] body-frame x of the handle points of the clearance proxy
HANDLE_Z = (0.031, 0.087)  # [m] their z span
HANDLE_HALF_WIDTH = 0.008  # [m]
CARRY_MARKS = (0.2, 0.4, 0.6, 0.8)


def main() -> int:  # noqa: C901
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg
    from scipy.spatial.transform import Rotation as Rot

    from isaaclab.utils.math import quat_apply, subtract_frame_transforms

    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags, clamp_grasp
    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import EE_TCP_OFFSET
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import ARM_JOINT_CLIP
    from isaaclab_tasks.contrib.trossen_mug_tree.assets import TRI_COLLISION_CYLINDERS
    from isaaclab_tasks.contrib.trossen_mug_tree.mdp import branch_through_handle, tree_tilt
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg import (
        GOAL_BRANCH_AXIS_ENV,
        GOAL_BRANCH_BASE_ENV,
        TREE_POS,
        TREE_YAW_DEG,
    )
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (
        HANG_HELD_STARTS_PATH,
        HANG_TREE_SHIFT_LIMIT,
        HANG_TREE_TILT_LIMIT,
        TREE_MASS_SCALE,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    starts_path = args_cli.starts or HANG_HELD_STARTS_PATH
    with open(starts_path) as f:
        starts = json.load(f)
    # the levels below 0 are the return home after the hang; the scripted pass ends at the release
    ladder_levels = sorted(st["level"] for st in starts if st["level"] >= 0)
    assert ladder_levels[:6] == [0, 1, 2, 3, 4, 5], ladder_levels
    L = {
        st["level"]: np.array([st["pose"][nm] for nm in ARM], dtype=np.float64)
        for st in starts
        if 0 <= st["level"] <= 5
    }
    passes = [tuple(p.split(":")) for p in args_cli.passes]
    for carry, release in passes:
        assert carry in ("straight", "via") and release in ("still", "ladder", "sweep", "diag"), (carry, release)
    report: dict = {"task": args_cli.task, "solver": args_cli.solver, "starts": starts_path, "args": vars(args_cli)}

    # Clearance proxy: the mug as its wall cylinder plus points on the handle, against the tree's collision cylinders at
    # the tree's nominal pose and against the table top.
    R_tree = Rot.from_euler("z", TREE_YAW_DEG, degrees=True)
    cylinders = []
    for name, (cp, crpy, cr, cl) in TRI_COLLISION_CYLINDERS.items():
        c = np.array(TREE_POS) + R_tree.apply(cp)
        d = (R_tree * Rot.from_euler("xyz", crpy)).apply([0.0, 0.0, 1.0])
        cylinders.append((name, c - 0.5 * cl * d, c + 0.5 * cl * d, cr))
    ang = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
    proxy = np.array(
        [[MUG_RADIUS * np.cos(t), MUG_RADIUS * np.sin(t), z] for z in np.linspace(0.0, MUG_HEIGHT, 8) for t in ang]
        + [
            [x, y, z]
            for x in HANDLE_X
            for y in (-HANDLE_HALF_WIDTH, HANDLE_HALF_WIDTH)
            for z in np.linspace(*HANDLE_Z, 5)
        ]
    )

    def proxy_gaps(mug: np.ndarray):
        """Per pose [..., 7]: gap of the mug proxy to the nearest tree cylinder, that cylinder's index, and the
        proxy's lowest point above the table."""
        flat = mug.reshape(-1, 7).astype(np.float64)
        gap, which, table = np.full(len(flat), np.inf), np.zeros(len(flat), dtype=int), np.zeros(len(flat))
        for a in range(0, len(flat), 2000):
            b = min(a + 2000, len(flat))
            pts = flat[a:b, None, :3] + np.einsum("kij,pj->kpi", Rot.from_quat(flat[a:b, 3:]).as_matrix(), proxy)
            table[a:b] = pts[..., 2].min(axis=1) - TABLE_TOP_Z
            for ci, (_, c0, c1, cr) in enumerate(cylinders):
                d = c1 - c0
                sc = np.clip(((pts - c0) @ d) / (d @ d), 0.0, 1.0)
                dist = np.linalg.norm(pts - (c0 + sc[..., None] * d), axis=-1).min(axis=1) - cr
                closer = dist < gap[a:b]
                gap[a:b] = np.where(closer, dist, gap[a:b])
                which[a:b] = np.where(closer, ci, which[a:b])
        shape = mug.shape[:-1]
        return gap.reshape(shape), which.reshape(shape), table.reshape(shape)

    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.episode_length_s = 600.0
        ev = env_cfg.events
        ev.reset_tree_pose.params["pose_range"] = {k: (0.0, 0.0) for k in ev.reset_tree_pose.params["pose_range"]}
        ev.reset_object_position.params["pose_range"] = {
            k: (0.0, 0.0) for k in {*ev.reset_object_position.params["pose_range"], "x", "y", "z", "yaw"}
        }
        ev.randomize_arm_start.params["position_range"] = (0.0, 0.0)
        ev.reset_arm_grasp_bank.params["bank_fraction"] = 1.0
        ev.reset_arm_grasp_bank.params["alpha_min"] = 1.0
        # the task may start its episodes short of the pre-grasp; the script starts at it
        if "alpha_max" in ev.reset_arm_grasp_bank.params:
            ev.reset_arm_grasp_bank.params["alpha_max"] = 1.0
        # and reads the pre-grasp off the arm action's anchor
        if "anchor_pose" in ev.reset_arm_grasp_bank.params:
            ev.reset_arm_grasp_bank.params["anchor_pose"] = dict(ev.reset_arm_grasp_bank.params["pose"])
        ev.reset_held_start.params["fraction"] = 0.0
        ev.tree_mass.params["start_range"] = tuple(TREE_MASS_SCALE)
        ev.tree_mass.params["end_range"] = tuple(TREE_MASS_SCALE)
        if env_cfg.terminations.tree_toppled is None:
            topple = {"max_tilt": HANG_TREE_TILT_LIMIT, "max_shift": HANG_TREE_SHIFT_LIMIT}
        else:
            topple = dict(env_cfg.terminations.tree_toppled.params)
            env_cfg.terminations.tree_toppled.params = {"max_tilt": 100.0, "max_shift": 100.0}
        env_cfg.scene.arm_tree_contact = NewtonContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/follower_left_.*",
            filter_shape_prim_expr=["{ENV_REGEX_NS}/MugTree/collisions_.*/.*"],
        )
        env_cfg.scene.object_table_contact = NewtonContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Object", filter_shape_prim_expr=["{ENV_REGEX_NS}/TableGuard.*"]
        )
        report["bank_params"] = {
            k: v for k, v in ev.reset_arm_grasp_bank.params.items() if k not in ("asset_cfg", "object_cfg")
        }
        report["topple_thresholds"] = topple
        report["tree_mass_scale"] = tuple(TREE_MASS_SCALE)

        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        robot, obj, tree = u.scene["robot"], u.scene["object"], u.scene["tree"]
        origins = u.scene.env_origins
        am = u.action_manager
        arm_term, grip_term = am.get_term("arm_action"), am.get_term("gripper_action")
        n_arm = arm_term.action_dim
        arm_names, grip_names = list(arm_term._joint_names), list(grip_term._joint_names)
        assert arm_names == ARM, arm_names
        assert list(am.active_terms)[:2] == ["arm_action", "gripper_action"], am.active_terms
        arm_ids = robot.find_joints(arm_names, preserve_order=True)[0]
        grip_ids = robot.find_joints(grip_names, preserve_order=True)[0]
        link6 = robot.find_bodies("follower_left_link_6")[0][0]
        tcp_off = torch.tensor(EE_TCP_OFFSET, device=dev, dtype=torch.float32).expand(n, 3)
        hung_cfg = u.reward_manager.get_term_cfg("hung")
        hung_term, hung_params = hung_cfg.func, hung_cfg.params
        gate = {"branch_base_env": GOAL_BRANCH_BASE_ENV, "branch_axis_env": GOAL_BRANCH_AXIS_ENV}
        step_dt = float(u.step_dt)
        term_names = list(u.termination_manager.active_terms)
        report["step_dt"] = step_dt
        report["reset_events"] = list(u.event_manager.active_terms["reset"])
        report["terminations"] = term_names
        report["limiter"] = {
            k: float(getattr(arm_term.cfg, k)) for k in ("cmd_vel_cap", "cmd_acc_cap", "cmd_lead", "relative_step")
        }
        report["goal_time_periods"] = list(arm_term.cfg.goal_time_periods)
        report["gripper_binary"] = bool(grip_term.cfg.binary)
        print(f"[carry] reset events {report['reset_events']}; terminations {term_names}", flush=True)
        print(
            f"[carry] limiter {report['limiter']}, binary gripper {report['gripper_binary']}, bank {report['bank_params']}",
            flush=True,
        )

        def tcp_pose():
            p6 = robot.data.body_pos_w.torch[:, link6] - origins
            q6 = robot.data.body_quat_w.torch[:, link6]
            return p6 + quat_apply(q6, tcp_off), q6

        def mug_pose():
            return obj.data.root_pos_w.torch - origins, obj.data.root_quat_w.torch

        def tree_shift():
            p = tree.data.root_pos_w.torch - origins
            return torch.linalg.vector_norm(p[:, :2] - torch.tensor(TREE_POS[:2], device=dev), dim=-1)

        def force_max(name):
            return _pad_force_mags(u, name).max(dim=1).values

        def quat_angle(qa, qb):
            return 2.0 * torch.acos((qa * qb).sum(dim=-1).abs().clamp(max=1.0))

        def quat_mean(q):
            sign = torch.sign((q * q[0:1]).sum(dim=-1, keepdim=True))
            m = (q * sign).mean(dim=0)
            return m / torch.linalg.vector_norm(m)

        def ramp(tau: float) -> float:
            """Path parameter of a rest-to-rest move at normalized time ``tau``: constant acceleration, constant
            speed, constant deceleration."""
            r = args_cli.ramp
            tau = min(max(tau, 0.0), 1.0)
            if tau < r:
                return tau * tau / (2 * r * (1 - r))
            if tau > 1 - r:
                return 1 - (1 - tau) ** 2 / (2 * r * (1 - r))
            return (tau - r / 2) / (1 - r)

        with torch.inference_mode():
            env.reset()
            # ------------------------------------------------------------ the URDF chain at the simulated robot's root
            import pinocchio as pin

            model = pin.buildModelFromUrdf(args_cli.urdf)
            pdata = model.createData()
            q_idx = [model.idx_qs[model.getJointId(nm)] for nm in ARM]
            f6 = model.getFrameId("follower_left_link_6")
            root_p = (robot.data.root_pos_w.torch[0] - origins[0]).cpu().numpy().astype(np.float64)
            root_R = Rot.from_quat(robot.data.root_quat_w.torch[0].cpu().numpy().astype(np.float64))
            tcp_off_np = np.array(EE_TCP_OFFSET, dtype=np.float64)
            soft = robot.data.soft_joint_pos_limits.torch[0, arm_ids].cpu().numpy()
            clip = np.array([ARM_JOINT_CLIP[nm] for nm in ARM])
            q_lo, q_hi = np.maximum(soft[:, 0], clip[:, 0]), np.minimum(soft[:, 1], clip[:, 1])

            def ufk(q):
                qq = pin.neutral(model)
                qq[q_idx] = q
                pin.forwardKinematics(model, pdata, qq)
                pin.updateFramePlacements(model, pdata)
                M = pdata.oMf[f6]
                R6 = root_R * Rot.from_matrix(M.rotation)
                return root_p + root_R.apply(M.translation) + R6.apply(tcp_off_np), R6

            def uik(p_t, R_t, q0, iters=200):
                """Pose IK of the TCP inside the commandable joint range (damped least squares)."""
                q = q0.copy()
                for _ in range(iters):
                    p, Rc = ufk(q)
                    e = np.concatenate([p_t - p, (R_t * Rc.inv()).as_rotvec()])
                    if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-5:
                        break
                    J = np.zeros((6, 6))
                    for j in range(6):
                        dq = np.zeros(6)
                        dq[j] = 1e-5
                        p1, R1 = ufk(q + dq)
                        p2, R2 = ufk(q - dq)
                        J[:3, j] = (p1 - p2) / 2e-5
                        J[3:, j] = (R1 * R2.inv()).as_rotvec() / 2e-5
                    q = np.clip(
                        q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e), -0.2, 0.2), q_lo, q_hi
                    )
                p, Rc = ufk(q)
                return q, float(np.linalg.norm(p_t - p)), float((R_t * Rc.inv()).magnitude())

            def shoulder_ik(point_tcp, target, q_wrist, q0, iters=100):
                """Shoulder joints that put a point fixed in the TCP frame at ``target``, the wrist joints given."""
                q = np.concatenate([q0[:3], q_wrist])

                def at(qq):
                    p, Rc = ufk(qq)
                    return p + Rc.apply(point_tcp)

                for _ in range(iters):
                    e = target - at(q)
                    if np.linalg.norm(e) < 1e-7:
                        break
                    J = np.zeros((3, 3))
                    for j in range(3):
                        dq = np.zeros(6)
                        dq[j] = 1e-5
                        J[:, j] = (at(q + dq) - at(q - dq)) / 2e-5
                    q[:3] = np.clip(
                        q[:3] + np.clip(np.linalg.solve(J.T @ J + 1e-10 * np.eye(3), J.T @ e), -0.2, 0.2),
                        q_lo[:3],
                        q_hi[:3],
                    )
                return q, float(np.linalg.norm(target - at(q)))

            q_pre_all = arm_term._offset.clone()
            q_pre = q_pre_all[0].cpu().numpy().astype(np.float64)
            p_t, q_t = tcp_pose()
            p_u, R_u = ufk(robot.data.joint_pos.torch[0, arm_ids].cpu().numpy().astype(np.float64))
            report["urdf_check"] = {
                "pregrasp_arm": q_pre.tolist(),
                "pregrasp_spread_rad": float((q_pre_all - q_pre_all[0:1]).abs().max()),
                "tcp_pos_err_m": float(np.linalg.norm(p_u - p_t[0].cpu().numpy())),
                "tcp_rot_err_rad": float(
                    (R_u * Rot.from_quat(q_t[0].cpu().numpy().astype(np.float64)).inv()).magnitude()
                ),
            }
            print(f"[carry] URDF chain vs simulator at the pre-grasp: {report['urdf_check']}", flush=True)

            plan: dict = {}

            def build_plan(rel_p, rel_q):
                """Joint knots of the raise and of both carries, from the pre-grasp and the median seated grasp."""
                p0, R0 = ufk(q_pre)
                q_low, e1, r1 = uik(p0 + np.array([0.0, 0.0, args_cli.raise_low_m]), R0, q_pre)
                q_up, e2, r2 = uik(p0 + np.array([0.0, 0.0, args_cli.raise_m]), R0, q_low)
                T_p = rel_p.cpu().numpy().astype(np.float64)
                R_T = Rot.from_quat(rel_q.cpu().numpy().astype(np.float64))
                centre_tcp = T_p + R_T.apply([0.0, 0.0, 0.5 * MUG_HEIGHT])

                def centre(q):
                    p, Rc = ufk(q)
                    return p + Rc.apply(centre_tcp)

                c0, c1 = centre(q_up), centre(L[5])
                via, qk, res = [], q_up.copy(), 0.0
                for a in np.linspace(0.0, 1.0, args_cli.carry_segments + 1):
                    qk, e = shoulder_ik(centre_tcp, c0 + a * (c1 - c0), q_up[3:] + a * (L[5][3:] - q_up[3:]), qk)
                    res = max(res, e)
                    via.append(qk.copy())
                via[-1] = L[5].copy()
                plan.update(
                    {
                        "q_pre": q_pre,
                        "q_low": q_low,
                        "q_up": q_up,
                        "straight": [q_up, L[5]],
                        "via": via,
                        "raise_ik_err": [e1, r1, e2, r2],
                        "via_ik_err_m": res,
                        "grasp_mug_in_tcp": np.concatenate([T_p, R_T.as_quat()]),
                        "mug_centre_raised_env": c0,
                        "mug_centre_level5_env": c1,
                    }
                )
                print(
                    f"[carry] plan: raise IK residual {e1 * 1000:.3f} mm/{r1:.5f} rad, {e2 * 1000:.3f} mm/{r2:.5f} rad; via IK residual"
                    f" {res * 1000:.4f} mm; mug centre raised {np.round(c0, 3)} -> level 5 {np.round(c1, 3)}",
                    flush=True,
                )
                for nm in ("q_pre", "q_low", "q_up"):
                    print(f"[carry]   {nm} {np.round(plan[nm], 4).tolist()}", flush=True)
                for i, q in enumerate(via):
                    print(f"[carry]   via knot {i} {np.round(q, 4).tolist()}", flush=True)

            def segments(carry: str, release: str) -> list[dict]:
                """The pass as rest-to-rest moves between joint knots and dwells at them. ``tol`` is the tracking error
                [rad] up to which a world's clock runs at full rate (see run_pass)."""
                move, dwell = args_cli.gate_move, args_cli.gate_dwell
                segs = [
                    {"name": "close", "knots": [plan["q_pre"]], "s": args_cli.close_s, "grip": -1.0, "tol": dwell},
                    {
                        "name": "raise_low",
                        "knots": [plan["q_pre"], plan["q_low"]],
                        "s": args_cli.raise_low_s / args_cli.speed,
                        "grip": -1.0,
                        "tol": move,
                    },
                    {"name": "dwell_low", "knots": [plan["q_low"]], "s": args_cli.dwell_s, "grip": -1.0, "tol": dwell},
                    {
                        "name": "raise",
                        "knots": [plan["q_low"], plan["q_up"]],
                        "s": args_cli.raise_s / args_cli.speed,
                        "grip": -1.0,
                        "tol": move,
                    },
                    {
                        "name": "dwell_raised",
                        "knots": [plan["q_up"]],
                        "s": args_cli.dwell_s,
                        "grip": -1.0,
                        "tol": dwell,
                    },
                    {
                        "name": "carry",
                        "knots": plan[carry],
                        "s": args_cli.carry_s / args_cli.speed,
                        "grip": -1.0,
                        "tol": move,
                    },
                    {"name": "dwell_L5", "knots": [L[5]], "s": args_cli.dwell_s, "grip": -1.0, "tol": dwell},
                ]
                end = args_cli.ladder_end
                for i, lv in enumerate((4, 3, 2, 1, 0)):
                    if lv < end:
                        break
                    segs.append(
                        {
                            "name": f"to_L{lv}",
                            "knots": [L[lv + 1], L[lv]],
                            "s": args_cli.ladder_s[i] / args_cli.speed,
                            "grip": -1.0,
                            "tol": move,
                        }
                    )
                segs.append(
                    {"name": f"settle_L{end}", "knots": [L[end]], "s": args_cli.settle_s, "grip": -1.0, "tol": dwell}
                )
                sweep = np.array([args_cli.sweep_rad, 0.0, 0.0, 0.0, 0.0, 0.0])
                retreat = {
                    "still": [],
                    "ladder": [L[end + 1], L[end + 2], L[end + 3]],
                    "sweep": [np.clip(L[end] + sweep, q_lo, q_hi)],
                    "diag": [np.clip(L[end + 1] + sweep / 3, q_lo, q_hi), np.clip(L[end + 2] + sweep, q_lo, q_hi)],
                }[release]
                segs.append({"name": "open", "knots": [L[end]], "s": args_cli.open_wait_s, "grip": 1.0, "tol": dwell})
                prev = L[end]
                for i, q in enumerate(retreat):
                    segs.append(
                        {
                            "name": f"retreat_{i + 1}",
                            "knots": [prev, q],
                            "s": args_cli.retreat_s / args_cli.speed,
                            "grip": 1.0,
                            "tol": move,
                        }
                    )
                    prev = q
                segs.append({"name": "hold_open", "knots": [prev], "s": args_cli.release_s, "grip": 1.0, "tol": dwell})
                for seg in segs:
                    seg["steps"] = max(int(round(seg["s"] / step_dt)), 1)
                return segs

            def schedule(segs: list[dict]):
                """Joint target, gripper command, segment index and clock tolerance per nominal step."""
                Q, G, I, TOL = [], [], [], []
                for i, seg in enumerate(segs):
                    knots = seg["knots"]
                    for k in range(seg["steps"]):
                        if len(knots) == 1:
                            q = knots[0]
                        else:
                            x = ramp((k + 1) / seg["steps"]) * (len(knots) - 1)
                            j = min(int(x), len(knots) - 2)
                            q = knots[j] + (x - j) * (knots[j + 1] - knots[j])
                        Q.append(q)
                        G.append(seg["grip"])
                        I.append(i)
                        TOL.append(seg["tol"])
                as_t = lambda x, dt=torch.float32: torch.tensor(np.array(x), dtype=dt, device=dev)  # noqa: E731
                return as_t(Q), as_t(G), as_t(I, torch.long), as_t(TOL)

            keys_f = (
                "fl",
                "fr",
                "tilt",
                "shift",
                "arm_tree",
                "mug_tree",
                "mug_table",
                "arm_table",
                "arm_body",
                "pad_any",
                "mug_speed",
            )
            keys_b = ("clamp", "thr", "done", "released", "calm", "on_tree", "upright", "latched")

            def run_pass(carry: str, release: str, tag: str) -> dict:
                """One pass. Every world follows the same schedule on its own clock: the clock advances one nominal
                step per control step while the arm is within the segment's tolerance of the scheduled target and
                slows to a stop at twice that error, so a world whose limiter moves the joints slower than the
                schedule stays on the scheduled path and takes longer."""
                env.reset()
                segs = segments(carry, release)
                Q, G, I, TOL = schedule(segs)
                K = Q.shape[0]
                i_open = next(i for i, seg in enumerate(segs) if seg["name"] == "open")
                i_carry = next(i for i, seg in enumerate(segs) if seg["name"] == "carry")
                rel_steps = int(round(args_cli.release_s / step_dt))
                rec: dict = {
                    k: []
                    for k in (
                        "q",
                        "qd",
                        "qg",
                        "qdes",
                        "cmd",
                        "mug",
                        "tcp",
                        "rel",
                        "seg",
                        "clock",
                        *keys_f,
                        *keys_b,
                        "term",
                    )
                }
                dead = torch.zeros(n, dtype=torch.bool, device=dev)
                act = torch.zeros(n, am.total_action_dim, device=dev)
                offset, scale = arm_term._offset.clone(), arm_term._scale
                clock = torch.zeros(n, device=dev)
                since_open = torch.zeros(n, dtype=torch.long, device=dev)
                for t in range(int(round(args_cli.max_pass_s / step_dt))):
                    k0 = clock.floor().long().clamp(max=K - 1)
                    k1 = (k0 + 1).clamp(max=K - 1)
                    w = (clock - k0).clamp(0.0, 1.0).unsqueeze(1)
                    q_des = Q[k0] * (1.0 - w) + Q[k1] * w
                    seg_now = I[k0]
                    act[:, :n_arm] = (q_des - offset) / scale
                    act[:, n_arm:] = G[k0].unsqueeze(1)
                    act[dead] = 0.0
                    _, _, term, trunc, _ = env.step(act)
                    done = (term | trunc).bool()
                    dead.logical_or_(done)
                    p_t, q_t = tcp_pose()
                    p_m, q_m = mug_pose()
                    rel_p, rel_q = subtract_frame_transforms(p_t, q_t, p_m, q_m)
                    qj = robot.data.joint_pos.torch
                    fl, fr = _pad_force_mags(u, "pad_left_contact")[:, 0], _pad_force_mags(u, "pad_right_contact")[:, 0]
                    thr = branch_through_handle(u, **gate)
                    tilt = tree_tilt(u)
                    released = (_pad_force_mags(u, hung_params["sensor_name"]) < hung_params["threshold"]).all(dim=1)
                    speed = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1)
                    on_tree = (_pad_force_mags(u, hung_params["tree_sensor_name"]) > hung_params["threshold"]).any(
                        dim=1
                    )
                    vals = {
                        "q": qj[:, arm_ids],
                        "qd": robot.data.joint_vel.torch[:, arm_ids],
                        "qg": qj[:, grip_ids],
                        "qdes": q_des,
                        "cmd": arm_term._cmd,
                        "mug": torch.cat([p_m, q_m], dim=-1),
                        "tcp": torch.cat([p_t, q_t], dim=-1),
                        "rel": torch.cat([rel_p, rel_q], dim=-1),
                        "seg": seg_now,
                        "clock": clock,
                        "fl": fl,
                        "fr": fr,
                        "tilt": tilt,
                        "shift": tree_shift(),
                        "arm_tree": force_max("arm_tree_contact"),
                        "mug_tree": force_max("object_tree_contact"),
                        "mug_table": force_max("object_table_contact"),
                        "arm_table": force_max("arm_table_contact"),
                        "arm_body": force_max("arm_body_contact"),
                        "pad_any": force_max(hung_params["sensor_name"]),
                        "mug_speed": speed,
                        "clamp": clamp_grasp(u, 0.01),
                        "thr": thr,
                        "done": done,
                        "released": released,
                        "calm": speed < hung_params["max_speed"],
                        "on_tree": on_tree,
                        "upright": tilt < hung_params["max_tree_tilt"],
                        "latched": hung_term._succeeded,
                        "term": torch.stack([u.termination_manager.get_term(nm) for nm in term_names], dim=1),
                    }
                    for key, val in vals.items():
                        rec[key].append(val.clone())
                    err = (q_des - qj[:, arm_ids]).abs().max(dim=1).values
                    tol = TOL[k0]
                    clock = (clock + ((2.0 * tol - err) / tol).clamp(0.0, 1.0)).clamp(max=float(K - 1))
                    since_open += (seg_now >= i_open).long()
                    if (t + 1) % 30 == 0:
                        hist = torch.bincount(seg_now, minlength=len(segs)).tolist()
                        where = " ".join(f"{segs[i]['name']}:{c}" for i, c in enumerate(hist) if c)
                        print(
                            f"[{tag} {(t + 1) * step_dt:5.1f}s] {where} | clamp {int(vals['clamp'].sum())} thr {int(thr.sum())} tilt max {float(tilt.max()):.3f}"
                            f" shift max {float(vals['shift'].max()) * 1000:.1f} mm mugT {float(vals['mug_tree'].max()):.1f} armT {float(vals['arm_tree'].max()):.1f}"
                            f" err max {float(err.max()):.3f} latched {int(hung_term._succeeded.sum())} dead {int(dead.sum())}",
                            flush=True,
                        )
                    if bool(((since_open >= rel_steps) | dead).all()):
                        break

                S = {k: torch.stack(v, dim=0).cpu().numpy() for k, v in rec.items()}
                T = S["q"].shape[0]
                seg = S["seg"]
                reached = np.stack([(seg >= i).any(axis=0) for i in range(len(segs))])  # [segment, world]
                first = np.stack([np.where(reached[i], (seg >= i).argmax(axis=0), T) for i in range(len(segs))])
                last = np.concatenate([first[1:] - 1, np.full((1, n), T - 1)], axis=0)  # last step of each segment
                finished = np.concatenate([reached[1:], (S["clock"][-1] >= K - 1)[None]], axis=0)
                t_open = first[i_open]
                opened = reached[i_open]
                # the grasp reference: each world's mug pose in the hand at the end of the close
                ref = S["rel"][last[0], np.arange(n)]
                drift_p = np.linalg.norm(S["rel"][:, :, :3] - ref[None, :, :3], axis=-1)
                drift_q = 2.0 * np.arccos(np.abs((S["rel"][:, :, 3:] * ref[None, :, 3:]).sum(-1)).clip(max=1.0))
                toppled = (S["tilt"] > topple["max_tilt"]) | (S["shift"] > topple["max_shift"])
                died = np.cumsum(S["done"], axis=0) > 0
                bad_tree = np.cumsum(toppled, axis=0) > 0
                held_t = S["clamp"] & (drift_p < args_cli.max_drift)
                gap_tree, gap_which, gap_table = proxy_gaps(S["mug"])
                S.update(
                    {
                        "drift_p": drift_p,
                        "drift_q": drift_q,
                        "first": first,
                        "last": last,
                        "gap_tree": gap_tree,
                        "gap_table": gap_table,
                    }
                )
                ar = np.arange(n)

                def at_end(x, i, mask):
                    return x[np.minimum(last[i], T - 1), ar][mask]

                def stat(x, scale=1.0, digits=3):
                    return (
                        None
                        if x.size == 0
                        else [round(float(v) * scale, digits) for v in (np.median(x), x.min(), x.max())]
                    )

                rows, lost_at = [], [None] * n
                for i, sg in enumerate(segs):
                    fin = finished[i]
                    in_seg = seg == i
                    alive = fin & ~died[np.minimum(last[i], T - 1), ar] & ~bad_tree[np.minimum(last[i], T - 1), ar]
                    held = (
                        np.array(
                            [
                                fin[e] and held_t[max(last[i, e] - 2, first[i, e]) : last[i, e] + 1, e].all()
                                for e in range(n)
                            ]
                        )
                        & alive
                    )
                    pre = i < i_open
                    if pre:
                        for e in range(n):
                            if lost_at[e] is None and not held[e]:
                                end = min(last[i, e], T - 1)
                                why = (
                                    "terminated"
                                    if died[end, e]
                                    else "tree"
                                    if bad_tree[end, e]
                                    else "not reached in time"
                                    if not fin[e]
                                    else "not held"
                                )
                                lost_at[e] = (sg["name"], why)

                    def peak(x):
                        return np.where(in_seg, x, 0.0).max(axis=0)

                    dur = (last[i] - first[i] + 1)[fin] * step_dt
                    low_tree = np.where(in_seg, gap_tree, np.inf)
                    nearest = gap_which[low_tree.argmin(axis=0), ar][in_seg.any(axis=0)]
                    low_tree, low_table = (
                        low_tree.min(axis=0)[in_seg.any(axis=0)],
                        np.where(in_seg, gap_table, np.inf).min(axis=0)[in_seg.any(axis=0)],
                    )
                    out = {
                        "phase": sg["name"],
                        "nominal_s": round(sg["steps"] * step_dt, 3),
                        "duration_s_med_min_max": stat(dur, digits=2),
                        "end_s_med_min_max": stat((last[i][fin] + 1) * step_dt, digits=2),
                        "finished": int(fin.sum()),
                        "held_end": int(held.sum()) if pre else None,
                        "clamp_end": int(at_end(S["clamp"], i, fin).sum()),
                        "threaded_end": int(at_end(S["thr"], i, fin).sum()),
                        "terminated_in_phase": int((in_seg & S["done"]).any(axis=0).sum()),
                        "toppled_in_phase": int((in_seg & toppled).any(axis=0).sum()),
                        "slip_mm_med_min_max": stat(at_end(drift_p, i, alive), 1000, 2) if pre else None,
                        "slip_rad_med_min_max": stat(at_end(drift_q, i, alive), digits=4) if pre else None,
                        "pad_force_min_end_N": round(
                            float(np.minimum(at_end(S["fl"], i, fin), at_end(S["fr"], i, fin)).min()), 2
                        )
                        if fin.any()
                        else None,
                        "tree_tilt_max_rad": round(float(peak(S["tilt"]).max()), 4),
                        "tree_shift_max_mm": round(float(peak(S["shift"]).max()) * 1000, 2),
                        "mug_tree_force_max_N": round(float(peak(S["mug_tree"]).max()), 2),
                        "mug_tree_touch_worlds": int((peak(S["mug_tree"]) > 0.01).sum()),
                        "arm_tree_force_max_N": round(float(peak(S["arm_tree"]).max()), 2),
                        "arm_tree_touch_worlds": int((peak(S["arm_tree"]) > 0.01).sum()),
                        "mug_tree_gap_proxy_mm_med_min_max": stat(low_tree, 1000, 1) if pre else None,
                        "mug_tree_gap_proxy_nearest": sorted({cylinders[c][0] for c in nearest}) if pre else None,
                        "mug_table_gap_proxy_mm_med_min_max": stat(low_table, 1000, 1) if pre else None,
                        "mug_table_force_max_N": round(float(peak(S["mug_table"]).max()), 2),
                        "mug_table_touch_worlds_end": int((at_end(S["mug_table"], i, fin) > 0.01).sum()),
                        "arm_table_force_max_N": round(float(peak(S["arm_table"]).max()), 2),
                        "arm_links_on_mug_force_max_N": round(float(peak(S["arm_body"]).max()), 2),
                        "track_err_end_max_rad": round(
                            float(np.abs(S["q"] - S["qdes"]).max(axis=-1)[np.minimum(last[i], T - 1), ar][fin].max()), 4
                        )
                        if fin.any()
                        else None,
                    }
                    rows.append(out)
                    print(f"[{tag}] {out}", flush=True)

                # joint speed the limiter settles at: the carry's wrist roll, while the schedule is ahead of the arm
                # the carry's reference joint is the one that travels furthest in it (the wrist roll when the mug is
                # rolled over on the way, another wrist joint when it is not)
                j_ref = int(np.argmax(np.abs(L[5] - plan["q_up"])))
                roll = np.diff(S["q"][:, :, j_ref], axis=0) / step_dt
                ahead = (seg[1:] == i_carry) & (
                    np.abs(S["qdes"][1:, :, j_ref] - S["q"][1:, :, j_ref]) > 0.5 * args_cli.gate_move
                )
                v_eq = np.array(
                    [np.median(roll[ahead[:, e], e]) if ahead[:, e].sum() > 15 else np.nan for e in range(n)]
                )
                ratio = np.array(
                    [
                        np.median(S["qd"][1:, e, j_ref][ahead[:, e]] / roll[ahead[:, e], e])
                        if ahead[:, e].sum() > 15
                        else np.nan
                        for e in range(n)
                    ]
                )

                latch_step = np.where(S["latched"].any(axis=0), S["latched"].argmax(axis=0), -1)
                in_time = opened & (latch_step >= 0) & (latch_step - t_open < rel_steps) & ~died[-1]
                worlds = []
                for e in range(n):
                    a = min(t_open[e], T - 1)
                    b = min(a + rel_steps, T)
                    worlds.append(
                        {
                            "env": e,
                            "lost": lost_at[e],
                            "latched": bool(in_time[e]),
                            "latched_after_open_s": round(float(latch_step[e] - t_open[e] + 1) * step_dt, 3)
                            if in_time[e]
                            else None,
                            "close_to_open_s": round(float(t_open[e]) * step_dt, 3) if opened[e] else None,
                            "end": {k: bool(S[k][b - 1, e]) for k in ("released", "calm", "on_tree", "upright", "thr")},
                            "share_after_open": {
                                k: round(float(S[k][a:b, e].mean()), 3)
                                for k in ("released", "calm", "on_tree", "upright", "thr")
                            },
                            "pad_force_end_N": round(float(S["pad_any"][b - 1, e]), 3),
                            "slip_mm_at_open": round(float(drift_p[a - 1, e]) * 1000, 2),
                            "slip_rad_at_open": round(float(drift_q[a - 1, e]), 4),
                            "threaded_at_open": bool(S["thr"][a - 1, e]),
                            "tree_tilt_max_rad": round(float(S["tilt"][:b, e].max()), 4),
                            "tree_shift_max_mm": round(float(S["shift"][:b, e].max()) * 1000, 2),
                            "wrist_roll_speed_rad_s": None if np.isnan(v_eq[e]) else round(float(v_eq[e]), 3),
                            "terminated": [term_names[j] for j in range(len(term_names)) if S["term"][:, e, j].any()],
                        }
                    )
                ok_open = np.array([w["lost"] is None for w in worlds])
                t_o = t_open[opened] * step_dt
                summary = {
                    "carry": carry,
                    "release": release,
                    "worlds": n,
                    "held_to_level0": int(ok_open.sum()),
                    "threaded_at_open": int(sum(w["threaded_at_open"] and w["lost"] is None for w in worlds)),
                    "hung_latched": int(in_time.sum()),
                    "latched_after_open_s_med_min_max": stat(
                        np.array([w["latched_after_open_s"] for w in worlds if w["latched"]])
                    ),
                    "lost_by_phase": {},
                    "close_to_open_s_med_min_max": stat(t_o, digits=2),
                    "close_to_open_s_sorted": np.round(np.sort(t_o), 2).tolist(),
                    "wrist_roll_speed_rad_s_med_min_max": stat(v_eq[~np.isnan(v_eq)]),
                    "velocity_reading_over_period_mean_med_min_max": stat(ratio[~np.isnan(ratio)]),
                    "pass_s": round(T * step_dt, 3),
                    "terminations": {nm: int(S["term"][:, :, j].any(axis=0).sum()) for j, nm in enumerate(term_names)},
                    "tree_toppled_worlds": int(toppled.any(axis=0).sum()),
                }
                for w in worlds:
                    if w["lost"] is not None:
                        key = f"{w['lost'][0]}: {w['lost'][1]}"
                        summary["lost_by_phase"][key] = summary["lost_by_phase"].get(key, 0) + 1
                print(f"[{tag}] SUMMARY {summary}", flush=True)
                for w in worlds:
                    if not w["latched"]:
                        print(f"[{tag}] not latched: {w}", flush=True)
                # states along the path, per world: step index of each
                marks = {"clamped_table": last[0], "raise_low": last[2], "raised": last[4]}
                q5a, q5b = float(plan["q_up"][j_ref]), float(L[5][j_ref])
                frac = (S["q"][:, :, j_ref] - q5a) / (q5b - q5a)
                for f in CARRY_MARKS:
                    hit = (seg >= i_carry) & (frac >= f)
                    marks[f"carry_{f}"] = np.where(hit.any(axis=0), hit.argmax(axis=0), -1)
                return {
                    "summary": summary,
                    "phases": rows,
                    "worlds": worlds,
                    "marks": marks,
                    "S": S,
                    "segments": [
                        {k: (np.round(v, 4).tolist() if k == "knots" else v) for k, v in sg.items()} for sg in segs
                    ],
                }

            # the seated grasp, for the via carry's knots: one close at the pre-grasp
            act0 = torch.zeros(n, am.total_action_dim, device=dev)
            act0[:, n_arm:] = -1.0
            for _ in range(int(round(args_cli.close_s / step_dt))):
                env.step(act0)
            good = clamp_grasp(u, 0.01)
            if not bool(good.any()):
                raise RuntimeError("the scripted close clamped the mug in no world")
            rel_p, rel_q = subtract_frame_transforms(*tcp_pose(), *mug_pose())
            build_plan(rel_p[good].median(dim=0).values, quat_mean(rel_q[good]))

            results = []
            for i, (carry, release) in enumerate(passes):
                results.append(run_pass(carry, release, f"pass{i} {carry}:{release}"))

            report["plan"] = {
                k: (np.asarray(v).tolist() if not isinstance(v, (float, int)) else v) for k, v in plan.items()
            }
            report["level_arm_poses"] = {str(k): v.tolist() for k, v in L.items()}
            report["passes"] = [{k: r[k] for k in ("summary", "phases", "worlds", "segments")} for r in results]

            # ---------------------------------------------------------------- recorded states along the path
            best = args_cli.record_pass
            if best < 0:
                best = max(range(len(results)), key=lambda i: results[i]["summary"]["hung_latched"])
            R = results[best]
            order = [*(f"carry_{f}" for f in reversed(CARRY_MARKS)), "raised", "raise_low", "clamped_table"]
            ok = [w["env"] for w in R["worlds"] if w["latched"] and w["lost"] is None and not w["terminated"]]
            if ok:
                S = R["S"]
                feat = np.stack([S["mug"][R["marks"][m], np.arange(n), :3] for m in order], axis=1).reshape(n, -1)
                med = np.median(feat[ok], axis=0)
                e_rep = ok[int(np.argmin(np.linalg.norm(feat[ok] - med, axis=1)))]
                th = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
                rim = np.array(
                    [[MUG_RADIUS * np.cos(t), MUG_RADIUS * np.sin(t), z] for z in (0.0, MUG_HEIGHT) for t in th]
                )
                new, rec_info = [], []
                next_level = max(ladder_levels) + 1
                for j, m in enumerate(order):
                    t = int(R["marks"][m][e_rep])
                    pose = {nm: float(S["q"][t, e_rep, i]) for i, nm in enumerate(arm_names)}
                    pose.update({nm: float(S["qg"][t, e_rep, i]) for i, nm in enumerate(grip_names)})
                    mug = S["mug"][t, e_rep].astype(np.float64)
                    low = float((mug[:3] + Rot.from_quat(mug[3:]).apply(rim))[:, 2].min() - TABLE_TOP_Z)
                    spread = np.linalg.norm(feat[ok].reshape(len(ok), len(order), 3)[:, j] - mug[:3], axis=1)
                    new.append({"level": next_level + j, "pose": pose, "object_pose": mug.tolist()})
                    rec_info.append(
                        {
                            "level": next_level + j,
                            "state": m,
                            "t_s": round((t + 1) * step_dt, 3),
                            "world": e_rep,
                            "arm": [round(pose[nm], 4) for nm in arm_names],
                            "carriages": [round(pose[nm], 5) for nm in grip_names],
                            "mug_pose_env": np.round(mug, 4).tolist(),
                            "mug_wall_lowest_above_table_m": round(low, 4),
                            "mug_table_force_N": round(float(S["mug_table"][t, e_rep]), 2),
                            "pad_force_N": [round(float(S["fl"][t, e_rep]), 2), round(float(S["fr"][t, e_rep]), 2)],
                            "arm_speed_max_rad_s": round(float(np.abs(S["qd"][t, e_rep]).max()), 3),
                            "mug_pos_spread_latched_worlds_m_med_max": [
                                round(float(np.median(spread)), 4),
                                round(float(spread.max()), 4),
                            ],
                        }
                    )
                    print(f"[carry] recorded {rec_info[-1]}", flush=True)
                report["recorded"] = {"pass": best, "world": e_rep, "latched_worlds": ok, "levels": rec_info}
                if args_cli.out_json:
                    with open(args_cli.out_json, "w") as f:
                        json.dump([st for st in starts if st["level"] <= 5] + new, f, indent=1)
                    print(
                        f"[carry] wrote levels 0-5 and {[st['level'] for st in new]} to {args_cli.out_json}", flush=True
                    )
            else:
                print("[carry] no level recorded: no world latched in the recording pass", flush=True)

            if args_cli.report:
                with open(args_cli.report, "w") as f:
                    json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
            if args_cli.npz:
                flat = {f"p{i}_{k}": v for i, r in enumerate(results) for k, v in r["S"].items()}
                for i, r in enumerate(results):
                    flat.update({f"p{i}_mark_{k}": v for k, v in r["marks"].items()})
                np.savez_compressed(args_cli.npz, **flat)
            for i, r in enumerate(results):
                print(f"[carry] pass {i}: {r['summary']}", flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
