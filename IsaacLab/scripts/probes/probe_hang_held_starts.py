# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Held-near-the-goal start states for the mug-on-tree hang's reverse curriculum (Florensa et al. 2017).

On the rig-standard hang with the tree at its nominal spot (the tree and mug placement events zeroed), the probe
measures, in order:

1. The settled hung pose: the mug written at the goal pose with the arm at home and left to settle on the free tree;
   the world closest to the median settled position is taken (a pose the physics actually produced).
2. The grasp transform: the mug root's pose in the TCP frame (link_6's orientation, origin EE_TCP_OFFSET along link_6
   x) after a scripted binary close at the deep pre-grasp and a shoulder raise that lifts the mug off the table, with
   the carriage positions of the clamp.
3. The vendor URDF's arm chain (pinocchio), placed at the simulated robot's root, against the simulator's TCP pose at
   the pre-grasp: the kinematic model of the searches below.
4. The ladder that keeps the settled hung orientation: mug poses backed off from the settled hung pose along the goal
   branch axis away from the trunk until the handle loop is past the branch tip by a margin, then up and out toward
   the arm. Per level, multi-start IK of the TCP pose (the level's mug pose composed with the inverse grasp
   transform), with the grasp as measured and rolled 180 degrees about the TCP axis, and at level 0 with the pinch
   rotated around the rim; the smallest position and orientation residuals are reported.
5. Reachable threaded held poses: arm configurations whose held mug (TCP pose composed with the grasp transform) has
   the goal branch axis through the handle opening with margin, ranked by how face-on the branch meets the loop,
   filtered by a clearance proxy (the mug and the arm links against TRI's collision cylinders of the tree). Each
   candidate is refined against the simulator's own kinematics (damped least squares, the simulator as the oracle,
   central differences across parallel worlds, the tree and mug parked out of reach) and verified physically in
   parallel: arm, carriages and mug teleported (the action terms' offsets and firmware plans synced to the pose),
   binary close, arm commanded to hold; then the gripper opens with the arm still and the hung test of
   standard_hang.hung_released is read (its own latch, the time it latched, and each of its conditions). The
   candidates that pass are run again replicated across worlds; the one passing in most worlds, then latching
   soonest, is level 0.
6. The ladder from that level-0 pose, its held orientation kept within ``--ladder_rot_tol``: backed off along the
   branch axis and then up and out as in 4; IK on the URDF chain warm-started level to level, refined in the simulator; each
   level verified as in 5 (the clamp gate and per-pad forces, the mug's drift from the grasp transform, the
   threading, the tree's tilt and shift, the contact forces of the arm and of the mug on the tree, any world reset).
7. The end states of 6 re-verified through the task's own reset path (reset_arm_reverse_curriculum with a one-state
   ``trajectory``) in every world, one level per pass; the levels that pass in every world are written as
   [{"level", "pose" (arm and carriage joints), "object_pose" (env frame, x y z qx qy qz qw)}].

``--level0_q`` gives the level-0 arm joints instead of the search of step 5 (that pose is then verified in every
world and the ladder is built from it); ``--verify_json`` runs step 7 alone on a saved file; ``--worst_case`` sets the
randomization brackets that make the hold and the tree hardest (lowest mug friction, heaviest mug, lightest tree,
lowest tree friction).

    ./isaaclab.sh -p scripts/probes/probe_hang_held_starts.py --solver icf-adaptive physics=newton
    ./isaaclab.sh -p scripts/probes/probe_hang_held_starts.py --verify_json <starts.json> --worst_case --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-Play-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.06, 0.10, 0.15], help="[m] back-off")
parser.add_argument(
    "--clear_margin", type=float, default=0.02, help="[m] loop centre past the branch tip before the turn"
)
parser.add_argument("--settle_s", type=float, default=3.0)
parser.add_argument("--close_s", type=float, default=1.0, help="scripted close at the pre-grasp")
parser.add_argument("--raise_rad", type=float, default=0.25, help="shoulder raise after the close")
parser.add_argument("--hold_s", type=float, default=1.0, help="close and hold at each level")
parser.add_argument("--release_s", type=float, default=4.0, help="level 0: gripper open, arm still")
parser.add_argument(
    "--ladder_rot_tol", type=float, default=0.05, help="[rad] mug orientation residual accepted on the ladder"
)
parser.add_argument("--ik_iters", type=int, default=60, help="simulator-oracle refinement iterations")
parser.add_argument("--pos_tol", type=float, default=0.0005, help="[m]")
parser.add_argument("--rot_tol", type=float, default=0.005, help="[rad]")
parser.add_argument(
    "--max_drift", type=float, default=0.01, help="[m] mug drift from the grasp transform that still counts held"
)
parser.add_argument(
    "--search_seeds", type=int, default=25, help="random starts per (depth, weight) cell of the threaded search"
)
parser.add_argument(
    "--level0_q",
    type=float,
    nargs=6,
    default=None,
    help="arm joints of the level-0 held pose; skips the threaded search",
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
parser.add_argument(
    "--out_json", type=str, default="../runlogs/tree_2026-11-16/hang_held_starts.json"
)
parser.add_argument("--report", type=str, default="", help="full measurement record (JSON)")
parser.add_argument("--verify_json", type=str, default="", help="re-verify a saved start file only")
parser.add_argument("--worst_case", action="store_true")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

N_ENV = 13  # nominal + central differences of six arm joints
FD_EPS = 0.02  # [rad] simulator-oracle finite difference
MAX_TILT = 0.17  # [rad] the Std task's tree_toppled tilt
MAX_SHIFT = 0.05  # [m] the Std task's tree_toppled shift
ARM = [f"follower_left_joint_{i}" for i in range(6)]
ARM_LINKS = [f"follower_left_link_{i}" for i in (2, 3, 4, 5, 6)]
MUG_RADIUS = 0.04  # [m] wall, for the clearance proxy
MUG_HEIGHT = 0.097  # [m] rim
FINGER_LEN = 0.069  # [m] fingers past the TCP
LINK_RADIUS = 0.03  # [m] arm links, for the clearance proxy


def main() -> int:  # noqa: C901
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation as Rot

    from isaaclab.utils.math import combine_frame_transforms, quat_apply, subtract_frame_transforms

    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags, clamp_grasp
    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import EE_TCP_OFFSET
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import ARM_JOINT_CLIP
    from isaaclab_tasks.contrib.trossen_mug_tree.assets import TRI_COLLISION_CYLINDERS
    from isaaclab_tasks.contrib.trossen_mug_tree.mdp import (
        _HANDLE_X,
        _HANDLE_Z,
        branch_through_handle,
        tree_tilt,
    )
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg import (
        GOAL_BRANCH,
        GOAL_BRANCH_AXIS_ENV,
        GOAL_BRANCH_BASE_ENV,
        TREE_POS,
        TREE_YAW_DEG,
    )
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import TREE_MASS_SCALE
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    report: dict = {"task": args_cli.task, "solver": args_cli.solver, "worst_case": bool(args_cli.worst_case)}

    # ------------------------------------------------------------------ tree geometry (env frame, nominal tree)
    R_tree = Rot.from_euler("z", TREE_YAW_DEG, degrees=True)
    cylinders = {}
    for name, (cp, crpy, cr, cl) in TRI_COLLISION_CYLINDERS.items():
        c = np.array(TREE_POS) + R_tree.apply(cp)
        d = (R_tree * Rot.from_euler("xyz", crpy)).apply([0.0, 0.0, 1.0])
        cylinders[name] = (c - 0.5 * cl * d, c + 0.5 * cl * d, cr)
    goal_col = GOAL_BRANCH.replace("_base", "_col")
    b0 = np.array(GOAL_BRANCH_BASE_ENV)
    ax = np.array(GOAL_BRANCH_AXIS_ENV)
    s_tip = max((end - b0) @ ax for end in cylinders[goal_col][:2]) + cylinders[goal_col][2]
    ax_h = np.array([ax[0], ax[1], 0.0])
    u_out = ax_h / np.linalg.norm(ax_h) + np.array([0.0, 0.0, 1.0])
    u_out /= np.linalg.norm(u_out)

    def seg_dist(p0, p1, q0, q1, k=25):
        t = np.linspace(0.0, 1.0, k)[:, None]
        pts = p0 + t * (p1 - p0)
        d = q1 - q0
        s = np.clip(((pts - q0) @ d) / (d @ d), 0.0, 1.0)
        return float(np.linalg.norm(pts - (q0 + s[:, None] * d), axis=1).min())

    def pts_dist(pts, q0, q1):
        d = q1 - q0
        s = np.clip(((pts - q0) @ d) / (d @ d), 0.0, 1.0)
        return float(np.linalg.norm(pts - (q0 + s[:, None] * d), axis=1).min())

    th = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
    mug_pts_b = np.array(
        [[MUG_RADIUS * np.cos(t), MUG_RADIUS * np.sin(t), z] for z in np.linspace(0.0, MUG_HEIGHT, 8) for t in th]
        + [[r * np.cos(t), r * np.sin(t), 0.0] for r in (0.0, 0.02) for t in th]
    )

    def mug_clearance(pm, Rm):
        """Smallest gap of the mug to the tree's cylinders; the goal branch is measured to the mug's body only (it
        is meant to pass through the handle)."""
        pts = pm + Rm.apply(mug_pts_b)
        gaps = {}
        for name, (q0, q1, r) in cylinders.items():
            if name == goal_col:
                gaps[name] = seg_dist(q0, q1, pm, pm + Rm.apply([0.0, 0.0, MUG_HEIGHT])) - MUG_RADIUS - r
            else:
                gaps[name] = pts_dist(pts, q0, q1) - r
        return gaps

    def threading(pm, Rm):
        """The goal branch axis in the mug frame and its crossing of the handle plane (branch_through_handle's
        test): crossing point, branch parameter, axis in the mug frame."""
        qi = Rm.inv()
        p0 = qi.apply(b0 - pm)
        d = qi.apply(ax)
        dy = d[1] if abs(d[1]) > 1e-6 else 1e-6
        s = -p0[1] / dy
        return p0 + s * d, s, d

    def threaded_with_margin(c, s, mx=0.005, mz=0.006):
        return (
            _HANDLE_X[0] + mx < c[0] < _HANDLE_X[1] - mx
            and _HANDLE_Z[0] + mz < c[2] < _HANDLE_Z[1] - mz
            and 0.0 < s < s_tip
        )

    def ladder_offsets(s0):
        run = max(s_tip - s0 + args_cli.clear_margin, 0.0)
        return run, [D * ax if run >= D else run * ax + (D - run) * u_out for D in args_cli.levels]

    with launch_simulation(env_cfg, args_cli):
        n = N_ENV
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.episode_length_s = 600.0
        ev = env_cfg.events
        ev.reset_tree_pose.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        ev.reset_object_position.params["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "yaw")}
        ev.randomize_arm_start.params["position_range"] = (0.0, 0.0)
        ev.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        tree_mass = (0.8, 0.8) if args_cli.worst_case else tuple(TREE_MASS_SCALE)
        ev.tree_mass.params["start_range"] = tree_mass
        ev.tree_mass.params["end_range"] = tree_mass
        if args_cli.worst_case:
            for key in ("static_friction_range", "dynamic_friction_range"):
                ev.mug_material.params[key] = (0.15, 0.15)
                ev.tree_material.params[key] = (0.3, 0.3)
            ev.mug_mass.params["mass_distribution_params"] = (1.1, 1.1)
        report["tree_mass_scale"] = tree_mass
        # The tree's tilt and shift are measured, not terminated on, so a disturbed tree stays observable.
        if env_cfg.terminations.tree_toppled is not None:
            env_cfg.terminations.tree_toppled.params = {"max_tilt": 100.0, "max_shift": 100.0}
        env_cfg.scene.arm_tree_contact = NewtonContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/follower_left_.*",
            filter_shape_prim_expr=["{ENV_REGEX_NS}/MugTree/collisions_.*/.*"],
        )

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
        arm_ids = robot.find_joints(arm_names, preserve_order=True)[0]
        grip_ids = robot.find_joints(grip_names, preserve_order=True)[0]
        link6 = robot.find_bodies("follower_left_link_6")[0][0]
        tcp_off = torch.tensor(EE_TCP_OFFSET, device=dev, dtype=torch.float32).expand(n, 3)
        hung_term = u.reward_manager.get_term_cfg("hung").func
        hung_params = u.reward_manager.get_term_cfg("hung").params
        bank_cfg = u.event_manager.get_term_cfg("reset_arm_grasp_bank")
        gate = {"branch_base_env": GOAL_BRANCH_BASE_ENV, "branch_axis_env": GOAL_BRANCH_AXIS_ENV}
        step_dt = float(u.step_dt)
        arm_scale = (
            arm_term._scale[0].cpu().numpy()
            if torch.is_tensor(arm_term._scale)
            else np.full(n_arm, float(arm_term._scale))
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

        def force(name):
            return _pad_force_mags(u, name)

        def quat_angle(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
            d = (qa * qb).sum(dim=-1).abs().clamp(max=1.0)
            return 2.0 * torch.acos(d)

        def quat_mean(q: torch.Tensor) -> torch.Tensor:
            sign = torch.sign((q * q[0:1]).sum(dim=-1, keepdim=True))
            m = (q * sign).mean(dim=0)
            return m / torch.linalg.vector_norm(m)

        def zero_act():
            return torch.zeros(n, am.total_action_dim, device=dev)

        def teleport(q_arm: torch.Tensor, q_grip: torch.Tensor, mug_env: torch.Tensor):
            """Arm, carriages and mug written for every world; the action offsets and firmware plans follow."""
            q = robot.data.joint_pos.torch.clone()
            q[:, arm_ids] = q_arm
            q[:, grip_ids] = q_grip
            robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            robot.set_joint_position_target_index(target=q)
            robot.set_joint_velocity_target_index(target=torch.zeros_like(q))
            pose = mug_env.clone()
            pose[:, :3] += origins
            obj.write_root_pose_to_sim_index(root_pose=pose)
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
            arm_term._offset[:] = q_arm
            if torch.is_tensor(grip_term._offset):
                grip_term._offset[:] = q_grip
            arm_term.reset()
            grip_term.reset()

        grasp_ref: dict = {}

        def hold_and_release(levels_per_env: list[int], tag: str, release: list[bool]) -> dict:
            """Close and hold, then open on the worlds flagged in ``release``; per-world record of every check. The
            mug's drift is read against the measured grasp transform, or against the first step's relative pose when
            none is measured."""
            hold_steps = int(round(args_cli.hold_s / step_dt))
            rel_steps = int(round(args_cli.release_s / step_dt)) if any(release) else 0
            rel_mask = torch.tensor(release, device=dev)
            rel_p0 = rel_q0 = None
            if grasp_ref:
                rel_p0, rel_q0 = grasp_ref["p"].expand(n, 3), grasp_ref["q"].expand(n, 4)
            keys = ("clamp", "fl", "fr", "thr", "tilt", "shift", "arm_tree", "mug_tree", "drift_p", "drift_q", "reset")
            rec = {k: [] for k in keys}
            hung_rec = {k: [] for k in ("hung", "released", "calm", "on_tree", "upright", "thr")}
            end_state = None
            latched_at = torch.full((n,), -1, dtype=torch.long, device=dev)
            act = zero_act()
            for k in range(hold_steps + rel_steps):
                releasing = k >= hold_steps
                act[:] = 0.0
                act[:, n_arm:] = -1.0
                if releasing:
                    act[rel_mask, n_arm:] = 1.0
                env.step(act)
                p_t, q_t = tcp_pose()
                p_m, q_m = mug_pose()
                rel_p, rel_q = subtract_frame_transforms(p_t, q_t, p_m, q_m)
                if rel_p0 is None:
                    rel_p0, rel_q0 = rel_p.clone(), rel_q.clone()
                thr = branch_through_handle(u, **gate)
                fl, fr = force("pad_left_contact")[:, 0], force("pad_right_contact")[:, 0]
                clamp = clamp_grasp(u, 0.01)
                drift = torch.linalg.vector_norm(rel_p - rel_p0, dim=-1)
                arm_tree = force("arm_tree_contact").max(dim=1).values
                mug_tree = force("object_tree_contact").max(dim=1).values
                if not releasing:
                    rec["clamp"].append(clamp)
                    rec["fl"].append(fl)
                    rec["fr"].append(fr)
                    rec["drift_p"].append(drift)
                    rec["drift_q"].append(quat_angle(rel_q, rel_q0))
                rec["thr"].append(thr)
                rec["tilt"].append(tree_tilt(u))
                rec["shift"].append(tree_shift())
                rec["arm_tree"].append(arm_tree)
                rec["mug_tree"].append(mug_tree)
                rec["reset"].append(u.reset_buf.clone().bool())
                if k == hold_steps - 1:
                    qj = robot.data.joint_pos.torch
                    end_state = {
                        "q": qj[:, arm_ids].clone(),
                        "c": qj[:, grip_ids].clone(),
                        "mug": torch.cat(mug_pose(), dim=-1).clone(),
                    }
                if releasing:
                    released = (force(hung_params["sensor_name"]) < hung_params["threshold"]).all(dim=1)
                    calm = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1) < hung_params["max_speed"]
                    on_tree = (force(hung_params["tree_sensor_name"]) > hung_params["threshold"]).any(dim=1)
                    upright = tree_tilt(u) < hung_params["max_tree_tilt"]
                    for key, val in (
                        ("released", released),
                        ("calm", calm),
                        ("on_tree", on_tree),
                        ("upright", upright),
                        ("thr", thr),
                    ):
                        hung_rec[key].append(val)
                    hung_rec["hung"].append(thr & released & calm & on_tree & upright)
                    latched_at[hung_term._succeeded & (latched_at < 0)] = k - hold_steps + 1
                if k % 15 == 14 or k == hold_steps - 1:
                    shown = sorted(set(levels_per_env))
                    i0 = [levels_per_env.index(L) for L in shown]
                    print(
                        f"[{tag} {k + 1:03d}{' rel' if releasing else ''}] "
                        + " | ".join(
                            f"L{levels_per_env[i]}: F {float(fl[i]):4.1f}/{float(fr[i]):4.1f} clamp {int(clamp[i])} thr {int(thr[i])}"
                            f" drift {float(drift[i]) * 1000:4.1f} tilt {float(tree_tilt(u)[i]):.3f} armT {float(arm_tree[i]):4.1f} mugT {float(mug_tree[i]):4.1f}"
                            for i in i0
                        ),
                        flush=True,
                    )
            S = {k: torch.stack(v, dim=0) for k, v in rec.items()}
            H = {k: torch.stack(v, dim=0) for k, v in hung_rec.items()} if rel_steps > 0 else {}
            out = []
            for e in range(n):
                r = {
                    "env": e,
                    "level": levels_per_env[e],
                    "reset_during": bool(S["reset"][:, e].any()),
                    "clamp_last5_hold": bool(S["clamp"][-5:, e].all()),
                    "clamp_share_hold": round(float(S["clamp"][:, e].float().mean()), 3),
                    "pad_force_end_N": [round(float(S["fl"][-1, e]), 2), round(float(S["fr"][-1, e]), 2)],
                    "pad_force_min_last10_N": [
                        round(float(S["fl"][-10:, e].min()), 2),
                        round(float(S["fr"][-10:, e].min()), 2),
                    ],
                    "mug_drift_mm_end": round(float(S["drift_p"][-1, e]) * 1000, 2),
                    "mug_drift_rad_end": round(float(S["drift_q"][-1, e]), 4),
                    "threaded_all_hold": bool(S["thr"][:hold_steps, e].all()),
                    "threaded_share_hold": round(float(S["thr"][:hold_steps, e].float().mean()), 3),
                    "tree_tilt_max_rad": round(float(S["tilt"][:, e].max()), 4),
                    "tree_shift_max_m": round(float(S["shift"][:, e].max()), 4),
                    "arm_tree_force_max_hold_N": round(float(S["arm_tree"][:hold_steps, e].max()), 2),
                    "mug_tree_force_max_hold_N": round(float(S["mug_tree"][:hold_steps, e].max()), 2),
                    "mug_tree_force_end_hold_N": round(float(S["mug_tree"][hold_steps - 1, e]), 2),
                }
                r["held"] = (
                    r["clamp_last5_hold"]
                    and r["mug_drift_mm_end"] < args_cli.max_drift * 1000
                    and min(r["pad_force_end_N"]) > 1.0
                )
                r["tree_ok"] = r["tree_tilt_max_rad"] < MAX_TILT and r["tree_shift_max_m"] < MAX_SHIFT
                ok = r["held"] and r["tree_ok"] and not r["reset_during"]
                if levels_per_env[e] == 0:
                    ok = ok and r["threaded_all_hold"]
                if release[e] and H:
                    r["release"] = {
                        "hung_latched": bool(hung_term._succeeded[e]),
                        "latched_after_s": round(float(latched_at[e]) * step_dt, 3)
                        if int(latched_at[e]) >= 0
                        else None,
                        "hung_count_end": float(hung_term._count[e]),
                        "hung_share": round(float(H["hung"][:, e].float().mean()), 3),
                        "end": {key: bool(H[key][-1, e]) for key in H},
                        "share": {key: round(float(H[key][:, e].float().mean()), 3) for key in H},
                        "threaded_all_release": bool(H["thr"][:, e].all()),
                        "tree_tilt_max_release_rad": round(float(S["tilt"][hold_steps:, e].max()), 4),
                        "arm_tree_force_max_release_N": round(float(S["arm_tree"][hold_steps:, e].max()), 2),
                    }
                    ok = ok and r["release"]["hung_latched"] and r["release"]["threaded_all_release"]
                r["pass"] = bool(ok)
                out.append(r)
            return {"worlds": out, "end_state": end_state}

        def summarize(res: dict, tag: str):
            for r in res["worlds"]:
                line = (
                    f"[{tag}] L{r['level']} env {r['env']:2d}: pass {r['pass']} held {r['held']} (clamp {r['clamp_last5_hold']}, F {r['pad_force_end_N']} N,"
                    f" drift {r['mug_drift_mm_end']} mm/{r['mug_drift_rad_end']} rad) thr {r['threaded_all_hold']} ({r['threaded_share_hold']})"
                    f" tree tilt {r['tree_tilt_max_rad']} shift {r['tree_shift_max_m']} armT {r['arm_tree_force_max_hold_N']} mugT {r['mug_tree_force_max_hold_N']} reset {r['reset_during']}"
                )
                if "release" in r:
                    rr = r["release"]
                    line += (
                        f" | release: latched {rr['hung_latched']} after {rr['latched_after_s']} s count {rr['hung_count_end']} thr-all {rr['threaded_all_release']}"
                        f" end {rr['end']} share {rr['share']}"
                    )
                print(line, flush=True)

        def verify_consumer(starts: list[dict], tag: str) -> list[dict]:
            """Each start alone through reset_arm_reverse_curriculum's trajectory path, in every world."""
            keep_alive, results = [], []
            for st in starts:
                traj = [{"pose": dict(st["pose"]), "object_pose": list(st["object_pose"])}]
                keep_alive.append(traj)
                bank_cfg.params["trajectory"] = traj
                bank_cfg.params["bank_fraction"] = 1.0
                env.reset()
                res = hold_and_release([st["level"]] * n, f"{tag} L{st['level']}", [st["level"] == 0] * n)
                summarize(res, tag)
                worlds = res["worlds"]
                results.append(
                    {
                        "level": st["level"],
                        "pass_all_worlds": all(r["pass"] for r in worlds),
                        "worlds_passed": sum(r["pass"] for r in worlds),
                        "worlds": worlds,
                    }
                )
            bank_cfg.params["trajectory"] = None
            bank_cfg.params["bank_fraction"] = 0.0
            return results

        def write_report():
            if args_cli.report:
                with open(args_cli.report, "w") as f:
                    json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

        with torch.inference_mode():
            env.reset()
            if args_cli.verify_json:
                with open(args_cli.verify_json) as f:
                    starts = json.load(f)
                report["verify_json"] = args_cli.verify_json
                report["consumer_verification"] = verify_consumer(starts, "verify")
                report["levels_passed"] = [r["level"] for r in report["consumer_verification"] if r["pass_all_worlds"]]
                print(f"[held] verify_json: levels passing in all {n} worlds: {report['levels_passed']}", flush=True)
                write_report()
                env.close()
                return 0

            q_home_full = robot.data.joint_pos.torch[0].clone()
            soft = robot.data.soft_joint_pos_limits.torch[0, arm_ids].cpu().numpy()
            clip = np.array([ARM_JOINT_CLIP[nm] for nm in arm_names])
            q_lo, q_hi = np.maximum(soft[:, 0], clip[:, 0]) + 1e-3, np.minimum(soft[:, 1], clip[:, 1]) - 1e-3

            # ---------------------------------------------------------------- 1. settled hung pose
            command = u.command_manager.get_command("object_pose")
            goal_p, goal_q = combine_frame_transforms(
                robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3], command[:, 3:7]
            )
            obj.write_root_pose_to_sim_index(root_pose=torch.cat([goal_p, goal_q], dim=-1))
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
            for _ in range(int(round(args_cli.settle_s / step_dt))):
                env.step(zero_act())
            p_set, q_set = mug_pose()
            med = p_set.median(dim=0).values
            e_med = int(torch.linalg.vector_norm(p_set - med, dim=-1).argmin())
            p_s, q_s = p_set[e_med].clone(), q_set[e_med].clone()
            report["settled"] = {
                "goal_pose_env": torch.cat([goal_p[0] - origins[0], goal_q[0]]).cpu().tolist(),
                "pose_env": torch.cat([p_s, q_s]).cpu().tolist(),
                "world": e_med,
                "dist_from_goal_m": float(torch.linalg.vector_norm(p_s - (goal_p[0] - origins[0]))),
                "spread_pos_m": float(torch.linalg.vector_norm(p_set - p_s, dim=-1).max()),
                "spread_rad": float(quat_angle(q_set, q_s.expand_as(q_set)).max()),
                "speed_max_m_s": float(torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1).max()),
                "threaded_worlds": int(branch_through_handle(u, **gate).sum()),
                "hung_latched_worlds": int(hung_term._succeeded.sum()),
                "tree_tilt_max_rad": float(tree_tilt(u).max()),
                "tree_shift_max_m": float(tree_shift().max()),
            }
            print(f"[held] 1. settled hung pose: {report['settled']}", flush=True)

            # ---------------------------------------------------------------- 2. grasp transform
            bank_cfg.params["bank_fraction"] = 1.0
            env.reset()
            bank_cfg.params["bank_fraction"] = 0.0
            q_bank = robot.data.joint_pos.torch[0, arm_ids].cpu().numpy().astype(np.float64)
            p_t, q_t = tcp_pose()
            sim_tcp_bank = (p_t[0].cpu().numpy().astype(np.float64), q_t[0].cpu().numpy().astype(np.float64))
            p_m, q_m = mug_pose()
            tcp_in_mug = subtract_frame_transforms(p_m, q_m, p_t, q_t)[0][0]
            z_table = p_m[:, 2].clone()
            act = zero_act()
            act[:, n_arm:] = -1.0
            for _ in range(int(round(args_cli.close_s / step_dt))):
                env.step(act)
            p_t, q_t = tcp_pose()
            p_m, q_m = mug_pose()
            rel_p_table, rel_q_table = subtract_frame_transforms(p_t, q_t, p_m, q_m)
            j1 = arm_names.index("follower_left_joint_1")
            raise_steps = 30
            for k in range(raise_steps + 15):
                act[:, j1] = -args_cli.raise_rad * min((k + 1) / raise_steps, 1.0) / float(arm_scale[j1])
                env.step(act)
            p_t, q_t = tcp_pose()
            p_m, q_m = mug_pose()
            rel_p, rel_q = subtract_frame_transforms(p_t, q_t, p_m, q_m)
            rise = p_m[:, 2] - z_table
            car = robot.data.joint_pos.torch[:, grip_ids]
            good = clamp_grasp(u, 0.01) & (rise > 0.03)
            if not bool(good.any()):
                print("[held] FAILED: the scripted close did not hold and lift the mug in any world.", flush=True)
                env.close()
                return 1
            T_p, T_q = rel_p[good].median(dim=0).values, quat_mean(rel_q[good])
            c_clamp = car[good].median(dim=0).values
            report["grasp"] = {
                "pregrasp_arm": q_bank.tolist(),
                "tcp_in_mug_frame_pregrasp_m": tcp_in_mug.cpu().tolist(),
                "worlds_clamped_and_lifted": int(good.sum()),
                "mug_in_tcp_pos_m": T_p.cpu().tolist(),
                "mug_in_tcp_quat_xyzw": T_q.cpu().tolist(),
                "finger_axis_in_mug_frame": Rot.from_quat(T_q.cpu().numpy()).inv().apply([1.0, 0.0, 0.0]).tolist(),
                "closing_axis_in_mug_frame": Rot.from_quat(T_q.cpu().numpy()).inv().apply([0.0, 1.0, 0.0]).tolist(),
                "spread_pos_m": float(torch.linalg.vector_norm(rel_p[good] - T_p, dim=-1).max()),
                "spread_rad": float(quat_angle(rel_q[good], T_q.expand_as(rel_q[good])).max()),
                "table_vs_lifted_pos_m_median": float(
                    torch.linalg.vector_norm(rel_p_table[good] - rel_p[good], dim=-1).median()
                ),
                "table_vs_lifted_rad_median": float(quat_angle(rel_q_table[good], rel_q[good]).median()),
                "carriage_m": c_clamp.cpu().tolist(),
                "carriage_spread_m": float((car[good] - c_clamp).abs().max()),
                "pad_force_N_median": [
                    float(force("pad_left_contact")[good, 0].median()),
                    float(force("pad_right_contact")[good, 0].median()),
                ],
                "rise_m_median": float(rise[good].median()),
            }
            print(f"[held] 2. grasp transform: {report['grasp']}", flush=True)
            grasp_ref["p"], grasp_ref["q"] = T_p.unsqueeze(0), T_q.unsqueeze(0)
            T_p_np, R_T = T_p.cpu().numpy().astype(np.float64), Rot.from_quat(T_q.cpu().numpy().astype(np.float64))

            # ---------------------------------------------------------------- 3. URDF chain against the simulator
            import pinocchio as pin

            model = pin.buildModelFromUrdf(args_cli.urdf)
            pdata = model.createData()
            q_idx = [model.idx_qs[model.getJointId(nm)] for nm in ARM]
            frames = [model.getFrameId(nm) for nm in ARM_LINKS]
            root_p = (robot.data.root_pos_w.torch[0] - origins[0]).cpu().numpy().astype(np.float64)
            root_R = Rot.from_quat(robot.data.root_quat_w.torch[0].cpu().numpy().astype(np.float64))
            tcp_off_np = np.array(EE_TCP_OFFSET, dtype=np.float64)

            def place(q):
                qq = pin.neutral(model)
                qq[q_idx] = q
                pin.forwardKinematics(model, pdata, qq)
                pin.updateFramePlacements(model, pdata)

            def ufk(q):
                place(q)
                M = pdata.oMf[frames[-1]]
                R6 = root_R * Rot.from_matrix(M.rotation)
                return root_p + root_R.apply(M.translation) + R6.apply(tcp_off_np), R6

            def arm_clearance(q):
                place(q)
                P = [root_p + root_R.apply(pdata.oMf[f].translation) for f in frames]
                R6 = root_R * Rot.from_matrix(pdata.oMf[frames[-1]].rotation)
                tcp = P[-1] + R6.apply(tcp_off_np)
                tip = tcp + R6.apply([FINGER_LEN, 0.0, 0.0])
                segs = [(P[i], P[i + 1], LINK_RADIUS) for i in range(len(P) - 1)] + [(P[-1], tcp, LINK_RADIUS)]
                for side in (-1.0, 1.0):
                    o = R6.apply([0.0, side * (float(c_clamp.mean()) + 0.01), 0.0])
                    segs.append((tcp + o, tip + o, 0.008))
                return {
                    nm: min(seg_dist(s0, s1, q0, q1) - r - rad for s0, s1, rad in segs)
                    for nm, (q0, q1, r) in cylinders.items()
                }

            def uik(p_t, R_t, q0, iters=80, w=0.1, lam=1e-2):
                q = q0.copy()
                for _ in range(iters):
                    p, Rc = ufk(q)
                    ep, er = p_t - p, (R_t * Rc.inv()).as_rotvec()
                    if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                        break
                    J = np.zeros((6, 6))
                    for j in range(6):
                        dq = np.zeros(6)
                        dq[j] = 1e-5
                        p1, R1 = ufk(q + dq)
                        p2, R2 = ufk(q - dq)
                        J[:3, j] = (p1 - p2) / 2e-5
                        J[3:, j] = (R1 * R2.inv()).as_rotvec() / 2e-5
                    W = np.diag([1.0, 1.0, 1.0, w, w, w])
                    Jw, e = W @ J, W @ np.concatenate([ep, er])
                    q = np.clip(
                        q + np.clip(Jw.T @ np.linalg.solve(Jw @ Jw.T + lam * lam * np.eye(6), e), -0.2, 0.2), q_lo, q_hi
                    )
                p, Rc = ufk(q)
                return q, float(np.linalg.norm(p_t - p)), float(np.linalg.norm((R_t * Rc.inv()).as_rotvec()))

            rng = np.random.default_rng(0)
            seeds = [q_bank] + [rng.uniform(q_lo, q_hi) for _ in range(60)]

            def uik_multi(p_t, R_t, seed_list, iters=60):
                best = None
                for sd in seed_list:
                    q, ep, er = uik(p_t, R_t, sd, iters)
                    if best is None or ep + 0.1 * er < best[1] + 0.1 * best[2]:
                        best = (q, ep, er)
                return best

            def tcp_target(p_mug, R_mug, Tp=T_p_np, RT=R_T):
                R_tcp = R_mug * RT.inv()
                return p_mug - R_tcp.apply(Tp), R_tcp

            p_u, R_u = ufk(q_bank)
            report["urdf_check"] = {
                "urdf": args_cli.urdf,
                "pregrasp_tcp_pos_err_m": float(np.linalg.norm(p_u - sim_tcp_bank[0])),
                "pregrasp_tcp_rot_err_rad": float((R_u * Rot.from_quat(sim_tcp_bank[1]).inv()).magnitude()),
            }
            print(f"[held] 3. URDF chain vs simulator at the pre-grasp: {report['urdf_check']}", flush=True)

            # ---------------------------------------------------------------- 4. the ladder in the settled orientation
            p_s_np, R_s = p_s.cpu().numpy().astype(np.float64), Rot.from_quat(q_s.cpu().numpy().astype(np.float64))
            c_s, s_s, _ = threading(p_s_np, R_s)
            run_s, offs_s = ladder_offsets(s_s)
            R_flip = Rot.from_euler("x", np.pi)
            grasps = {"measured": (T_p_np, R_T), "roll_180": (R_flip.apply(T_p_np), R_flip * R_T)}
            settled_ladder = []
            t0 = time.time()
            for k, off in enumerate(offs_s):
                row = {"level": k, "backoff_m": args_cli.levels[k], "mug_pos_env": (p_s_np + off).tolist()}
                for gname, (tp, rt) in grasps.items():
                    pt, Rt = tcp_target(p_s_np + off, R_s, tp, rt)
                    q, ep, er = uik_multi(pt, Rt, seeds)
                    row[gname] = {"pos_err_m": ep, "rot_err_rad": er, "q": q.tolist(), "tcp_target": pt.tolist()}
                settled_ladder.append(row)
                print(
                    f"[held] 4. settled-orientation L{k}: best IK residual measured grasp {row['measured']['pos_err_m'] * 1000:.1f} mm /"
                    f" {row['measured']['rot_err_rad']:.3f} rad, rolled grasp {row['roll_180']['pos_err_m'] * 1000:.1f} mm / {row['roll_180']['rot_err_rad']:.3f} rad",
                    flush=True,
                )
            T_tm_R, T_tm_p = R_T.inv(), -R_T.inv().apply(T_p_np)
            rim_sweep = []
            for deg in range(0, 360, 30):
                Rz = Rot.from_euler("z", deg, degrees=True)
                tq = (Rz * T_tm_R).inv()
                tp = -tq.apply(Rz.apply(T_tm_p))
                pt, Rt = tcp_target(p_s_np, R_s, tp, tq)
                q, ep, er = uik_multi(pt, Rt, seeds[:31])
                rim_sweep.append({"rim_deg": deg, "pos_err_m": ep, "rot_err_rad": er})
            report["settled_ladder"] = {
                "settled_crossing_body": c_s.tolist(),
                "settled_branch_s_m": float(s_s),
                "branch_tip_s_m": float(s_tip),
                "axis_run_before_turn_m": float(run_s),
                "turn_direction_env": u_out.tolist(),
                "levels": settled_ladder,
                "level0_rim_rotation_sweep": rim_sweep,
                "feasible_levels": [
                    r["level"]
                    for r in settled_ladder
                    if min(r[g]["rot_err_rad"] for g in grasps) < 0.02
                    and min(r[g]["pos_err_m"] for g in grasps) < 0.002
                ],
                "search_wall_s": time.time() - t0,
            }
            print(
                f"[held] 4. level-0 rim-rotation sweep, smallest residual over pinch angles: "
                f"{min(r['rot_err_rad'] for r in rim_sweep):.3f} rad; feasible settled-orientation levels {report['settled_ladder']['feasible_levels']}",
                flush=True,
            )
            write_report()

            # ---------------------------------------------------------------- 5. reachable threaded held poses
            mid_x, mid_z = 0.5 * (_HANDLE_X[0] + _HANDLE_X[1]), 0.5 * (_HANDLE_Z[0] + _HANDLE_Z[1])

            def mug_of(q):
                p, Rt = ufk(q)
                return p + Rt.apply(T_p_np), Rt * R_T

            def thread_cost(q, s_t, w_settled):
                pm, Rm = mug_of(q)
                c, s, d = threading(pm, Rm)
                band = max(0.0, (s_t - 0.005) - s) + max(0.0, s - (s_t + 0.005))
                return (
                    400 * (c[0] - mid_x) ** 2
                    + 100 * (c[2] - mid_z) ** 2
                    + 400 * band**2
                    - 0.01 * abs(d[1])
                    + 0.001 * w_settled * (Rm * R_s.inv()).magnitude()
                )

            def describe(q):
                pm, Rm = mug_of(q)
                c, s, d = threading(pm, Rm)
                mc, ac = mug_clearance(pm, Rm), arm_clearance(q)
                return {
                    "q": q,
                    "s": float(s),
                    "face_on": float(abs(d[1])),
                    "deg_from_settled": float(np.degrees((Rm * R_s.inv()).magnitude())),
                    "crossing_body": c.tolist(),
                    "threaded_with_margin": bool(threaded_with_margin(c, s)),
                    "mug_clear_m": float(min(mc.values())),
                    "arm_clear_m": float(min(ac.values())),
                    "mug_up_env": Rm.apply([0.0, 0.0, 1.0]).tolist(),
                    "handle_env": Rm.apply([1.0, 0.0, 0.0]).tolist(),
                }

            t0 = time.time()
            cands = []
            if args_cli.level0_q is not None:
                cands.append(describe(np.clip(np.array(args_cli.level0_q, dtype=np.float64), q_lo, q_hi)))
            else:
                for s_t in (0.02, 0.035, 0.05, 0.065):
                    for w_settled in (0.0, 3.0, 10.0):
                        for _ in range(args_cli.search_seeds):
                            r = minimize(
                                thread_cost,
                                rng.uniform(q_lo, q_hi),
                                args=(s_t, w_settled),
                                method="L-BFGS-B",
                                bounds=list(zip(q_lo, q_hi)),
                                options={"maxiter": 300},
                            )
                            cand = describe(r.x)
                            if (
                                not cand["threaded_with_margin"]
                                or cand["mug_clear_m"] < 0.003
                                or cand["arm_clear_m"] < 0.005
                            ):
                                continue
                            if any(np.abs(r.x - o["q"]).max() < 0.1 for o in cands):
                                continue
                            cands.append(cand)
                cands.sort(key=lambda c: -c["face_on"])
                cands = cands[:n]
            print(f"[held] 5. threaded held poses: {len(cands)} candidates in {time.time() - t0:.0f} s", flush=True)
            if not cands:
                print("[held] FAILED: no reachable threaded held pose with clearance.", flush=True)
                write_report()
                env.close()
                return 1

            # simulator-oracle refinement
            park_tree = torch.cat(
                [origins + torch.tensor([0.0, -1.5, 1.5], device=dev), tree.data.root_quat_w.torch], dim=-1
            )
            park_mug = torch.cat(
                [origins + torch.tensor([0.4, -1.5, 1.5], device=dev), obj.data.root_quat_w.torch], dim=-1
            )
            q_base = q_home_full.unsqueeze(0).repeat(n, 1).clone()
            q_base[:, grip_ids] = c_clamp

            def sfk(q_arm_batch: np.ndarray):
                q = q_base.clone()
                q[:, arm_ids] = torch.tensor(q_arm_batch, dtype=torch.float32, device=dev)
                robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
                robot.set_joint_position_target_index(target=q)
                robot.set_joint_velocity_target_index(target=torch.zeros_like(q))
                for body, pose in ((tree, park_tree), (obj, park_mug)):
                    body.write_root_pose_to_sim_index(root_pose=pose)
                    body.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
                u.scene.write_data_to_sim()
                u.sim.step(render=False)
                u.scene.update(dt=u.physics_dt)
                p, qq = tcp_pose()
                return p.cpu().numpy().astype(np.float64), qq.cpu().numpy().astype(np.float64)

            def srefine(q0, p_tgt, R_tgt, w_rot=0.1, lam=0.01):
                qq = q0.copy()
                best = None
                for it in range(args_cli.ik_iters + 1):
                    batch = np.repeat(qq[None, :], n, axis=0)
                    for j in range(n_arm):
                        batch[1 + 2 * j, j] += FD_EPS
                        batch[2 + 2 * j, j] -= FD_EPS
                    P, Q = sfk(batch)
                    e_p, e_r = p_tgt - P[0], (R_tgt * Rot.from_quat(Q[0]).inv()).as_rotvec()
                    ep, er = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
                    if best is None or ep + w_rot * er < best[0]:
                        best = (ep + w_rot * er, qq.copy(), ep, er, P[0].copy(), Q[0].copy(), it)
                    if (ep < args_cli.pos_tol and er < args_cli.rot_tol) or it == args_cli.ik_iters:
                        break
                    J = np.zeros((6, n_arm))
                    for j in range(n_arm):
                        J[:3, j] = (P[1 + 2 * j] - P[2 + 2 * j]) / (2 * FD_EPS)
                        J[3:, j] = (Rot.from_quat(Q[1 + 2 * j]) * Rot.from_quat(Q[2 + 2 * j]).inv()).as_rotvec() / (
                            2 * FD_EPS
                        )
                    W = np.diag([1.0, 1.0, 1.0, w_rot, w_rot, w_rot])
                    Jw, ew = W @ J, W @ np.concatenate([e_p, e_r])
                    qq = np.clip(
                        qq + np.clip(Jw.T @ np.linalg.solve(Jw @ Jw.T + lam * lam * np.eye(6), ew), -0.15, 0.15),
                        q_lo,
                        q_hi,
                    )
                _, q_best, ep, er, p_fk, quat_fk, it = best
                mug_p = p_fk + Rot.from_quat(quat_fk).apply(T_p_np)
                mug_q = (Rot.from_quat(quat_fk) * R_T).as_quat()
                return {
                    "q": q_best,
                    "pos_err_m": ep,
                    "rot_err_rad": er,
                    "iters": it,
                    "mug": np.concatenate([mug_p, mug_q]),
                }

            for c in cands:
                p_t_u, R_t_u = ufk(c["q"])
                ref = srefine(c["q"], p_t_u, R_t_u)
                c["sim"] = ref
                c["urdf_vs_sim_dq_rad"] = float(np.abs(ref["q"] - c["q"]).max())
            report["threaded_candidates"] = [{k: v for k, v in c.items()} for c in cands]
            for i, c in enumerate(cands):
                print(
                    f"[held] 5. candidate {i}: face_on {c['face_on']:.2f} s {c['s']:.3f} {c['deg_from_settled']:.0f} deg from settled, mug up {np.round(c['mug_up_env'], 2)},"
                    f" handle {np.round(c['handle_env'], 2)}, clear mug {c['mug_clear_m'] * 1000:.1f} / arm {c['arm_clear_m'] * 1000:.1f} mm, sim refine"
                    f" {c['sim']['pos_err_m'] * 1000:.2f} mm / {c['sim']['rot_err_rad']:.4f} rad in {c['sim']['iters']} it (|dq| {c['urdf_vs_sim_dq_rad']:.4f}), q {np.round(c['sim']['q'], 3)}",
                    flush=True,
                )

            env.reset()
            idx = [e % len(cands) for e in range(n)]
            teleport(
                torch.tensor(np.stack([cands[i]["sim"]["q"] for i in idx]), dtype=torch.float32, device=dev),
                c_clamp.unsqueeze(0).repeat(n, 1),
                torch.tensor(np.stack([cands[i]["sim"]["mug"] for i in idx]), dtype=torch.float32, device=dev),
            )
            res = hold_and_release([0] * n, "L0-candidates", [True] * n)
            summarize(res, "L0-candidates")
            for e, w in enumerate(res["worlds"]):
                w["candidate"] = idx[e]
            report["threaded_candidate_verification"] = res["worlds"]

            def candidate_stats(worlds, which, pool):
                stats = {}
                for i in pool:
                    ws = [w for w, j in zip(worlds, which) if j == i]
                    lat = [w["release"]["latched_after_s"] for w in ws if w["release"]["latched_after_s"] is not None]
                    stats[i] = {
                        "worlds": len(ws),
                        "passed": sum(w["pass"] for w in ws),
                        "held_threaded_tree_ok": sum(
                            w["held"] and w["tree_ok"] and w["threaded_all_hold"] and not w["reset_during"] for w in ws
                        ),
                        "release_latched": sum(w["release"]["hung_latched"] for w in ws),
                        "latched_after_s_median": float(np.median(lat)) if lat else None,
                        "latched_after_s_max": float(max(lat)) if lat else None,
                    }
                return stats

            passing = [i for i in range(len(cands)) if all(w["pass"] for w, j in zip(res["worlds"], idx) if j == i)]
            stats = candidate_stats(res["worlds"], idx, range(len(cands)))
            print(f"[held] 5. passing level-0 candidates: {passing}; per candidate {stats}", flush=True)
            write_report()
            if len(cands) > 1:
                if not passing:
                    print("[held] FAILED: no threaded held candidate passed the hold and release.", flush=True)
                    env.close()
                    return 1
                # replicated trials of the passing candidates across worlds (other draws of the startup randomization)
                idx = [passing[e % len(passing)] for e in range(n)]
                env.reset()
                teleport(
                    torch.tensor(np.stack([cands[i]["sim"]["q"] for i in idx]), dtype=torch.float32, device=dev),
                    c_clamp.unsqueeze(0).repeat(n, 1),
                    torch.tensor(np.stack([cands[i]["sim"]["mug"] for i in idx]), dtype=torch.float32, device=dev),
                )
                res = hold_and_release([0] * n, "L0-replicas", [True] * n)
                summarize(res, "L0-replicas")
                stats = candidate_stats(res["worlds"], idx, passing)
                for e, w in enumerate(res["worlds"]):
                    w["candidate"] = idx[e]
                report["threaded_candidate_replicas"] = {"worlds": res["worlds"], "stats": stats}
                print(f"[held] 5. replicated level-0 candidates: {stats}", flush=True)
            else:
                passing = [0]
            chosen = max(
                passing,
                key=lambda i: (stats[i]["passed"] / stats[i]["worlds"], -(stats[i]["latched_after_s_median"] or 1e9)),
            )
            report["chosen_candidate"] = chosen
            print(f"[held] 5. chosen level-0 candidate {chosen}", flush=True)

            # ---------------------------------------------------------------- 6. ladder from the chosen level-0 pose
            m0 = cands[chosen]["sim"]["mug"]
            p0_np, R0 = m0[:3], Rot.from_quat(m0[3:])
            c0, s0, _ = threading(p0_np, R0)
            run0, offs0 = ladder_offsets(s0)
            ladder = []
            q_prev = cands[chosen]["q"]
            for k, off in enumerate(offs0):
                pt, Rt = tcp_target(p0_np + off, R0)
                q_u, ep, er = uik(pt, Rt, q_prev, iters=150)
                if ep > 0.001 or er > 0.01:
                    q_u, ep, er = uik_multi(pt, Rt, [q_prev] + seeds, iters=80)
                ref = srefine(q_u, pt, Rt)
                ac, mc = arm_clearance(ref["q"]), mug_clearance(ref["mug"][:3], Rot.from_quat(ref["mug"][3:]))
                ok = ref["pos_err_m"] < 2 * args_cli.pos_tol and ref["rot_err_rad"] < args_cli.ladder_rot_tol
                ladder.append(
                    {
                        "level": k,
                        "backoff_m": args_cli.levels[k],
                        "mug_target_env": np.concatenate([p0_np + off, R0.as_quat()]).tolist(),
                        "urdf_err": [ep, er],
                        "sim": ref,
                        "ik_ok": bool(ok),
                        "arm_clear_m": float(min(ac.values())),
                        "mug_clear_m": float(min(mc.values())),
                        "threaded_geom": bool(
                            threaded_with_margin(
                                *threading(ref["mug"][:3], Rot.from_quat(ref["mug"][3:]))[:2], mx=0.0, mz=0.0
                            )
                        ),
                    }
                )
                print(
                    f"[held] 6. L{k} ({args_cli.levels[k] * 100:.0f} cm): IK ok {ok} URDF {ep * 1000:.2f} mm / {er:.4f} rad, sim {ref['pos_err_m'] * 1000:.2f} mm /"
                    f" {ref['rot_err_rad']:.4f} rad, clear arm {ladder[-1]['arm_clear_m'] * 1000:.1f} mug {ladder[-1]['mug_clear_m'] * 1000:.1f} mm,"
                    f" threaded (geometry) {ladder[-1]['threaded_geom']}, q {np.round(ref['q'], 4).tolist()}",
                    flush=True,
                )
                q_prev = ref["q"]
            report["ladder"] = {
                "loop_s_level0_m": float(s0),
                "axis_run_before_turn_m": float(run0),
                "turn_direction_env": u_out.tolist(),
                "levels": ladder,
            }
            write_report()

            n_lv = len(ladder)
            levels_per_env = [e % n_lv for e in range(n)]
            env.reset()
            teleport(
                torch.tensor(
                    np.stack([ladder[L]["sim"]["q"] for L in levels_per_env]), dtype=torch.float32, device=dev
                ),
                c_clamp.unsqueeze(0).repeat(n, 1),
                torch.tensor(
                    np.stack([ladder[L]["sim"]["mug"] for L in levels_per_env]), dtype=torch.float32, device=dev
                ),
            )
            res = hold_and_release(levels_per_env, "ladder", [L == 0 for L in levels_per_env])
            summarize(res, "ladder")
            report["ladder_verification"] = res["worlds"]
            write_report()

            # ---------------------------------------------------------------- 7. recorded states through the reset path
            es = res["end_state"]
            starts = []
            for L in range(n_lv):
                worlds = [w for w in res["worlds"] if w["level"] == L]
                if not (ladder[L]["ik_ok"] and all(w["pass"] for w in worlds)):
                    print(
                        f"[held] L{L}: not carried to the reset-path check (IK ok {ladder[L]['ik_ok']}, verification {[w['pass'] for w in worlds]})",
                        flush=True,
                    )
                    continue
                e = levels_per_env.index(L)
                pose = {nm: float(es["q"][e, i]) for i, nm in enumerate(arm_names)}
                pose.update({nm: float(es["c"][e, i]) for i, nm in enumerate(grip_names)})
                starts.append({"level": L, "pose": pose, "object_pose": es["mug"][e].cpu().tolist()})
            report["consumer_verification"] = verify_consumer(starts, "reset-path")
            passed = sorted(r["level"] for r in report["consumer_verification"] if r["pass_all_worlds"])
            final = [st for st in starts if st["level"] in passed]
            report["levels_passed"] = passed
            if final:
                with open(args_cli.out_json, "w") as f:
                    json.dump(final, f, indent=1)
            print(
                f"[held] wrote {len(final)} start states (levels {passed}) to {args_cli.out_json if final else '(nothing written)'}",
                flush=True,
            )
            write_report()
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
