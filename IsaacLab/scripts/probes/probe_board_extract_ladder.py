# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scripted board extraction: the pinch point at which the board hangs level, and held states along the pull.

The board pick (IsaacContrib-BoardPick-Trossen-v0), every world reset to the pre-grasp. The pre-grasp's TCP pose
gives the approach axis (link_6 x) and the gripper orientation; the grasp point is ``--hover_back`` along the approach
from it. Per world, the grasp point is moved ``offset`` along the board's length (``--offsets``, replicated
``--replicas`` times), and the arm joints for the hover, the grasp and a straight vertical pull of ``--lift`` in 1 cm
steps are solved on the vendor URDF chain (pinocchio; its TCP is first checked against the simulator's at the
pre-grasp), the gripper orientation held. Each world then runs, through the action manager (command limiter, firmware
move law and binary gripper in the loop): teleport to its hover (action offsets and firmware plans synced), move to the
grasp, close, pull along the waypoints, hold.

Recorded per step and world: the board root's rise, its signed in-plane tilt (rotation about its thickness axis, the
free axis of a two-pad pinch), the clamp gate, the rack's tilt and shift, the arm's tracking error. Reported per
offset: rise and tilt at the end of the pull and of the hold, the tilt's drift over the hold, the clamp, the rack's
largest tilt and shift. The offset whose board is held, extracted and most level at the end of the hold is chosen; its
hover joints are printed as the pre-grasp, and one of its worlds gives the held states (arm and carriage joints, board
pose) at the rises of ``--levels``, the settled hold at the top first, the clamp on the seated board last.

With ``--carry_q`` the pull is followed by a carry in joint space to those arm joints (through ``--carry_via_q`` when
given) and a hold there; the board's
position, tilt and clamp at the end, its lowest bottom corner and the rack's motion over the carry are reported, and
the held states gain the end of the carry (level 0) and the carry fractions of ``--carry_levels`` ahead of the pull's.

    ./isaaclab.sh -p scripts/probes/probe_board_extract_ladder.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-BoardPick-Trossen-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--offsets", type=float, nargs="+", default=[-0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02])
parser.add_argument("--replicas", type=int, default=2)
parser.add_argument("--hover_back", type=float, default=0.03, help="[m] pre-grasp to grasp point along the approach")
parser.add_argument("--depth", type=float, default=0.0, help="[m] extra travel along the approach past the grasp point")
parser.add_argument("--lift", type=float, default=0.11)
parser.add_argument("--approach_s", type=float, default=1.0)
parser.add_argument("--close_s", type=float, default=1.0)
parser.add_argument("--lift_s", type=float, default=3.5)
parser.add_argument("--hold_s", type=float, default=4.0)
parser.add_argument(
    "--levels", type=float, nargs="+", default=[0.11, 0.09, 0.07, 0.05, 0.03, 0.015, 0.0], help="[m] rise"
)
parser.add_argument(
    "--carry_q", type=float, nargs=6, default=None, help="arm joints of the carry's end; no carry if absent"
)
parser.add_argument("--carry_via_q", type=float, nargs=6, default=None, help="arm joints passed through on the carry")
parser.add_argument("--carry_via_s", type=float, default=2.0)
parser.add_argument("--carry_s", type=float, default=3.0)
parser.add_argument("--carry_hold_s", type=float, default=3.0)
parser.add_argument("--carry_levels", type=float, nargs="+", default=[0.75, 0.5, 0.25], help="carry fractions recorded")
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
parser.add_argument("--out_json", type=str, default="")
parser.add_argument("--report", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

ARM = [f"follower_left_joint_{i}" for i in range(6)]


def main() -> int:  # noqa: C901
    import gymnasium as gym
    import numpy as np
    import pinocchio as pin
    import torch
    from scipy.spatial.transform import Rotation as Rot

    from isaaclab.utils.math import quat_apply

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import EE_TCP_OFFSET
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import ARM_JOINT_CLIP
    from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import BOARD_SIZE, BOARD_SPAWN
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    offsets = [o for o in args_cli.offsets for _ in range(args_cli.replicas)]
    n = len(offsets)
    report: dict = {"task": args_cli.task, "offsets": args_cli.offsets, "replicas": args_cli.replicas}
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.episode_length_s = 600.0
        bank = env_cfg.events.reset_arm_grasp_bank
        bank.params["bank_fraction"] = 1.0
        bank.params["alpha_min"] = 1.0
        if getattr(env_cfg.events, "reset_held_start", None) is not None:
            env_cfg.events.reset_held_start.params["fraction"] = 0.0
        # the rack's and the board's motion is measured, not terminated on
        env_cfg.terminations.rack_toppled.params.update(max_tilt=100.0, max_shift=100.0)
        env_cfg.terminations.board_fallen.params.update(max_tilt=100.0, max_shift=100.0)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        robot, obj, rack = u.scene["robot"], u.scene["object"], u.scene["rack"]
        origins = u.scene.env_origins
        am = u.action_manager
        arm_term, grip_term = am.get_term("arm_action"), am.get_term("gripper_action")
        assert list(arm_term._joint_names) == ARM, arm_term._joint_names
        grip_names = list(grip_term._joint_names)
        arm_ids = robot.find_joints(ARM, preserve_order=True)[0]
        grip_ids = robot.find_joints(grip_names, preserve_order=True)[0]
        names = list(am.active_terms)
        dims = am.action_term_dim
        arm_cols = slice(sum(dims[: names.index("arm_action")]), sum(dims[: names.index("arm_action") + 1]))
        grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
        link6 = robot.find_bodies("follower_left_link_6")[0][0]
        dt = float(u.step_dt)
        ex = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
        ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)

        env.reset()
        q_bank = robot.data.joint_pos.torch[0, arm_ids].cpu().numpy().astype(np.float64)
        q6 = robot.data.body_quat_w.torch[0, link6]
        p6 = robot.data.body_pos_w.torch[0, link6] - origins[0]
        tcp_off = torch.tensor(EE_TCP_OFFSET, device=dev, dtype=torch.float32)
        sim_tcp = (p6 + quat_apply(q6.unsqueeze(0), tcp_off.unsqueeze(0))[0]).cpu().numpy().astype(np.float64)
        R_bank = Rot.from_quat(q6.cpu().numpy().astype(np.float64))
        approach = R_bank.apply([1.0, 0.0, 0.0])
        length_axis = quat_apply(obj.data.root_quat_w.torch[0:1], ex[0:1])[0].cpu().numpy().astype(np.float64)

        model = pin.buildModelFromUrdf(args_cli.urdf)
        pdata = model.createData()
        q_idx = [model.idx_qs[model.getJointId(nm)] for nm in ARM]
        frame6 = model.getFrameId("follower_left_link_6")
        root_p = (robot.data.root_pos_w.torch[0] - origins[0]).cpu().numpy().astype(np.float64)
        root_R = Rot.from_quat(robot.data.root_quat_w.torch[0].cpu().numpy().astype(np.float64))
        tcp_off_np = np.array(EE_TCP_OFFSET, dtype=np.float64)
        q_lo = np.array([ARM_JOINT_CLIP[nm][0] for nm in ARM])
        q_hi = np.array([ARM_JOINT_CLIP[nm][1] for nm in ARM])

        def ufk(q):
            qq = pin.neutral(model)
            qq[q_idx] = q
            pin.forwardKinematics(model, pdata, qq)
            pin.updateFramePlacements(model, pdata)
            M = pdata.oMf[frame6]
            R6 = root_R * Rot.from_matrix(M.rotation)
            return root_p + root_R.apply(M.translation) + R6.apply(tcp_off_np), R6

        def uik(p_t, R_t, q0, iters=100, w=0.1, lam=1e-2):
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

        p_u, R_u = ufk(q_bank)
        report["urdf_check"] = {
            "tcp_pos_err_m": float(np.linalg.norm(p_u - sim_tcp)),
            "rot_err_rad": float(np.linalg.norm((R_u * R_bank.inv()).as_rotvec())),
        }
        report["approach_axis_env"] = approach.tolist()
        report["board_length_axis_env"] = length_axis.tolist()
        report["bank_tcp_env"] = sim_tcp.tolist()
        print("[board-ladder] urdf check", report["urdf_check"], "approach", np.round(approach, 3), flush=True)
        assert report["urdf_check"]["tcp_pos_err_m"] < 1e-3, "URDF chain does not match the simulator"

        # ------------------------------------------------------------------ joint waypoints per world
        n_wp = int(round(args_cli.lift / 0.01)) + 1
        heights = np.linspace(0.0, args_cli.lift, n_wp)
        q_hover = np.zeros((n, 6))
        q_grasp = np.zeros((n, 6))
        q_lift = np.zeros((n, n_wp, 6))
        ik_resid = np.zeros((n, 2))
        solved: dict = {}
        for i, off in enumerate(offsets):
            if off not in solved:
                p_g = sim_tcp + (args_cli.hover_back + args_cli.depth) * approach + off * length_axis
                qh, e0, r0 = uik(p_g - args_cli.hover_back * approach, R_bank, q_bank)
                qg, e1, r1 = uik(p_g, R_bank, qh)
                ql, worst_p, worst_r, qprev = [], max(e0, e1), max(r0, r1), qg
                for h in heights:
                    qw, ep, er = uik(p_g + np.array([0.0, 0.0, h]), R_bank, qprev)
                    ql.append(qw)
                    worst_p, worst_r, qprev = max(worst_p, ep), max(worst_r, er), qw
                solved[off] = (qh, qg, np.array(ql), worst_p, worst_r)
                print(
                    f"[board-ladder] offset {off:+.3f}: IK worst residual {worst_p * 1e3:.2f} mm / {worst_r:.4f} rad,"
                    f" joint margin to clip {float(np.min(np.minimum(np.array(ql) - q_lo, q_hi - np.array(ql)))):.3f} rad",
                    flush=True,
                )
            q_hover[i], q_grasp[i], q_lift[i], ik_resid[i, 0], ik_resid[i, 1] = solved[off]
        report["ik"] = {str(o): {"pos_m": solved[o][3], "rot_rad": solved[o][4]} for o in solved}
        tq = lambda a: torch.tensor(a, device=dev, dtype=torch.float32)  # noqa: E731
        Q_hover, Q_grasp, Q_lift = tq(q_hover), tq(q_grasp), tq(q_lift)

        # ------------------------------------------------------------------ teleport to the hover, gripper open
        q = robot.data.joint_pos.torch.clone()
        q[:, arm_ids] = Q_hover
        robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
        robot.set_joint_position_target_index(target=q)
        robot.set_joint_velocity_target_index(target=torch.zeros_like(q))
        arm_term._offset[:] = Q_hover
        arm_term.reset()
        grip_term.reset()
        scale = arm_term._scale

        log: dict = {
            k: []
            for k in ("rise", "tilt", "held", "rack_tilt", "rack_shift", "track", "q", "grip", "obj", "phase", "low")
        }
        corners = [
            torch.tensor([sx * BOARD_SIZE[0] / 2.0, 0.0, -BOARD_SIZE[2] / 2.0], device=dev) for sx in (-1.0, 1.0)
        ]

        def step(q_des: torch.Tensor, close: bool, phase: int):
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, arm_cols] = (q_des - arm_term._offset) / scale
            act[:, grip_cols] = -1.0 if close else 1.0
            env.step(act)
            p = obj.data.root_pos_w.torch - origins
            qo = obj.data.root_quat_w.torch
            rp = rack.data.root_pos_w.torch - origins
            log["rise"].append((p[:, 2] - BOARD_SPAWN[2]).clone())
            log["low"].append(
                torch.stack([p[:, 2] + quat_apply(qo, c.expand(n, 3))[:, 2] for c in corners], dim=1).min(dim=1).values
            )
            log["tilt"].append(torch.asin(quat_apply(qo, ex)[:, 2].clamp(-1.0, 1.0)))
            log["held"].append(std.object_held(u, "pad_object_contact", 0.01, "clamp").clone())
            log["rack_tilt"].append(torch.acos(quat_apply(rack.data.root_quat_w.torch, ez)[:, 2].clamp(-1.0, 1.0)))
            log["rack_shift"].append(
                torch.linalg.vector_norm(rp[:, :2] - rack.data.default_root_state.torch[:, :2], dim=-1)
            )
            qa = robot.data.joint_pos.torch[:, arm_ids]
            log["track"].append((qa - q_des).abs().max(dim=1).values)
            log["q"].append(qa.clone())
            log["grip"].append(robot.data.joint_pos.torch[:, grip_ids].clone())
            log["obj"].append(torch.cat([p, qo], dim=1))
            log["phase"].append(phase)

        steps = lambda s: max(1, int(round(s / dt)))  # noqa: E731
        k = steps(args_cli.approach_s)
        for t in range(1, k + 1):
            step(Q_hover + (Q_grasp - Q_hover) * (t / k), False, 0)
        for _ in range(steps(args_cli.close_s)):
            step(Q_grasp, True, 1)
        k = steps(args_cli.lift_s)
        for t in range(1, k + 1):
            x = (t / k) * (n_wp - 1)
            i0 = min(int(x), n_wp - 2)
            step(Q_lift[:, i0] + (Q_lift[:, i0 + 1] - Q_lift[:, i0]) * (x - i0), True, 2)
        for _ in range(steps(args_cli.hold_s)):
            step(Q_lift[:, -1], True, 3)
        if args_cli.carry_q is not None:
            Q_carry = tq(np.array(args_cli.carry_q)).unsqueeze(0).expand(n, 6)
            Q_from = Q_lift[:, -1]
            if args_cli.carry_via_q is not None:
                Q_via = tq(np.array(args_cli.carry_via_q)).unsqueeze(0).expand(n, 6)
                k = steps(args_cli.carry_via_s)
                for t in range(1, k + 1):
                    step(Q_from + (Q_via - Q_from) * (t / k), True, 4)
                Q_from = Q_via
            k = steps(args_cli.carry_s)
            for t in range(1, k + 1):
                step(Q_from + (Q_carry - Q_from) * (t / k), True, 4)
            for _ in range(steps(args_cli.carry_hold_s)):
                step(Q_carry, True, 5)

        L = {key: torch.stack(val) for key, val in log.items() if key != "phase"}
        phase = np.array(log["phase"])
        end_close = int(np.where(phase == 1)[0][-1])
        end_lift = int(np.where(phase == 2)[0][-1])
        end = int(np.where(phase == 3)[0][-1])
        last = len(phase) - 1
        rows = []
        for off in args_cli.offsets:
            idx = [i for i, o in enumerate(offsets) if o == off]
            row = {
                "offset_m": off,
                "rise_end_lift_m": [round(float(L["rise"][end_lift, i]), 4) for i in idx],
                "tilt_end_lift_rad": [round(float(L["tilt"][end_lift, i]), 4) for i in idx],
                "rise_end_hold_m": [round(float(L["rise"][end, i]), 4) for i in idx],
                "tilt_end_hold_rad": [round(float(L["tilt"][end, i]), 4) for i in idx],
                "tilt_drift_hold_rad": [round(float(L["tilt"][end, i] - L["tilt"][end_lift, i]), 4) for i in idx],
                "held_end": [float(L["held"][end, i]) for i in idx],
                "rack_tilt_max_rad": [round(float(L["rack_tilt"][:, i].max()), 4) for i in idx],
                "rack_shift_max_m": [round(float(L["rack_shift"][:, i].max()), 4) for i in idx],
                "track_max_rad": [round(float(L["track"][end_close:, i].max()), 4) for i in idx],
            }
            if args_cli.carry_q is not None:
                row.update(
                    carry_end_board_env=[[round(float(v), 4) for v in L["obj"][last, i, :3]] for i in idx],
                    carry_end_tilt_rad=[round(float(L["tilt"][last, i]), 4) for i in idx],
                    carry_end_held=[float(L["held"][last, i]) for i in idx],
                    carry_min_low_corner_z=[round(float(L["low"][end:, i].min()), 4) for i in idx],
                    carry_rack_tilt_max_rad=[round(float(L["rack_tilt"][end:, i].max()), 4) for i in idx],
                    carry_rack_shift_max_m=[round(float(L["rack_shift"][end:, i].max()), 4) for i in idx],
                )
            rows.append(row)
            print("[board-ladder]", json.dumps(row), flush=True)
        report["offsets_result"] = rows

        def score(row):
            ok = all(h > 0.5 for h in row["held_end"]) and all(
                abs(r - args_cli.lift) < 0.01 for r in row["rise_end_hold_m"]
            )
            return (0 if ok else 1, max(abs(t) for t in row["tilt_end_hold_rad"]))

        best = min(rows, key=score)
        report["chosen_offset_m"] = best["offset_m"]
        report["chosen_passes"] = score(best)[0] == 0
        i_best = [i for i, o in enumerate(offsets) if o == best["offset_m"]][0]
        hover_pose = {nm: round(float(q_hover[i_best, j]), 4) for j, nm in enumerate(ARM)}
        report["pregrasp_pose"] = hover_pose
        print(
            f"[board-ladder] chosen offset {best['offset_m']:+.3f} (passes: {report['chosen_passes']}); pre-grasp {hover_pose}",
            flush=True,
        )

        starts = []
        lift_steps = np.where(phase == 2)[0]
        picks = []
        if args_cli.carry_q is not None:
            carry_steps = np.where(phase == 4)[0]
            picks.append(last)
            picks += [
                int(carry_steps[min(len(carry_steps) - 1, int(round(f * len(carry_steps))) - 1)])
                for f in args_cli.carry_levels
            ]
        for k_rise, rise in enumerate(args_cli.levels):
            if k_rise == 0:
                picks.append(end)
            elif rise <= 0.0:
                picks.append(end_close)
            else:
                picks.append(int(lift_steps[int(torch.argmin((L["rise"][lift_steps, i_best] - rise).abs()))]))
        for level, s in enumerate(picks):
            pose = {nm: float(L["q"][s, i_best, j]) for j, nm in enumerate(ARM)}
            pose.update({nm: float(L["grip"][s, i_best, j]) for j, nm in enumerate(grip_names)})
            starts.append(
                {
                    "level": level,
                    "rise_m": float(L["rise"][s, i_best]),
                    "pose": pose,
                    "object_pose": L["obj"][s, i_best].tolist(),
                }
            )
            print(
                f"[board-ladder] level {level}: rise {starts[-1]['rise_m']:.4f} tilt {float(L['tilt'][s, i_best]):+.4f} held {float(L['held'][s, i_best]):.0f}",
                flush=True,
            )
        if args_cli.out_json:
            with open(args_cli.out_json, "w") as f:
                json.dump(starts, f, indent=1)
            print(f"[board-ladder] wrote {len(starts)} start states to {args_cli.out_json}", flush=True)
        if args_cli.report:
            with open(args_cli.report, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
