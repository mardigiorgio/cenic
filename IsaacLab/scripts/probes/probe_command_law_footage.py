# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Film the arm under one command law: a held mug sent through standing waypoints, then held under action noise.

The rig-standard hang (IsaacContrib-MugHang-Trossen-Std-v0) under whichever command law the launch selects
(S2R_CMD_VEL_CAP, S2R_CMD_ACC_CAP, S2R_CMD_LEAD, S2R_GOAL_TIME_PERIODS). No policy acts. Every segment starts from a
reset to a recorded held start (the task's start file) and a lead-in of zero action, which commands that pose:

- waypoints: the arm's target jumps to the recorded arm pose of the next level in ``--waypoints`` and stands there for
  ``--dwell_s``: a policy that asks for a pose some distance away and waits for it;
- noise: for each std in ``--noise_stds``, from ``--noise_level``, the target is the start pose plus N(0, std) in action
  units drawn anew every control step for ``--hold_s``: a Gaussian policy whose mean asks the arm to stay.

The commands depend only on the arguments and ``--seed``, never on the simulation, so launches under different laws
replay the same commands; the output carries their digest for the caller to compare. Env 0 is filmed by the
development camera (the launch sets S2R_DEV_VIDEO=1 and S2R_DEV_VIDEO_NUM_ENVS, and passes --viz newton); every env is
measured. Written to ``--out_dir``: ``<tag>.mp4`` and ``<tag>.json`` (env 0's traces per control step, and per segment
the figures over all envs).

Checks, none of which computes an expected motion:

- the lead-in holds: with zero action the handle loop's centre of every env stays within ``--zero_tol_mm``;
- the waypoints reach the arm unclipped: the action term's target equals the recorded pose within ``--target_tol``;
- the camera looks at env 0: the origin the camera was placed about is env 0's origin.

    S2R_DEV_VIDEO=1 S2R_DEV_VIDEO_NUM_ENVS=16 ./isaaclab.sh -p scripts/probes/probe_command_law_footage.py \
        --solver icf --viz newton --tag today --out_dir /tmp/footage physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument(
    "--waypoints", type=int, nargs="+", default=[10, 7, 5, 3, 1], help="held-start levels, first = start"
)
parser.add_argument("--dwell_s", type=float, default=2.0, help="how long each waypoint stands")
parser.add_argument("--noise_level", type=int, default=3, help="held start of the noise segments")
parser.add_argument("--noise_stds", type=float, nargs="*", default=[0.1, 0.3])
parser.add_argument("--hold_s", type=float, default=3.0)
parser.add_argument("--lead_in_s", type=float, default=0.5)
parser.add_argument("--eye", type=float, nargs=3, default=[0.8, -0.55, 0.55], help="camera position, env frame [m]")
parser.add_argument("--lookat", type=float, nargs=3, default=[0.05, -0.05, 0.15], help="camera target, env frame [m]")
parser.add_argument("--size", type=int, nargs=2, default=[640, 480], help="frame width and height [px]")
parser.add_argument("--settle_band", type=float, default=0.01, help="[rad] a joint is at its waypoint inside this")
parser.add_argument("--zero_tol_mm", type=float, default=5.0)
parser.add_argument("--target_tol", type=float, default=1.0e-4, help="[rad]")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--tag", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
if hasattr(args_cli, "enable_cameras"):
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import hashlib
    import os
    import shutil

    import gymnasium as gym
    import torch

    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab.utils.math import quat_apply

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_slide.mdp import _sensor_force_mag
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_sim2real_cfg import S2R_DEV_VIDEO, apply_dev_video_camera
    from isaaclab_tasks.contrib.trossen_mug_tree.mdp import _LOOP_CENTER_B
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import HANG_HELD_STARTS_PATH
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    assert S2R_DEV_VIDEO, "launch with S2R_DEV_VIDEO=1: the camera and the shapes it draws are set when the task loads"
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with open(HANG_HELD_STARTS_PATH) as f:
        by_level = {st["level"]: st for st in json.load(f)}
    for lv in [*args_cli.waypoints, args_cli.noise_level]:
        assert lv in by_level, f"level {lv} is not in {HANG_HELD_STARTS_PATH}"
    os.makedirs(args_cli.out_dir, exist_ok=True)
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum.grow_held = None
        held = env_cfg.events.reset_held_start.params
        held["fraction"] = 1.0
        held["skip_env_ids"] = ()
        # one list per segment: the reset caches a list's states under the list's identity
        start_lists = {lv: [by_level[lv]] for lv in {args_cli.waypoints[0], args_cli.noise_level}}
        held["trajectory"] = start_lists[args_cli.waypoints[0]]
        env_cfg.episode_length_s = 600.0
        # the tree at its end-of-schedule weight and no limit on it: a mug that hits it is filmed, not cut
        mass_params = env_cfg.events.tree_mass.params
        mass_params["start_range"] = tuple(mass_params["end_range"])
        if env_cfg.terminations.tree_toppled is not None:
            env_cfg.terminations.tree_toppled.params.update(max_tilt=1.0e3, max_shift=1.0e3)

        dt = float(env_cfg.sim.dt * env_cfg.decimation)
        lead = int(round(args_cli.lead_in_s / dt))
        dwell = int(round(args_cli.dwell_s / dt))
        hold = int(round(args_cli.hold_s / dt))
        moves = len(args_cli.waypoints) - 1
        total = (lead + moves * dwell) + len(args_cli.noise_stds) * (lead + hold)

        os.environ["S2R_DEV_VIDEO_NUM_ENVS"] = str(n)
        apply_dev_video_camera(env_cfg, eye=tuple(args_cli.eye), lookat=tuple(args_cli.lookat))
        viz = env_cfg.sim.visualizer_cfgs[0]
        viz.window_width, viz.window_height = args_cli.size
        camera_origin = [e - a for e, a in zip(viz.eye, args_cli.eye)]
        clip_dir = os.path.join(args_cli.out_dir, f"_{args_cli.tag}_clip")
        shutil.rmtree(clip_dir, ignore_errors=True)
        env_cfg.video_recorders = [
            VideoRecorderCfg(source="visualizer:newton", output_dir=clip_dir, video_length=total, fps=round(1.0 / dt))
        ]

        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        assert abs(float(u.step_dt) - dt) < 1e-9, (u.step_dt, dt)
        robot, obj, tree = u.scene["robot"], u.scene["object"], u.scene["tree"]
        origins = u.scene.env_origins
        am = u.action_manager
        term = am.get_term("arm_action")
        arm_ids = robot.find_joints(list(term._joint_names), preserve_order=True)[0]
        names = list(am.active_terms)
        dims = am.action_term_dim
        arm_cols = slice(sum(dims[: names.index("arm_action")]), sum(dims[: names.index("arm_action") + 1]))
        grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
        n_arm = arm_cols.stop - arm_cols.start
        loop_b = torch.tensor(_LOOP_CENTER_B, device=dev, dtype=torch.float32)
        reset_cfg = u.event_manager.get_term_cfg("reset_held_start")
        gen = torch.Generator(device="cpu").manual_seed(args_cli.seed)
        digest = hashlib.sha256()

        def pose_of(level: int) -> torch.Tensor:
            return torch.tensor([by_level[level]["pose"][name] for name in term._joint_names], device=dev)

        def loop_centre() -> torch.Tensor:
            p = obj.data.root_pos_w.torch - origins
            return p + quat_apply(obj.data.root_quat_w.torch, loop_b.expand_as(p))

        def q50_90(x: torch.Tensor) -> list[float]:
            return [round(float(v), 4) for v in torch.quantile(x, torch.tensor([0.5, 0.9], device=x.device))]

        trace = {k: [] for k in ("segment", "q", "q_target", "loop", "loop_speed", "tree_force", "tree_xy")}
        segments = []
        checks = {"lead_in_holds": True, "waypoints_reach_the_arm": True}

        class Segment:
            """One reset and the steps after it: the per-step reads every segment shares."""

            def __init__(self, name: str, level: int):
                reset_cfg.params["trajectory"] = start_lists[level]
                env.reset()
                self.name = name
                self.q0 = robot.data.joint_pos.torch[:, arm_ids].clone()
                self.p0 = loop_centre().clone()
                self.p_prev = self.p0.clone()
                self.tree0 = tree.data.root_pos_w.torch[:, :2].clone()
                self.died = torch.zeros(n, dtype=torch.bool, device=dev)
                self.tree_force_peak = torch.zeros(n, device=dev)
                self.speed_peak = torch.zeros(n, device=dev)
                self.act = torch.zeros(n, am.total_action_dim, device=dev)
                self.act[:, grip_cols] = -1.0
                self.q, self.p, self.v = [], [], []

            def step(self, arm_action: torch.Tensor) -> None:
                self.act[:, arm_cols] = arm_action
                digest.update(arm_action.detach().cpu().numpy().tobytes())
                _, _, term_, trunc, _ = env.step(self.act)
                self.died |= term_ | trunc
                q = robot.data.joint_pos.torch[:, arm_ids].clone()
                p = loop_centre().clone()
                v = torch.linalg.vector_norm(p - self.p_prev, dim=-1) / dt
                self.p_prev = p
                force = _sensor_force_mag(u, "object_tree_contact")
                self.tree_force_peak = torch.maximum(self.tree_force_peak, force)
                self.speed_peak = torch.maximum(self.speed_peak, v)
                self.q.append(q)
                self.p.append(p)
                self.v.append(v)
                trace["segment"].append(self.name)
                trace["q"].append([round(float(x), 5) for x in q[0]])
                trace["q_target"].append(
                    [round(float(x), 5) for x in (term.raw_actions * term._scale + term._offset)[0]]
                )
                trace["loop"].append([round(float(x), 5) for x in p[0]])
                trace["loop_speed"].append(round(float(v[0]), 5))
                trace["tree_force"].append(round(float(force[0]), 3))
                trace["tree_xy"].append(
                    [round(float(x), 5) for x in (tree.data.root_pos_w.torch[0, :2] - origins[0, :2])]
                )

            def lead_in(self) -> None:
                for _ in range(lead):
                    self.step(torch.zeros(n, n_arm, device=dev))
                wander = torch.linalg.vector_norm(torch.stack(self.p) - self.p0, dim=-1).max(dim=0).values
                self.lead_in_wander_mm = round(1e3 * float(wander.max()), 2)
                checks["lead_in_holds"] &= self.lead_in_wander_mm <= args_cli.zero_tol_mm

            def common(self) -> dict:
                held_now = (std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5) & ~self.died
                slid = torch.linalg.vector_norm(tree.data.root_pos_w.torch[:, :2] - self.tree0, dim=-1)
                return {
                    "segment": self.name,
                    "worlds": n,
                    "lead_in_wander_mm_max": self.lead_in_wander_mm,
                    "still_held": int(held_now.sum()),
                    "terminated": int(self.died.sum()),
                    "touched_tree": int((self.tree_force_peak > 1.0).sum()),
                    "tree_force_peak_n_p50_p90": q50_90(self.tree_force_peak),
                    "tree_slid_mm_p50_p90": [round(1e3 * x, 2) for x in q50_90(slid)],
                    "loop_speed_peak_m_s_p50_p90": q50_90(self.speed_peak),
                    "filmed_world": {
                        "still_held": bool(held_now[0]),
                        "tree_force_peak_n": round(float(self.tree_force_peak[0]), 2),
                        "tree_slid_mm": round(1e3 * float(slid[0]), 2),
                        "loop_speed_peak_m_s": round(float(self.speed_peak[0]), 4),
                    },
                }

        # the waypoints: each target stands for the dwell
        seg = Segment("waypoints", args_cli.waypoints[0])
        cam_gap = float(torch.linalg.vector_norm(origins[0] - torch.tensor(camera_origin, device=dev)))
        checks["camera_looks_at_env_0"] = cam_gap < 1e-3
        seg.lead_in()
        move_rows = []
        prev_wp = pose_of(args_cli.waypoints[0])
        for level in args_cli.waypoints[1:]:
            wp = pose_of(level)
            start = len(seg.q)
            arm_action = ((wp - term._offset) / term._scale).expand(n, -1).clone()
            for _ in range(dwell):
                seg.step(arm_action)
            got = term.raw_actions * term._scale + term._offset
            checks["waypoints_reach_the_arm"] &= float((got - wp).abs().max()) <= args_cli.target_tol
            Q = torch.stack(seg.q[start:])  # steps x envs x joints
            V = torch.stack(seg.v[start:])
            d = wp - prev_wp
            moving = d.abs() > 2.0 * args_cli.settle_band
            # along each joint's move: how far past the waypoint it went; when every joint is inside the band for good
            past = (torch.sign(d) * (Q - wp))[:, :, moving]
            overrun = past.clamp(min=0.0).amax(dim=(0, 2))
            outside = ((Q - wp).abs() > args_cli.settle_band).any(dim=2)
            last_out = torch.where(outside, torch.arange(1, dwell + 1, device=dev).unsqueeze(1), 0).max(dim=0).values
            settled = last_out < dwell
            settle_s = (last_out[settled] + 1).float() * dt
            inside_first = (~outside).float().argmax(dim=0)
            arrived = (~outside).any(dim=0)
            arrive_speed = V[inside_first.clamp(max=dwell - 1), torch.arange(n, device=dev)][arrived]
            row = {
                "to_level": level,
                "largest_joint_move_rad": round(float(d.abs().max()), 3),
                "overrun_rad_p50_p90": q50_90(overrun),
                "settled_worlds": int(settled.sum()),
                "settled_after_s_p50_p90": q50_90(settle_s) if settled.any() else None,
                "loop_speed_at_arrival_m_s_p50_p90": q50_90(arrive_speed) if arrived.any() else None,
                "loop_speed_peak_m_s_p50_p90": q50_90(V.max(dim=0).values),
                "filmed_world": {
                    "overrun_rad": round(float(overrun[0]), 4),
                    "settled_after_s": round(float((last_out[0] + 1) * dt), 3) if bool(settled[0]) else None,
                    "loop_speed_peak_m_s": round(float(V[:, 0].max()), 4),
                },
            }
            move_rows.append(row)
            print(f"[footage] {args_cli.tag}: to L{level}: {row}", flush=True)
            prev_wp = wp
        row = {**seg.common(), "moves": move_rows}
        segments.append(row)
        print(f"[footage] {args_cli.tag}: waypoints: { {k: v for k, v in row.items() if k != 'moves'} }", flush=True)

        # the noise: the start pose plus a fresh draw every control step
        for sigma in args_cli.noise_stds:
            seg = Segment(f"noise {sigma:g}", args_cli.noise_level)
            seg.lead_in()
            start = len(seg.p)
            noise = sigma * torch.randn(hold, n, n_arm, generator=gen)
            for k in range(hold):
                seg.step(noise[k].to(dev))
            P = torch.stack(seg.p[start:])
            V = torch.stack(seg.v[start:])
            row = {
                **seg.common(),
                "noise_std": sigma,
                "loop_wander_mm_p50_p90": [
                    round(1e3 * x, 1) for x in q50_90(torch.linalg.vector_norm(P - seg.p0, dim=-1).max(dim=0).values)
                ],
                "loop_speed_rms_m_s_p50_p90": q50_90(V.square().mean(dim=0).sqrt()),
            }
            row["filmed_world"]["loop_speed_rms_m_s"] = round(float(V[:, 0].square().mean().sqrt()), 4)
            segments.append(row)
            print(f"[footage] {args_cli.tag}: {row}", flush=True)

        law = {
            "cmd_vel_cap": float(term.cfg.cmd_vel_cap),
            "cmd_acc_cap": float(term.cfg.cmd_acc_cap),
            "cmd_lead": float(term.cfg.cmd_lead),
            "goal_time_periods": [float(x) for x in term.cfg.goal_time_periods],
        }
        steps_filmed = len(trace["segment"])
        env.close()
        clips = sorted(os.listdir(clip_dir)) if os.path.isdir(clip_dir) else []
        checks["one_clip_of_every_step"] = len(clips) == 1 and steps_filmed == total
        video = os.path.join(args_cli.out_dir, f"{args_cli.tag}.mp4")
        if len(clips) == 1:
            shutil.move(os.path.join(clip_dir, clips[0]), video)
            shutil.rmtree(clip_dir, ignore_errors=True)
        out = {
            "tag": args_cli.tag,
            "law": law,
            "step_dt": dt,
            "steps": steps_filmed,
            "lead_in_steps": lead,
            "dwell_steps": dwell,
            "hold_steps": hold,
            "waypoints": args_cli.waypoints,
            "noise_level": args_cli.noise_level,
            "noise_stds": args_cli.noise_stds,
            "commands_sha256": digest.hexdigest(),
            "video": video,
            "segments": segments,
            "filmed_world_trace": trace,
            "checks": checks,
            "pass": all(checks.values()),
        }
        with open(os.path.join(args_cli.out_dir, f"{args_cli.tag}.json"), "w") as f:
            json.dump(out, f)
        print(
            f"[footage] {args_cli.tag}: law {law} commands {out['commands_sha256'][:12]} steps {steps_filmed}",
            flush=True,
        )
        print(f"[footage] {args_cli.tag}: checks: {checks}", "ALL PASS" if out["pass"] else "FAIL", flush=True)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
