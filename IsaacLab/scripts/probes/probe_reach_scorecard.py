# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Will an exported reach policy break the rig? Per-joint scorecard in the training world.

Rolls the exported policy (policy.pt + spec.json through the deploy runtime, so it is the deterministic
policy the rig runs) in the reach env for one episode, once under the training randomization and once
with it switched off, and reports per arm joint:

* the peak joint speed and the fraction of steps above the controller's velocity fault limit (the
  firmware idles the arm the moment a joint exceeds it) and above half of it;
* the direction-flip rate of the policy's raw action (the dithering signature);
and per episode the fingertip distance to the target at the end and the fraction of envs within the
reach tolerance. A policy passes when no step exceeds the fault limit, every peak stays under the
SPEED_FRACTION of it, the flip rate stays under FLIP_MAX on every joint, and every env arrives.

  python scripts/probes/probe_reach_scorecard.py --export <dir> --out <json> physics=newton
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--export", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument(
    "--deploy_cap",
    type=float,
    default=0.0,
    help="also score the rig's deploy loop: targets rate-limited to this rad/s from the measured position",
)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")

from isaaclab.app import AppLauncher  # noqa: E402

simulation_app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_slide.reach_cfg import REACH_TARGET, REACH_TOL  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
from vision_student_runtime import RateLimit, VisionStudentRuntime  # noqa: E402

# the controller's own velocity fault limits (get_joint_limits, firmware 1.9.1), joints 0..5
FAULT_LIMIT = np.array([6.2832, 6.2832, 6.2832, 9.4248, 9.4248, 9.4248])
SPEED_FRACTION = 0.5
FLIP_MAX = 0.25
# Fingertip clearance over the sim table top (env z), and the lowest clearance a passing policy may reach.
TABLE_TOP_Z = 0.02
MIN_CLEARANCE = 0.06


def run(randomized: bool, deploy_cap: float = 0.0) -> dict:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 11
    apply_solver_choice(env_cfg, args_cli.solver)
    env_cfg.observations.policy.enable_corruption = False
    if not randomized:
        for name in list(vars(env_cfg.events).keys()):
            if not name.startswith("_") and name != "reset_all":  # keep the reset to the home pose
                setattr(env_cfg.events, name, None)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    rts = [VisionStudentRuntime(args_cli.export, device="cpu") for _ in range(u.num_envs)]
    spec = rts[0].spec
    joint_ids = [robot.find_joints(n)[0][0] for n in spec["joints"]["names"]]
    period = 1.0 / float(spec["control_hz"])
    limiters = (
        [RateLimit([deploy_cap] * 6 + [None, None], period) for _ in range(u.num_envs)] if deploy_cap > 0 else None
    )
    env.reset()
    raws, qds, early, ee_z = [], [], [], []
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            q = robot.data.joint_pos.torch[:, joint_ids].cpu().numpy()
            qd = robot.data.joint_vel.torch[:, joint_ids].cpu().numpy()
            targets, step_raw = [], []
            for i, r in enumerate(rts):
                out = r.step({}, q[i], qd[i])
                step_raw.append(out["raw_action"][:6])
                t_i = np.concatenate([out["arm_targets"], out["gripper_targets"]])
                targets.append(limiters[i](t_i, q[i]) if limiters else t_i)
            targets = np.array(targets)
            if spec["actions"]["arm"].get("relative_step", 0.0) > 0.0:
                # relative actions: the env integrates the raw action exactly as the runtime did
                arm_raw = np.array(step_raw)
            else:
                arm_raw = (targets[:, :6] - np.array(spec["actions"]["arm"]["offset"])) / np.array(
                    spec["actions"]["arm"]["scale"]
                )
            grip_raw = (targets[:, 6:8] - np.array(spec["actions"]["gripper"]["offset"])) / np.array(
                spec["actions"]["gripper"]["scale"]
            )
            action = torch.as_tensor(np.concatenate([arm_raw, grip_raw], axis=1), dtype=torch.float32, device=u.device)
            env.step(action)
            raws.append(np.array(step_raw))
            qds.append(robot.data.joint_vel.torch[:, joint_ids[:6]].cpu().numpy())
            ee_z.append((u.scene["ee_frame"].data.target_pos_w[:, 0, 2] - u.scene.env_origins[:, 2]).cpu().numpy())
            if len(early) < 12:  # env 0, the first steps: where the arm was, what it was sent, how fast it then moved
                early.append(
                    {
                        "q": q[0, :6].round(3).tolist(),
                        "target": targets[0, :6].round(3).tolist(),
                        "raw": np.array(step_raw)[0].round(2).tolist(),
                        "qd_after": qds[-1][0].round(2).tolist(),
                    }
                )
        ee = u.scene["ee_frame"].data.target_pos_w[:, 0, :] - u.scene.env_origins
        d = torch.linalg.vector_norm(ee - torch.tensor(REACH_TARGET, device=ee.device), dim=-1).cpu().numpy()
    env.close()
    raws, qds = np.array(raws), np.abs(np.array(qds))  # (T, N, 6)
    d_raw = np.diff(raws, axis=0)
    flips = (np.sign(d_raw[1:]) * np.sign(d_raw[:-1]) < 0).mean(axis=(0, 1))
    peak = qds.max(axis=(0, 1))
    t_peak = qds.max(axis=1).argmax(axis=0) / float(spec["control_hz"])
    over_fault = (qds > FAULT_LIMIT).mean(axis=(0, 1))
    over_half = (qds > SPEED_FRACTION * FAULT_LIMIT).mean(axis=(0, 1))
    res = {
        "peak_speed_rad_s": peak.tolist(),
        "peak_time_s": t_peak.tolist(),
        "frac_steps_over_fault_limit": over_fault.tolist(),
        "frac_steps_over_half_limit": over_half.tolist(),
        "raw_action_flip_rate": flips.tolist(),
        "final_dist_m_mean": float(d.mean()),
        "final_dist_m_max": float(d.max()),
        "arrived_frac": float((d < REACH_TOL).mean()),
        "min_clearance_m": float(np.min(ee_z) - TABLE_TOP_Z),
        "first_steps_env0": early,
    }
    res["pass"] = bool(
        (over_fault == 0).all()
        and (peak < SPEED_FRACTION * FAULT_LIMIT).all()
        and (flips < FLIP_MAX).all()
        and res["arrived_frac"] == 1.0
        and res["min_clearance_m"] >= MIN_CLEARANCE
    )
    return res


def main() -> int:
    report = {
        "export": os.path.abspath(args_cli.export),
        "solver": args_cli.solver,
        "fault_limit": FAULT_LIMIT.tolist(),
        "speed_fraction": SPEED_FRACTION,
        "flip_max": FLIP_MAX,
    }
    conds = [("training_dr", True, 0.0), ("nominal", False, 0.0)]
    if args_cli.deploy_cap > 0:
        conds.append((f"deploy_cap_{args_cli.deploy_cap:g}", True, args_cli.deploy_cap))
    for name, randomized, cap in conds:
        r = run(randomized, cap)
        report[name] = r
        print(f"[score] {name:11s} pass={r['pass']}", flush=True)
        print("[score]   peak speed rad/s   " + " ".join(f"{v:5.2f}" for v in r["peak_speed_rad_s"]), flush=True)
        print("[score]   at time s          " + " ".join(f"{v:5.2f}" for v in r["peak_time_s"]), flush=True)
        print(
            "[score]   over fault limit   " + " ".join(f"{v:5.3f}" for v in r["frac_steps_over_fault_limit"]),
            flush=True,
        )
        print(
            "[score]   over half limit    " + " ".join(f"{v:5.3f}" for v in r["frac_steps_over_half_limit"]), flush=True
        )
        print("[score]   action flip rate   " + " ".join(f"{v:5.2f}" for v in r["raw_action_flip_rate"]), flush=True)
        print(
            f"[score]   final dist mean/max {r['final_dist_m_mean']:.3f}/{r['final_dist_m_max']:.3f} m, arrived {r['arrived_frac']:.2f}, "
            f"lowest fingertip {r['min_clearance_m']:.3f} m over the table",
            flush=True,
        )
    report["pass"] = bool(report["training_dr"]["pass"] and report["nominal"]["pass"])
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"[score] PASS={report['pass']} -> {args_cli.out}", flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    sys.exit(rc)
