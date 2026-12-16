# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rig's reach trial, run in the sim: same export, same deploy loop, for a side-by-side comparison.

One env starts at the home pose with the randomization off; every control step the deploy runtime
reads the joint positions and the velocity the rig loop feeds (position difference over the period),
produces the targets, the deploy rate limit caps them from the measured position, and the sim arm
receives them. Writes t, q_j0..5, sent_j0..5 per control step (the rig trial log's columns).

  python scripts/probes/probe_reach_sim_trial.py --export <dir> --cap 0.5 --out <csv> physics=newton
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--export", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--cap", type=float, default=0.5, help="deploy rate limit, rad/s per arm joint")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--seconds", type=float, default=6.0)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")

from isaaclab.app import AppLauncher  # noqa: E402

simulation_app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
from vision_student_runtime import RateLimit, VisionStudentRuntime  # noqa: E402


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    env_cfg.seed = 11
    apply_solver_choice(env_cfg, args_cli.solver)
    env_cfg.observations.policy.enable_corruption = False
    for name in list(vars(env_cfg.events).keys()):
        if not name.startswith("_") and name != "reset_all":
            setattr(env_cfg.events, name, None)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    rt = VisionStudentRuntime(args_cli.export, device="cpu")
    spec = rt.spec
    joint_ids = [robot.find_joints(n)[0][0] for n in spec["joints"]["names"]]
    period = 1.0 / float(spec["control_hz"])
    lim = RateLimit([args_cli.cap] * 6 + [None, None], period)
    env.reset()
    rows, q_prev = [], None
    with torch.inference_mode():
        for k in range(int(round(args_cli.seconds / period))):
            q = robot.data.joint_pos.torch[0, joint_ids].cpu().numpy()
            qd = np.zeros_like(q) if q_prev is None else (q - q_prev) / period
            q_prev = q
            out = rt.step({}, q, qd)
            target = lim(np.concatenate([out["arm_targets"], out["gripper_targets"]]), q)
            if spec["actions"]["arm"].get("relative_step", 0.0) > 0.0:
                # relative actions: the env integrates the raw action exactly as the runtime did
                arm_raw = np.asarray(out["raw_action"][:6])
            else:
                arm_raw = (target[:6] - np.array(spec["actions"]["arm"]["offset"])) / np.array(
                    spec["actions"]["arm"]["scale"]
                )
            grip_raw = (target[6:8] - np.array(spec["actions"]["gripper"]["offset"])) / np.array(
                spec["actions"]["gripper"]["scale"]
            )
            env.step(torch.as_tensor(np.concatenate([arm_raw, grip_raw])[None], dtype=torch.float32, device=u.device))
            q_after = robot.data.joint_pos.torch[0, joint_ids].cpu().numpy()
            row = {"t": (k + 1) * period}
            row.update({f"q_j{j}": float(q_after[j]) for j in range(6)})
            row.update({f"sent_j{j}": float(target[j]) for j in range(6)})
            rows.append(row)
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args_cli.out, index=False)
    print(f"[sim-trial] {len(rows)} steps -> {args_cli.out}", flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    sys.exit(rc)
