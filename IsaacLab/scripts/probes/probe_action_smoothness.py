# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How smooth is a policy's action sequence in its own training world?

Rolls an exported policy (policy.pt + spec.json, through the deploy runtime, so it is the
deterministic policy the rig runs) in the sim, records the raw action and the joint targets
per control step, and reports the per-step change and the direction-flip rate per joint,
plus the fraction of the action's power above 5 Hz. A sequence that flips direction on
most steps will not play well on hardware whatever the dynamics do.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_action_smoothness.py \\
      --export to_rig/reach_test --label v3 physics=newton
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-Reach-Trossen-Teacher-v0")
parser.add_argument("--export", type=str, required=True)
parser.add_argument("--label", type=str, default="")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--steps", type=int, default=180)
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
from vision_student_runtime import VisionStudentRuntime  # noqa: E402


def main() -> int:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 5
    apply_solver_choice(env_cfg, "icf")
    env_cfg.observations.policy.enable_corruption = False
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    rts = [VisionStudentRuntime(args_cli.export, device="cpu") for _ in range(u.num_envs)]
    spec = rts[0].spec
    joint_ids = [robot.find_joints(n)[0][0] for n in spec["joints"]["names"]]
    env.reset()
    raws, tgts = [], []
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            q = robot.data.joint_pos.torch[:, joint_ids].cpu().numpy()
            qd = robot.data.joint_vel.torch[:, joint_ids].cpu().numpy()
            outs = [r.step({}, q[i], qd[i]) for i, r in enumerate(rts)]
            raw = np.array([o["raw_action"] for o in outs])
            raws.append(raw[:, :6])
            tgts.append(np.array([o["arm_targets"] for o in outs]))
            env.step(torch.as_tensor(raw, dtype=torch.float32, device=u.device))
    env.close()
    raws, tgts = np.array(raws), np.array(tgts)  # (T, N, 6)
    d_raw = np.diff(raws, axis=0)
    d_tgt = np.diff(tgts, axis=0)
    flips = (np.sign(d_raw[1:]) * np.sign(d_raw[:-1]) < 0).mean((0, 1))
    spec_hi = []
    for j in range(6):
        x = raws[:, :, j] - raws[:, :, j].mean(0)
        f = np.fft.rfftfreq(x.shape[0], d=1 / 30)
        p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(1)
        spec_hi.append(p[f > 5.0].sum() / max(p.sum(), 1e-12))
    tag = f" {args_cli.label}" if args_cli.label else ""
    print(
        f"[smooth]{tag} raw action: mean |delta| per step " + " ".join(f"{v:.3f}" for v in np.abs(d_raw).mean((0, 1)))
    )
    print(f"[smooth]{tag} raw action: direction flips (frac of steps) " + " ".join(f"{v:.2f}" for v in flips))
    print(f"[smooth]{tag} raw action: power above 5 Hz (frac) " + " ".join(f"{v:.2f}" for v in spec_hi))
    print(
        f"[smooth]{tag} joint target: mean |delta| rad per step "
        + " ".join(f"{v:.4f}" for v in np.abs(d_tgt).mean((0, 1)))
        + "  (caps allow 0.017 0.017 0.017 0.025 0.025 0.025)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
