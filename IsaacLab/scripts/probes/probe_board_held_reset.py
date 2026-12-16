# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The board pick's held starts through the training config, every randomization on.

The board pick (IsaacContrib-BoardPick-Trossen-v0) with ``reset_held_start`` selecting every env and sampling all
levels of the shipped start file (its curriculum off). After the reset, per env: the start records (held start set,
pre-grasp bank start cleared), the level (the start whose board pose is nearest), the action-anchor observation and
the distance of the zero-action joint target from the start pose. Then ``--hold_s`` of zero arm
action (which holds the start pose; ``--noise`` adds a random arm action every step, as an exploring policy does) with
the binary gripper commanded closed (or, with ``--gripper_noise``, given zero-mean random actions, as a policy whose
gripper output is still zero does), counting the gripper's changes of state and recording any env that terminates; at the
end, per level: the clamp gate, the board's drop from its start height and its in-plane tilt, the rack's tilt and
shift, the arm's drift from the start pose, and how many envs latched the task's success.

    ./isaaclab.sh -p scripts/probes/probe_board_held_reset.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-BoardPick-Trossen-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=112)
parser.add_argument("--hold_s", type=float, default=2.5)
parser.add_argument("--noise", type=float, default=0.0, help="std of a random arm action added every step of the hold")
parser.add_argument(
    "--gripper_noise",
    type=float,
    default=None,
    help="gripper actions drawn with this std around zero instead of the close command",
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

    from isaaclab.utils.math import quat_apply

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import BOARD_HELD_STARTS_PATH
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with open(BOARD_HELD_STARTS_PATH) as f:
        starts = json.load(f)
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum.grow_held = None
        env_cfg.events.reset_held_start.params["fraction"] = 1.0
        env_cfg.events.reset_held_start.params["trajectory"] = starts
        env_cfg.episode_length_s = 600.0
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        print("[board-held-reset] reset event order:", u.event_manager.active_terms["reset"], flush=True)
        robot, obj, rack = u.scene["robot"], u.scene["object"], u.scene["rack"]
        origins = u.scene.env_origins
        am = u.action_manager
        arm_ids = robot.find_joints(list(am.get_term("arm_action")._joint_names), preserve_order=True)[0]
        names = list(am.active_terms)
        dims = am.action_term_dim
        grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
        ex = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
        ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)

        env.reset()
        obj_p = obj.data.root_pos_w.torch - origins
        start_p = torch.tensor([st["object_pose"][:3] for st in starts], device=dev)
        level = torch.tensor([st["level"] for st in starts], device=dev)[torch.cdist(obj_p, start_p).argmin(dim=1)]
        z0 = obj_p[:, 2].clone()
        q0 = robot.data.joint_pos.torch[:, arm_ids].clone()
        held_flag = getattr(u, "_held_started")
        bank_flag = getattr(u, "_bank_started", torch.zeros_like(held_flag))
        out = {
            "held_started_all": bool(held_flag.all()),
            "bank_started_any": bool(bank_flag.any()),
            "board_to_start_max_m": float(torch.cdist(obj_p, start_p).min(dim=1).values.max()),
        }
        anchor = std.arm_action_anchor(u)
        target = am.get_term("arm_action")._offset
        out["anchor_abs_max"] = float(anchor.abs().max())
        out["zero_action_target_to_start_max_rad"] = float((target - q0).abs().max())
        print("[board-held-reset] after reset:", out, flush=True)

        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, grip_cols] = -1.0
        died = torch.zeros(n, dtype=torch.bool, device=dev)
        success = u.command_manager.get_term("object_pose")._succeeded
        ever = torch.zeros(n, dtype=torch.bool, device=dev)
        arm_cols = slice(sum(dims[: names.index("arm_action")]), sum(dims[: names.index("arm_action") + 1]))
        grip = am.get_term("gripper_action")
        state_prev = grip._closed.clone().squeeze(1)
        toggles = torch.zeros(n, device=dev)
        for _ in range(int(round(args_cli.hold_s / u.step_dt))):
            if args_cli.noise > 0.0:
                act[:, arm_cols] = args_cli.noise * torch.randn(n, arm_cols.stop - arm_cols.start, device=dev)
            if args_cli.gripper_noise is not None:
                act[:, grip_cols] = args_cli.gripper_noise * torch.randn(
                    n, grip_cols.stop - grip_cols.start, device=dev
                )
            _, _, term, trunc, _ = env.step(act)
            state = grip._closed.squeeze(1)
            toggles += (state != state_prev).float()
            state_prev = state.clone()
            died |= term | trunc
            ever |= success & ~died
        held = std.object_held(u, "pad_object_contact", 0.01, "clamp") > 0.5
        drop = z0 - (obj.data.root_pos_w.torch - origins)[:, 2]
        tilt = torch.asin(quat_apply(obj.data.root_quat_w.torch, ex)[:, 2].clamp(-1.0, 1.0)).abs()
        rp = rack.data.root_pos_w.torch - origins
        rack_tilt = torch.acos(quat_apply(rack.data.root_quat_w.torch, ez)[:, 2].clamp(-1.0, 1.0))
        rack_shift = torch.linalg.vector_norm(rp[:, :2] - rack.data.default_root_state.torch[:, :2], dim=-1)
        drift = (robot.data.joint_pos.torch[:, arm_ids] - q0).abs().max(dim=1).values
        out["gripper_state_changes_per_s_mean"] = round(float(toggles.mean()) / args_cli.hold_s, 3)
        print(
            f"[board-held-reset] gripper state changes per second (mean over envs): {out['gripper_state_changes_per_s_mean']}",
            flush=True,
        )
        per_level = {}
        for lv in sorted(set(level.tolist())):
            m = (level == lv) & ~died
            row = {
                "envs": int((level == lv).sum()),
                "terminated": int(((level == lv) & died).sum()),
                "held": int((held & m).sum()),
            }
            if m.any():
                row.update(
                    board_drop_max_m=round(float(drop[m].max()), 4),
                    board_tilt_max_rad=round(float(tilt[m].max()), 4),
                    rack_tilt_max_rad=round(float(rack_tilt[m].max()), 4),
                    rack_shift_max_m=round(float(rack_shift[m].max()), 4),
                    arm_drift_max_rad=round(float(drift[m].max()), 4),
                    success_latched=int((ever & m).sum()),
                )
            per_level[lv] = row
            print(f"[board-held-reset] L{lv}: {row}", flush=True)
        out["hold"] = per_level
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(out, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
