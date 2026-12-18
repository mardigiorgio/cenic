# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does the cutting board stand in its rack slot?

Spawns the board task with the arm held at home (zero actions command the default pose), steps the physics, and
reports the board's state against its spawn and the slot: drift along X and Y, the drop onto the wires, the lean of
its height axis from vertical, and whether its center stays between the slot's two wire loops. When the rack is a
free body, its own drift and tilt on the table are reported and gated too. A board that tunnels
through the tray or the wires, topples, or is ejected fails; one that settles a few mm and leans onto a wire passes.

    ./isaaclab.sh -p scripts/probes/probe_board_settle.py --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import math
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-BoardPick-Trossen-Play-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seconds", type=float, default=3.0)
parser.add_argument("--max_lean_deg", type=float, default=10.0)
parser.add_argument("--max_drift_m", type=float, default=0.01)
parser.add_argument("--max_drop_m", type=float, default=0.005)
parser.add_argument("--max_rack_drift_m", type=float, default=0.005)
parser.add_argument("--max_rack_tilt_deg", type=float, default=1.0)
parser.add_argument(
    "--kick_rack",
    type=float,
    default=0.0,
    help="After the settle, set the rack moving along +X at this speed [m/s] and report how far it slides: a free body slides and friction stops it, a static or kinematic one does not move.",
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

    from isaaclab_tasks.contrib.trossen_lbm.geometry import check_geometry
    from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import (
        BOARD_RACK_POS as RACK_POS,
    )
    from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import (
        BOARD_RACK_YAW_DEG,
        BOARD_SIZE,
        BOARD_SLOT_IN_RACK,
        BOARD_SPAWN,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        # Only the nominal scene at home can be compared to the authored
        # slot. Training can move the rack, vary the material or start mid-lift.
        for name in vars(env_cfg.events):
            if name != "reset_all":
                setattr(env_cfg.events, name, None)
        env_cfg.curriculum = None
        apply_solver_choice(env_cfg, args_cli.solver)
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        obj = u.scene["object"]
        env.reset()
        geometry = check_geometry(u.scene)
        origins = u.scene.env_origins
        spawn = torch.tensor(BOARD_SPAWN, device=u.device)
        zero = torch.zeros(n, u.action_manager.total_action_dim, device=u.device)
        steps = int(round(args_cli.seconds / u.step_dt))
        reset = torch.zeros(n, dtype=torch.bool, device=u.device)
        with torch.inference_mode():
            for _ in range(steps):
                _, _, terminated, truncated, _ = env.step(zero)
                reset |= terminated | truncated
            pos = obj.data.root_pos_w.torch - origins
            quat = obj.data.root_quat_w.torch
            rack = u.scene.rigid_objects.get("rack")
            if rack is not None:
                rack_pos = rack.data.root_pos_w.torch - origins
                rack_up = quat_apply(
                    rack.data.root_quat_w.torch, torch.tensor([0.0, 0.0, 1.0], device=u.device).expand(n, 3)
                )
        up = quat_apply(quat, torch.tensor([0.0, 0.0, 1.0], device=u.device).expand(n, 3))
        lean = torch.rad2deg(torch.acos(up[:, 2].clamp(-1.0, 1.0)))
        d = pos - spawn
        finite = torch.isfinite(pos).all(dim=1) & torch.isfinite(quat).all(dim=1)
        # the slot: between the wire loops at rack-frame y = 0.010 and 0.034, read in the authored rack frame
        yaw = math.radians(BOARD_RACK_YAW_DEG)
        dx, dy = pos[:, 0] - RACK_POS[0], pos[:, 1] - RACK_POS[1]
        y_rack = -math.sin(yaw) * dx + math.cos(yaw) * dy
        in_slot = (y_rack > 0.010) & (y_rack < 0.034)
        ok = (
            finite
            & ~reset
            & in_slot
            & (lean < args_cli.max_lean_deg)
            & (d[:, 0].abs() < args_cli.max_drift_m)
            & (d[:, 1].abs() < args_cli.max_drift_m)
            & (d[:, 2] > -args_cli.max_drop_m - 0.001)
            & (d[:, 2] < args_cli.max_drop_m)
        )
        rack_res = {}
        if rack is not None and args_cli.kick_rack > 0.0:
            with torch.inference_mode():
                before = (rack.data.root_pos_w.torch - origins).clone()
                vel = torch.zeros(n, 6, device=u.device)
                vel[:, 0] = args_cli.kick_rack
                rack.write_root_velocity_to_sim(vel)
                for _ in range(int(round(1.0 / u.step_dt))):
                    env.step(zero)
                slid = (rack.data.root_pos_w.torch - origins - before)[:, 0]
                speed_after = rack.data.root_lin_vel_w.torch[:, 0].abs()
            rack_res_kick = {
                "kick_m_s": args_cli.kick_rack,
                "kick_slide_m_median": float(slid.median()),
                "kick_speed_after_1s_max": float(speed_after.max()),
            }
        else:
            rack_res_kick = {}
        if rack is not None:
            rd = rack_pos - torch.tensor(RACK_POS, device=u.device)
            rack_tilt = torch.rad2deg(torch.acos(rack_up[:, 2].clamp(-1.0, 1.0)))
            rack_ok = (
                (rd[:, :2].norm(dim=1) < args_cli.max_rack_drift_m)
                & (rd[:, 2].abs() < args_cli.max_rack_drift_m)
                & (rack_tilt < args_cli.max_rack_tilt_deg)
            )
            ok = ok & rack_ok & torch.isfinite(rack_pos).all(dim=1)
            rack_res = {
                "rack_free_body": True,
                "rack_mass_kg": float(rack.data.default_mass.torch[0].sum()),
                "rack_drift_xy_m_max": float(rd[:, :2].norm(dim=1).max()),
                "rack_dz_m_median": float(rd[:, 2].median()),
                "rack_tilt_deg_max": float(rack_tilt.max()),
            }
        res = {
            "task": args_cli.task,
            "solver": args_cli.solver,
            "worlds": n,
            "seconds": steps * float(u.step_dt),
            "board_size_m": list(BOARD_SIZE),
            "board_mass_kg": float(obj.data.default_mass.torch[0].sum()) if hasattr(obj.data, "default_mass") else None,
            "slot_in_rack": list(BOARD_SLOT_IN_RACK),
            **geometry,
            "finite_worlds": int(finite.sum()),
            "reset_worlds": int(reset.sum()),
            "in_slot_worlds": int(in_slot.sum()),
            "drift_x_m_max": float(d[:, 0].abs().max()),
            "drift_y_m_max": float(d[:, 1].abs().max()),
            "drop_z_m_median": float(d[:, 2].median()),
            "lean_deg_median": float(lean.median()),
            "lean_deg_max": float(lean.max()),
            **rack_res,
            **rack_res_kick,
            "pass_worlds": int(ok.sum()),
            "pass": bool(ok.all()),
        }
        for k, v in res.items():
            print(f"[board-settle] {k}: {v}")
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(res, f, indent=1)
        env.close()
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
