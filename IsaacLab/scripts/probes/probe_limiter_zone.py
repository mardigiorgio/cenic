# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The command limiter's slow zone: the speed cap as the wrist nears the goal branch.

The rig-standard hang from the table starts (no start banks), with S2R_HANG_SLOW_ZONE set. The arm is commanded to its
home pose for ``--away_s``, which takes the wrist well outside the zone at the limiter's full cap, and then to the
recorded at-the-branch pose (level 0 of the held starts), so the wrist comes in at the full cap and crosses the zone
from outside ``far`` to inside ``near``. Each control step the probe
reads, before the step, the wrist's distance to the zone's centre (the simulator's body position against the cfg's
point) and the joints, and after it the limiter's command.

Checks, against the zone's statement and not against the limiter's code:
  1. no command move is larger than cap x period x f(distance), f = fraction inside ``near``, 1 beyond ``far``,
     linear in between, on every step whose command ends short of the lead bound (at the bound the command follows
     the joints, whatever moved them);
  2. the cap is reached: outside ``far`` the largest move is cap x period, inside ``near`` it is fraction x cap x
     period (a limiter that ignored the zone fails the second, one that slowed everywhere fails the first);
  3. the command never leads the joints it was computed from by more than ``cmd_lead``;
  4. the joints follow: over the steps at which a world has been inside ``near`` for ``--settle_s``, the 99th
     percentile of every joint's speed is at most ``--speed_slack`` x fraction x cap (a joint released from a
     contact can be faster for a step; the largest is reported);
  5. the worlds do cross: every world gets beyond ``far`` and ends inside ``near``.

A world whose episode ends on the way (the bare hand can knock the tree over) is left out from that step on; at least
half must remain.

    S2R_HANG_SLOW_ZONE=0.20,0.26,0.33 ./isaaclab.sh -p scripts/probes/probe_limiter_zone.py --solver icf physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seconds", type=float, default=8.0, help="of the move to the branch")
parser.add_argument("--away_s", type=float, default=2.0, help="of the move to the home pose before it")
parser.add_argument("--speed_slack", type=float, default=1.25, help="allowed ratio of the inside speed to its bound")
parser.add_argument("--settle_s", type=float, default=0.5, help="time inside the zone before the joints are checked")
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

    from isaaclab_tasks.contrib.trossen_mug_tree import trossen_sim2real_cfg as tree_cfg
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    if tree_cfg.HANG_SLOW_ZONE is None:
        print("[limiter-zone] set S2R_HANG_SLOW_ZONE", flush=True)
        return 2
    near, far, fraction = tree_cfg.HANG_SLOW_ZONE[:3]
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.episode_length_s = 600.0
        env_cfg.events.reset_arm_grasp_bank.params["bank_fraction"] = 0.0
        if getattr(env_cfg.events, "reset_held_start", None) is not None:
            env_cfg.events.reset_held_start.params["fraction"] = 0.0
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        robot = u.scene["robot"]
        am = u.action_manager
        term = am.get_term("arm_action")
        cfg = term.cfg
        arm_ids = robot.find_joints(list(term._joint_names), preserve_order=True)[0]
        wrist = robot.find_bodies(cfg.cmd_zone_body)[0][0]
        centre = torch.tensor(cfg.cmd_zone_point, device=dev)
        names = list(am.active_terms)
        dims = am.action_term_dim
        arm_cols = slice(sum(dims[: names.index("arm_action")]), sum(dims[: names.index("arm_action") + 1]))
        grip_cols = slice(sum(dims[: names.index("gripper_action")]), sum(dims[: names.index("gripper_action") + 1]))
        dt = float(u.step_dt)
        cap_move = cfg.cmd_vel_cap * dt
        env.reset()
        at_branch = next(st for st in tree_cfg._HANG_HELD_STARTS if st["level"] == 0)["pose"]
        q_des = torch.tensor([at_branch[nm] for nm in term._joint_names], device=dev).repeat(n, 1)
        act = torch.zeros(n, am.total_action_dim, device=dev)
        act[:, arm_cols] = (q_des - term._offset) / term._scale
        act[:, grip_cols] = 1.0

        def wrist_pos():
            return robot.data.body_pos_w.torch[:, wrist] - u.scene.env_origins

        dist, moves, leads, speed, live, per_joint = [], [], [], [], [], []
        cmd_prev = robot.data.joint_pos.torch[:, arm_ids].clone()
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        away_steps = int(round(args_cli.away_s / dt))
        act_away = act.clone()
        act_away[:, arm_cols] = (robot.data.default_joint_pos.torch[:, arm_ids] - term._offset) / term._scale
        for k in range(away_steps + int(round(args_cli.seconds / dt))):
            if k < away_steps:
                act_k = act_away
            else:
                act_k = act
            q = robot.data.joint_pos.torch[:, arm_ids].clone()
            p = wrist_pos().clone()
            _, _, terminated, truncated, _ = env.step(act_k)
            cmd = term._cmd.clone()
            dist.append(torch.linalg.norm(p - centre, dim=1))
            moves.append((cmd - cmd_prev).abs().max(dim=1).values)
            leads.append((cmd - q).abs().max(dim=1).values)
            live.append(alive.clone())
            alive &= ~(terminated | truncated)
            # a world that just reset stands at its start again: its joints did not travel there
            per_joint.append((robot.data.joint_pos.torch[:, arm_ids] - q).abs() / dt * alive[:, None])
            speed.append(per_joint[-1].max(dim=1).values)
            cmd_prev = cmd
        D, M, L, V, A = (torch.stack(x) for x in (dist, moves, leads, speed, live))
        away = ((D - near) / (far - near)).clamp(0.0, 1.0)
        allowed = cap_move * (fraction + (1.0 - fraction) * away)
        lead_allowed = torch.full_like(away, cfg.cmd_lead)
        outside, inside = (far <= D) & A, (near >= D) & A
        # steps at which a world has been inside the zone for settle_s without a break
        run = torch.zeros_like(D)
        for t in range(D.shape[0]):
            run[t] = torch.where(inside[t], (run[t - 1] if t else 0.0) + dt, torch.zeros_like(run[t]))
        settled = run >= args_cli.settle_s
        L = torch.where(A, L, torch.zeros_like(L))
        # at the lead bound the command's move is the joints' own
        free = A & (cfg.cmd_lead - 1e-6 > L)
        M = torch.where(free, M, torch.zeros_like(M))
        outside, inside = outside & free, inside & free
        allowed_all, lead_all = allowed, lead_allowed
        kept = A[-1]
        tol = 1e-5
        three = torch.tensor([0.5, 0.99, 1.0], device=dev)
        report = {
            "zone": [near, far, fraction],
            "cap_move_rad": cap_move,
            "steps_outside_between_inside": [int(outside.sum()), int((~outside & ~inside).sum()), int(inside.sum())],
            "worlds_kept": int(kept.sum()),
            "steps_at_the_lead_bound": int((A & ~free).sum()),
            "distance_farthest_min": float(D.max(dim=0).values[kept].min()) if kept.any() else None,
            "distance_end_max": float(D[-1][kept].max()) if kept.any() else None,
            "distance_end_min": float(D[-1][kept].min()) if kept.any() else None,
            "worst_move_over_allowed_rad": float((M - allowed_all).max()),
            "largest_move_outside_rad": float(M[outside].max()) if outside.any() else None,
            "largest_move_inside_rad": float(M[inside].max()) if inside.any() else None,
            "worst_lead_over_allowed_rad": float((L - lead_all).max()),
            "largest_lead_inside_rad": float(L[inside].max()) if inside.any() else None,
            "joint_speed_outside_max": float(V[outside].max()) if outside.any() else None,
            "joint_speed_inside_settled_max": float(V[settled].max()) if settled.any() else None,
            "joint_speed_inside_settled_p50_p99_max_by_joint": [
                [round(float(v), 3) for v in torch.quantile(torch.stack(per_joint)[..., j][settled], three)]
                for j in range(len(arm_ids))
            ]
            if settled.any()
            else None,
        }
        fails = []
        if 2 * int(kept.sum()) < n:
            fails.append(f"only {int(kept.sum())} of {n} worlds finished the move")
        elif report["distance_farthest_min"] < far or report["distance_end_max"] > near:
            fails.append("the worlds do not cross the zone from beyond far to inside near")
        if report["worst_move_over_allowed_rad"] > tol:
            fails.append(f"a command move is {report['worst_move_over_allowed_rad']:.6f} rad over the zone's cap")
        if not outside.any() or abs(report["largest_move_outside_rad"] - cap_move) > tol:
            fails.append(f"outside the zone the largest move is {report['largest_move_outside_rad']}, cap {cap_move}")
        if not inside.any() or abs(report["largest_move_inside_rad"] - fraction * cap_move) > tol:
            fails.append(
                f"inside the zone the largest move is {report['largest_move_inside_rad']}, cap {fraction * cap_move}"
            )
        if report["worst_lead_over_allowed_rad"] > tol:
            fails.append(f"the command leads the joints {report['worst_lead_over_allowed_rad']:.6f} rad past its bound")
        bound = args_cli.speed_slack * fraction * cfg.cmd_vel_cap
        p99 = max(j[1] for j in report["joint_speed_inside_settled_p50_p99_max_by_joint"]) if settled.any() else None
        if p99 is None or p99 > bound:
            fails.append(f"a joint's 99th percentile speed inside is {p99} rad/s, bound {bound:.3f}")
        report["fails"] = fails
        print(f"[limiter-zone] {json.dumps(report)}", flush=True)
        print(
            f"[limiter-zone] {'ALL PASS' if not fails else str(len(fails)) + ' FAILED: ' + '; '.join(fails)}",
            flush=True,
        )
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
