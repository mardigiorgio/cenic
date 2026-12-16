# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rig student's command path, checked from outside the action term: the per-episode command delay and the
command limiter's reading of each joint's motion.

Boots a rig-student task, drives it with random-walk arm actions and a flipping gripper, and records two things the
action term does not compute for the probe: every drive target handed to the articulation (each physics substep), and
the joints' positions and velocities read before each control step.

Delay. A control step's new target reaches the drive after the episode's delay; until then the drive holds the last
step's target. The number of substeps a step spends on the last step's target is that world's delay, counted here
from the recorded targets. It must lie in the bracket computed from the configured seconds and the physics step,
cover every whole substep of the bracket across worlds, stay constant within an episode, be redrawn at a reset, be
the same for the carriages as for the arm (one command carries both), and equal the number the term drew.
``--fixed`` removes the bracket: every world then shows the plant's fixed transport delay.

Limiter. The shaped command's move over a period differs from the joint's motion over the last period by at most
the acceleration cap times the period squared. The probe evaluates that bound twice from its own recordings: with
the motion taken as the change of the position between the two commands, and as the velocity at the command times
the period. The configured reading must hold everywhere and bind somewhere; the other reading must be violated, so
the two are told apart on this data. ``--acc_from_motion 0`` runs the term on the velocity reading and swaps the
expectation.

Run it under the rig standard's environment (the limiter's caps and the binary gripper come from it):

  S2R_CMD_VEL_CAP=1.0 S2R_CMD_ACC_CAP=4.0 S2R_GRIP_BINARY=1 ICF_MAX_RIGID_CONTACT=1024 ./isaaclab.sh -p scripts/probes/probe_command_delay.py --task board physics=newton
  ./isaaclab.sh -p scripts/probes/probe_command_delay.py --task tree --fixed physics=newton
  ./isaaclab.sh -p scripts/probes/probe_command_delay.py --task board --acc_from_motion 0 physics=newton

``--break_it`` puts a deliberate fault into the running term (the drive target one substep late, the carriages on
their own fixed delay, no redraw at a reset); the checks must then fail.
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", choices=("board", "tree"), required=True)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=120, help="control steps per half; all worlds reset in between")
parser.add_argument("--fixed", action="store_true", help="no bracket: the plant's fixed transport delay")
parser.add_argument("--acc_from_motion", type=int, choices=(0, 1), default=1)
parser.add_argument(
    "--break_it",
    choices=("none", "one_substep_late", "carriages_own_delay", "no_redraw"),
    default="none",
    help="a deliberate fault in the running term, which the checks must catch",
)
parser.add_argument("--out", type=str, default="")
parser.add_argument(
    "--trace",
    type=str,
    default="",
    help="write one world's limiter readings, targets and commands over an episode (for scripts/deploy/check_rig_limiter.py)",
)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

TASKS = {
    "board": "IsaacContrib-BoardPick-Trossen-Distill-Play-v0",
    "tree": "IsaacContrib-MugHang-Trossen-Std-Distill-Play-v0",
}


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import PLANT_TRANSPORT_DELAY_S, RIG_STUDENT_DELAY_S
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, _ = resolve_task_config(TASKS[args_cli.task], "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        if getattr(args_cli, "device", None):
            env_cfg.sim.device = args_cli.device
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        if args_cli.fixed:
            env_cfg.actions.arm_action.delay_range_s = None
            env_cfg.actions.gripper_action.delay_like = None
        env_cfg.actions.arm_action.cmd_acc_from_motion = bool(args_cli.acc_from_motion)
        env = gym.make(TASKS[args_cli.task], cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        n = u.num_envs
        am = u.action_manager
        arm = am.get_term("arm_action")
        grip = am.get_term("gripper_action")
        robot = u.scene["robot"]
        dt = float(u.physics_dt)
        period = float(u.step_dt)
        substeps = int(round(period / dt))
        # the bracket in whole substeps, from the configured seconds and the physics step
        if args_cli.fixed:
            lo = hi = int(round(PLANT_TRANSPORT_DELAY_S / dt))
        else:
            lo, hi = (int(round(v / dt)) for v in RIG_STUDENT_DELAY_S)
        vel_cap = float(arm.cfg.cmd_vel_cap)
        acc_cap = float(arm.cfg.cmd_acc_cap)
        lead = float(arm.cfg.cmd_lead)
        if vel_cap <= 0.0 or acc_cap <= 0.0:
            raise SystemExit(
                "the command limiter is off: run with the rig standard's S2R_CMD_VEL_CAP and S2R_CMD_ACC_CAP"
            )
        step_cap = vel_cap * period
        dv = acc_cap * period * period
        print(
            f"[delay] {args_cli.task}: {n} worlds, physics step {dt:.6f} s, {substeps} substeps per control step, "
            f"bracket {lo}..{hi} substeps, limiter {vel_cap:g} rad/s {acc_cap:g} rad/s^2 "
            f"(acc x period^2 = {dv:.5f} rad), motion from positions: {bool(args_cli.acc_from_motion)}",
            flush=True,
        )

        # every drive target handed to the articulation, by term (the arm's has 6 columns, the carriages' 2)
        calls: dict[int, list] = {arm.action_dim: [], grip.action_dim: []}
        inner = robot.set_joint_position_target

        def recording(target, joint_ids=None, **kw):
            if target.shape[-1] in calls:
                calls[target.shape[-1]].append(target.detach().clone())
            return inner(target, joint_ids=joint_ids, **kw)

        robot.set_joint_position_target = recording

        # what the limiter is handed each control step: the policy's target, after the term's own scaling and clip
        handed = []
        limit = arm._limit_command

        def limit_recording(goal):
            handed.append(goal.detach().clone())
            return limit(goal)

        arm._limit_command = limit_recording
        rows = []  # the second half's steps: readings, target, command, and the worlds still in their first episode
        first_episode = torch.ones(n, dtype=torch.bool, device=dev)

        if args_cli.break_it == "one_substep_late":
            apply = arm.apply_actions

            def late():
                arm._substep -= 1
                apply()
                arm._substep += 1

            arm.apply_actions = late
        elif args_cli.break_it == "carriages_own_delay":
            grip.cfg.delay_like = None
        elif args_cli.break_it == "no_redraw":
            reset = arm.reset

            def keep(env_ids=None):
                held = arm._delay_env.clone()
                reset(env_ids)
                arm._delay_env[:] = held

            arm.reset = keep
        if args_cli.break_it != "none":
            print(f"[delay] DELIBERATE FAULT: {args_cli.break_it}; the checks below must not all pass", flush=True)

        terms = list(am.active_terms)
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        g0 = sum(am.action_term_dim[: terms.index("gripper_action")])
        gen = torch.Generator(device=dev).manual_seed(7)
        act = torch.zeros(n, am.total_action_dim, device=dev)
        walk = torch.zeros(n, arm.action_dim, device=dev)
        flip_phase = torch.randint(0, 24, (n,), generator=gen, device=dev)

        last_final = {k: None for k in calls}
        fresh = torch.ones(n, dtype=torch.bool, device=dev)
        q_prev = None
        cmd_prev = None
        delay_seen = torch.full((n,), -1, dtype=torch.long, device=dev)  # this episode's counted delay, per world
        stats = {
            "delay_samples": 0,
            "delay_values": set(),
            "delay_out_of_bracket": 0,
            "delay_changed_within_episode": 0,
            "delay_differs_from_drawn": 0,
            "carriage_samples": 0,
            "carriage_differs_from_arm": 0,
            "limiter_samples": 0,
            "worst_over_bound_positions": 0.0,
            "worst_over_bound_velocity": 0.0,
            "binding_positions": 0,
            "binding_velocity": 0,
            "fresh_samples": 0,
            "worst_fresh_lead": 0.0,
        }
        halves = []

        def counted_delay(width: int) -> tuple[torch.Tensor, torch.Tensor]:
            """Substeps this control step spent on the last step's target, and the worlds where that is defined."""
            seq = torch.stack(calls[width])  # substeps x worlds x joints
            changed = (seq[-1] - last_final[width]).abs().amax(dim=1) > 1e-7
            on_old = (seq - last_final[width].unsqueeze(0)).abs().amax(dim=2) < 1e-9
            return on_old.sum(dim=0), changed

        env.reset()
        for half in range(2):
            if half == 1:
                before = arm._delay_env.squeeze(1).clone() if arm._delay_env is not None else None
                env.reset()
                fresh[:] = True
                delay_seen[:] = -1
                if before is not None:
                    after = arm._delay_env.squeeze(1)
                    halves.append(float((after != before).float().mean()))
            for t in range(args_cli.steps):
                walk = torch.clamp(walk + 0.25 * torch.randn(walk.shape, generator=gen, device=dev), -1.0, 1.0)
                act[:, a0 : a0 + arm.action_dim] = walk
                closing = ((t + flip_phase) // 12) % 2 == 0
                act[:, g0 : g0 + grip.action_dim] = torch.where(closing, -2.0, 2.0).unsqueeze(1)
                q = robot.data.joint_pos.torch[:, arm._joint_ids].clone()
                qd = robot.data.joint_vel.torch[:, arm._joint_ids].clone()
                # a world that ends in this step is reset inside it and draws its next episode's delay there
                drawn = None if arm._delay_env is None else arm._delay_env.squeeze(1).clone()
                for k in calls:
                    calls[k].clear()
                handed.clear()
                _, _, terminated, truncated, _ = env.step(act)
                done = (terminated | truncated).to(dev)
                cmd = arm._cmd.clone()
                assert len(handed) == 1, len(handed)
                if half == 1:
                    rows.append((q, qd, handed[0], cmd, first_episode.clone()))
                    first_episode &= ~done
                assert len(calls[arm.action_dim]) == substeps, (len(calls[arm.action_dim]), substeps)
                usable = ~fresh
                if half == 0 and t < 2:
                    usable[:] = False  # the term learns the number of substeps per step from its first step
                if last_final[arm.action_dim] is not None and bool(usable.any()):
                    d_arm, ch_arm = counted_delay(arm.action_dim)
                    d_grip, ch_grip = counted_delay(grip.action_dim)
                    m = usable & ch_arm
                    stats["delay_samples"] += int(m.sum())
                    stats["delay_values"].update(int(v) for v in d_arm[m].unique())
                    stats["delay_out_of_bracket"] += int(((d_arm < lo) | (d_arm > hi))[m].sum())
                    known = m & (delay_seen >= 0)
                    stats["delay_changed_within_episode"] += int((d_arm != delay_seen)[known].sum())
                    delay_seen = torch.where(m, d_arm, delay_seen)
                    if drawn is not None:
                        stats["delay_differs_from_drawn"] += int((d_arm != drawn)[m].sum())
                    both = m & ch_grip
                    stats["carriage_samples"] += int(both.sum())
                    stats["carriage_differs_from_arm"] += int((d_grip != d_arm)[both].sum())
                    # the limiter: the command's move against the joint's motion over the last period, both readings
                    move = cmd - cmd_prev
                    led = (cmd - q).abs() >= lead - 1e-6
                    for name, motion in (("positions", q - q_prev), ("velocity", qd * period)):
                        over = (move - torch.clamp(motion, -step_cap, step_cap)).abs() - dv
                        over = torch.where(led | ~usable.unsqueeze(1), torch.full_like(over, -1.0), over)
                        stats[f"worst_over_bound_{name}"] = max(stats[f"worst_over_bound_{name}"], float(over.max()))
                        stats[f"binding_{name}"] += int((over.abs() < 1e-6).sum())
                    stats["limiter_samples"] += int(usable.sum()) * arm.action_dim
                if bool(fresh.any()) and not (half == 0 and t == 0):
                    # an episode's first command starts from the joints at rest: within acc x period^2 of them
                    stats["fresh_samples"] += int(fresh.sum())
                    stats["worst_fresh_lead"] = max(stats["worst_fresh_lead"], float((cmd - q)[fresh].abs().max()))
                for k in calls:
                    last_final[k] = calls[k][-1].clone()
                q_prev, cmd_prev = q, cmd
                fresh = done.clone()
                delay_seen = torch.where(done, torch.full_like(delay_seen, -1), delay_seen)

        own, other = ("positions", "velocity") if args_cli.acc_from_motion else ("velocity", "positions")
        tol = 1e-5
        checks = [
            (
                "the delay is defined in enough samples",
                stats["delay_samples"] > 50 * n,
                f"{stats['delay_samples']} samples",
            ),
            (
                "every counted delay lies in the bracket",
                stats["delay_out_of_bracket"] == 0,
                f"{stats['delay_out_of_bracket']} outside {lo}..{hi}",
            ),
            (
                "the worlds cover every whole substep of the bracket",
                stats["delay_values"] == set(range(lo, hi + 1)),
                f"seen {sorted(stats['delay_values'])}",
            ),
            (
                "a world's delay is constant within an episode",
                stats["delay_changed_within_episode"] == 0,
                f"{stats['delay_changed_within_episode']} changes",
            ),
            (
                "the carriages' target is delayed as the arm's",
                stats["carriage_samples"] > 10 * n and stats["carriage_differs_from_arm"] == 0,
                f"{stats['carriage_differs_from_arm']} of {stats['carriage_samples']} differ",
            ),
            (
                f"the limiter's bound holds on the joint's motion read from {own}",
                stats[f"worst_over_bound_{own}"] <= tol,
                f"worst excess {stats[f'worst_over_bound_{own}']:.2e} rad over {stats['limiter_samples']} samples",
            ),
            (
                "that bound binds",
                stats[f"binding_{own}"] > 0.01 * stats["limiter_samples"],
                f"{stats[f'binding_{own}']} samples at the bound",
            ),
            (
                f"the bound on the motion read from {other} is violated: the two readings differ on this data",
                stats[f"worst_over_bound_{other}"] > 0.1 * dv,
                f"worst excess {stats[f'worst_over_bound_{other}']:.2e} rad against acc x period^2 = {dv:.2e}",
            ),
            (
                "an episode's first command is within acc x period^2 of the joints",
                stats["fresh_samples"] > 0 and stats["worst_fresh_lead"] <= dv + tol,
                f"worst {stats['worst_fresh_lead']:.2e} rad over {stats['fresh_samples']} episode starts",
            ),
        ]
        if not args_cli.fixed:
            checks += [
                (
                    "the counted delay is the one the term drew",
                    stats["delay_differs_from_drawn"] == 0,
                    f"{stats['delay_differs_from_drawn']} differ",
                ),
                (
                    "a reset redraws the delay",
                    len(halves) == 1 and halves[0] > 0.6,
                    f"{halves[0] if halves else float('nan'):.2f} of the worlds changed (1 - 1/{hi - lo + 1} expected)",
                ),
            ]
        ok = True
        for name, passed, detail in checks:
            ok &= bool(passed)
            print(f"[delay] {'PASS' if passed else 'FAIL'}  {name}  ({detail})", flush=True)
        print(f"[delay] {'ALL PASS' if ok else 'FAILED'}", flush=True)
        if args_cli.trace:
            # the world whose first episode after the reset runs longest
            length = torch.stack([r[4] for r in rows]).sum(dim=0)
            w = int(length.argmax())
            k = int(length[w])
            trace = {
                "task": args_cli.task,
                "world": w,
                "period_s": period,
                "vel_cap_rad_s": vel_cap,
                "acc_cap_rad_s2": acc_cap,
                "lead_rad": lead,
                "acc_from_motion": bool(args_cli.acc_from_motion),
                **{key: [rows[t][i][w].tolist() for t in range(k)] for i, key in enumerate(("q", "qd", "goal", "cmd"))},
            }
            with open(args_cli.trace, "w") as f:
                json.dump(trace, f)
            print(f"[delay] trace of world {w}, {k} control steps: {args_cli.trace}", flush=True)
        if args_cli.out:
            stats["delay_values"] = sorted(stats["delay_values"])
            with open(args_cli.out, "w") as f:
                json.dump({"args": vars(args_cli), "bracket_substeps": [lo, hi], "stats": stats, "ok": ok}, f, indent=1)
        env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
