# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rig student's gripper targets (``TeacherGripperMemory``), checked against the env's own latch and its own
last-action observation.

A rig-student distillation task stands an adapter between the teacher and the loss: the teacher is handed its own
last gripper action in place of the env's, and the student's gripper target is the latch state the teacher
commanded. The probe computes neither; it runs the env on both sides and compares.

Worlds come in pairs, and a stand-in teacher gives both worlds of a pair the same raw gripper action: a random walk
that crosses both thresholds and dwells in the dead band. The first world of a pair is stepped with that raw
action, the second with the adapter's target. The arm holds still. Halfway, every world is reset.

- Targets. After every step the two latches of a pair agree: the env's latch, run on the raw action, is the truth
  for the state the teacher commanded. A pair is dropped once only one of its worlds resets on its own.
- Teacher's observation. In a world stepped with the raw action the env's last action is the teacher's own, so
  there the observation the adapter hands the teacher equals the env's, in every column, also after a reset. In
  its partner the gripper columns of the last action equal the first world's and every other column is the env's.
- The targets take two values, each outside the dead band on its side; the other action columns are the teacher's;
  both transitions and both holds occur in the data.
- With ``--checkpoint``: the learner's hook (``attach_teacher_adapter``) stores the adapter's output.

  S2R_CMD_VEL_CAP=1.0 S2R_CMD_ACC_CAP=4.0 S2R_GRIP_BINARY=1 ICF_MAX_RIGID_CONTACT=1024 ./isaaclab.sh -p scripts/probes/probe_gripper_labels.py --task tree physics=newton

``--break_it`` puts a fault into the adapter (the two target values swapped, no margin, the memory kept across a
reset, the observation columns one to the right); the checks must then fail.
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", choices=("board", "tree"), required=True)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=120, help="control steps per half; all worlds reset in between")
parser.add_argument(
    "--break_it",
    choices=("none", "swap_sides", "no_margin", "no_reset", "wrong_columns", "drive_none", "lr_flat"),
    default="none",
)
parser.add_argument(
    "--checkpoint", type=str, default="", help="a teacher or student checkpoint: also check the learner's hook"
)
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

TASKS = {
    "board": "IsaacContrib-BoardPick-Trossen-Distill-v0",
    "tree": "IsaacContrib-MugHang-Trossen-Std-Distill-v0",
}


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_plant_cfg import RIG_STUDENT_GRIPPER_TARGET_MARGIN
    from isaaclab_tasks.contrib.trossen_mug_slide.mdp import TeacherGripperMemory
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(TASKS[args_cli.task], "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs - args_cli.num_envs % 2
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        env_cfg.observations.policy.enable_corruption = False
        # every world from the pre-grasp: the fingers open, nothing held
        env_cfg.events.reset_arm_grasp_bank.params["bank_fraction"] = 1.0
        env_cfg.events.reset_held_start.params["fraction"] = 0.0
        env = gym.make(TASKS[args_cli.task], cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        env_w = RslRlVecEnvWrapper(env)
        am = u.action_manager
        names = list(am.active_terms)
        grip = am.get_term("gripper_action")
        k = names.index("gripper_action")
        g0 = sum(am.action_term_dim[:k])
        g1 = g0 + am.action_term_dim[k]
        cfg = grip.cfg
        open_at = float(cfg.binary_latch)
        close_at = float(cfg.binary_latch if cfg.binary_latch_close is None else cfg.binary_latch_close)
        margin = RIG_STUDENT_GRIPPER_TARGET_MARGIN
        if not cfg.binary or open_at <= 0.0 or margin < 0.0:
            raise SystemExit(
                "the task's gripper has no latch or the margin is off: nothing to check (S2R_GRIP_BINARY=1?)"
            )
        half = n // 2
        adapter = TeacherGripperMemory(u, 0.0 if args_cli.break_it == "no_margin" else margin)
        if args_cli.break_it == "swap_sides":
            adapter._closed_target, adapter._open_target = adapter._open_target, adapter._closed_target
        if args_cli.break_it == "wrong_columns":
            adapter._cols += 1
        # the columns of the last actions' gripper part in the teacher's observation, found here by acting: step
        # once per history slot with a gripper action marked for that step, and see which columns hold which mark
        obs = env_w.get_observations()
        base_obs = obs["policy"].clone()
        slots = adapter._slots
        marks = [0.31 + 0.01 * i for i in range(slots)]
        for m in marks:
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, g0:g1] = m
            obs, _, _, _ = env_w.step(act)
        cols = torch.cat(
            [
                torch.nonzero(
                    ((obs["policy"] - m).abs() < 1e-6).all(dim=0) & ((base_obs - m).abs() > 1e-3).all(dim=0)
                ).flatten()
                for m in marks
            ]
        )
        other = torch.ones(obs["policy"].shape[1], dtype=torch.bool, device=dev)
        other[cols] = False
        env.reset()
        obs = env_w.get_observations()
        adapter.resync()

        gen = torch.Generator(device="cpu").manual_seed(0)
        walk = torch.full((half,), 0.5 * (open_at - close_at))
        seen_box: list[torch.Tensor] = []

        def stand_in_teacher(o):
            seen_box.append(o["policy"].clone())
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, g0:g1] = torch.cat([walk, walk]).to(dev).unsqueeze(1)
            return act

        alive = torch.ones(half, dtype=torch.bool, device=dev)
        mismatch_steps = pair_steps = 0
        values = set()
        closes = opens = hold_closed = hold_open = 0
        own_worst = partner_worst = partner_other_worst = arm_worst = 0.0
        resets_seen = 0
        for step in range(2 * args_cli.steps):
            hide_reset = False
            if step == args_cli.steps:
                env.reset()
                obs = env_w.get_observations()
                alive[:] = True
                hide_reset = args_cli.break_it == "no_reset"
            walk = (walk + 0.3 * torch.randn(half, generator=gen)).clamp(-close_at - 1.5, open_at + 1.5)
            resets_seen += int((u.episode_length_buf == 0).sum()) if step > 0 else 0
            before = grip._closed.clone().squeeze(1)
            env_obs = obs["policy"].clone()
            if hide_reset:
                # the fault: the adapter is not shown that the episodes are new
                u.episode_length_buf[:] = 1
            targets = adapter(stand_in_teacher, obs)
            if hide_reset:
                u.episode_length_buf[:] = 0
            seen = seen_box.pop()
            # raw-stepped worlds: the env's observation is the teacher's own
            own_worst = max(own_worst, float((seen[:half] - env_obs[:half]).abs().max()))
            # their partners: the first world's gripper columns, the env's everything else
            if alive.any():
                pair = (seen[half:][:, cols] - env_obs[:half][:, cols]).abs()[alive]
                partner_worst = max(partner_worst, float(pair.max()))
            partner_other_worst = max(
                partner_other_worst, float((seen[half:][:, other] - env_obs[half:][:, other]).abs().max())
            )
            raw = torch.zeros(n, am.total_action_dim, device=dev)
            raw[:, g0:g1] = torch.cat([walk, walk]).to(dev).unsqueeze(1)
            keep = torch.ones(am.total_action_dim, dtype=torch.bool, device=dev)
            keep[g0:g1] = False
            arm_worst = max(arm_worst, float((targets[:, keep] - raw[:, keep]).abs().max()))
            values.update(round(float(v), 6) for v in targets[:, g0:g1].unique())
            act = raw.clone()
            act[half:] = targets[half:]
            obs, _, dones, _ = env_w.step(act)
            after = grip._closed.squeeze(1)
            done = dones.bool()
            alive &= ~(done[:half] ^ done[half:])
            a, b = after[:half], after[half:]
            both = alive & ~done[:half]
            mismatch_steps += int(((a != b) & both).sum())
            pair_steps += int(both.sum())
            was = before[:half]
            in_band = ((walk > -close_at) & (walk < open_at)).to(dev)
            closes += int((~was & a & both).sum())
            opens += int((was & ~a & both).sum())
            hold_closed += int((was & a & in_band & both).sum())
            hold_open += int((~was & ~a & in_band & both).sum())

        lo_target, hi_target = -(close_at + margin), open_at + margin
        checks: list[tuple[str, bool, str]] = []
        checks.append(
            (
                "the adapter writes the observation columns the probe marked, oldest step first",
                len(cols) == slots * (g1 - g0) and cols.tolist() == adapter._cols.tolist(),
                f"marked {cols.tolist()} of {obs['policy'].shape[1]} columns over {slots} steps of history; the adapter writes {adapter._cols.tolist()}",
            )
        )
        checks.append(
            (
                "the latch on the target equals the latch on the teacher's raw action, every step of every pair",
                mismatch_steps == 0 and pair_steps > half * args_cli.steps,
                f"{mismatch_steps} mismatched of {pair_steps} pair-steps",
            )
        )
        checks.append(
            (
                "where the env's last action is the teacher's own, the teacher is handed the env's observation",
                own_worst < 1e-6,
                f"largest difference {own_worst:.2e}; {resets_seen} world-resets passed, one of them of all worlds",
            )
        )
        checks.append(
            (
                "where the env's last action is the student's target, the teacher is handed its own gripper action",
                partner_worst < 1e-6 and partner_other_worst < 1e-6,
                f"gripper columns against the raw-stepped partner's {partner_worst:.2e}; other columns against the env's {partner_other_worst:.2e}",
            )
        )
        checks.append(
            (
                "the targets take two values, each outside the dead band on its side",
                len(values) == 2 and min(values) < -close_at and max(values) > open_at,
                f"values {sorted(values)}; dead band ({-close_at}, {open_at}); expected about {round(lo_target, 3)} and {round(hi_target, 3)}",
            )
        )
        checks.append(
            ("the other action columns are the teacher's", arm_worst == 0.0, f"largest change {arm_worst:.2e}")
        )
        enough = max(4, half // 4)
        checks.append(
            (
                "the data holds both transitions and both holds",
                min(closes, opens, hold_closed, hold_open) >= enough,
                f"closes {closes}, opens {opens}, held closed in the band {hold_closed}, held open in the band {hold_open} (each >= {enough})",
            )
        )

        if args_cli.checkpoint:
            from rsl_rl.runners import DistillationRunner  # noqa: PLC0415

            from isaaclab_rl.entrypoints.backends.train_rsl_rl import attach_teacher_adapter  # noqa: PLC0415

            runner = DistillationRunner(
                env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=dev
            )
            runner.load(args_cli.checkpoint)
            env.reset()
            obs = env_w.get_observations().to(dev)
            # the learner's update stands in as a counter: the hook's learning rate is read after each call
            alg = runner.alg
            alg.update = lambda: {}
            lr_start = float(agent_cfg.algorithm.learning_rate)
            lr_end = float(u.cfg.final_learning_rate())
            share = float(u.cfg.teacher_driven_fraction())
            if args_cli.break_it == "drive_none":
                u.cfg.teacher_driven_fraction = lambda: 0.0
            if args_cli.break_it == "lr_flat":
                u.cfg.final_learning_rate = lambda: lr_start
            n_updates = 11
            with torch.inference_mode():
                plain = alg.teacher(obs).detach().clone()
                attach_teacher_adapter(runner, env_w, n_updates)
                stepped = alg.act(obs).clone()
                stored = alg.transition.privileged_actions.clone()
                student_mean = alg.student(obs).clone()
                drives = alg.teacher_drives.clone()
                # within an episode the draw stands; a reset draws again
                held = True
                obs, _, ended, _ = env_w.step(stepped)
                ended = ended.bool()
                for _ in range(3):
                    obs, _, d2, _ = env_w.step(alg.act(obs.to(dev)))
                    ended |= d2.bool()
                    held &= bool((alg.teacher_drives == drives)[~ended].all())
                env.reset()
                obs = env_w.get_observations().to(dev)
                alg.act(obs)
                redrawn = alg.teacher_drives.clone()
            sigma = float(agent_cfg.student.distribution_cfg.init_std)
            k = int(drives.sum())
            tol = 4.0 * (n * share * (1.0 - share)) ** 0.5
            checks.append(
                (
                    "the teacher drives the cfg's share of the episodes, drawn again at a reset and kept within an episode",
                    abs(k - n * share) <= tol and held and bool((redrawn != drives).any()),
                    f"{k} of {n} worlds (expected {n * share:.0f} +- {tol:.0f}); kept over 3 steps: {held}; worlds whose draw changed at the reset: {int((redrawn != drives).sum())}",
                )
            )
            dev_t = (stepped - stored)[drives]
            dev_s = (stepped - student_mean)[~drives]
            checks.append(
                (
                    "the teacher's episodes are stepped with the student's target under the student's noise, the others with the student's action",
                    k > 0
                    and k < n
                    and float(dev_t.abs().max()) < 6.0 * sigma
                    and 0.5 * sigma < float(dev_t.std()) < 2.0 * sigma
                    and float(dev_s.abs().max()) < 6.0 * sigma,
                    f"stepped - target in the teacher's worlds: std {float(dev_t.std()) if k else float('nan'):.3f}, largest {float(dev_t.abs().max()) if k else float('nan'):.3f}; stepped - student mean in the others: largest {float(dev_s.abs().max()) if k < n else float('nan'):.3f} (noise {sigma}); target - student mean, median magnitude {float((stored - student_mean).abs().median()):.3f}",
                )
            )
            rates = []
            for _ in range(n_updates + 1):
                alg.update()
                rates.append(float(alg.optimizer.param_groups[0]["lr"]))
            want = [lr_start, (lr_start * lr_end) ** 0.5, lr_end, lr_end]
            have = [rates[0], rates[(n_updates - 1) // 2], rates[n_updates - 1], rates[n_updates]]
            checks.append(
                (
                    "the learning rate goes geometrically from the algorithm's to the cfg's last one, and stays there",
                    lr_end < lr_start and all(abs(a - b) <= 1e-6 * b for a, b in zip(have, want)),
                    f"at the first, middle, last update and one past it: {have}; expected {want}",
                )
            )
            got = set(round(float(v), 6) for v in stored[:, g0:g1].unique())
            keep = torch.ones(am.total_action_dim, dtype=torch.bool, device=dev)
            keep[g0:g1] = False
            checks.append(
                (
                    "the learner's hook stores the adapter's output: two gripper values, the teacher's other columns",
                    got <= {round(lo_target, 6), round(hi_target, 6)}
                    and float((stored[:, keep] - plain[:, keep]).abs().max()) < 1e-6,
                    f"gripper targets {sorted(got)}; the teacher's raw gripper output spans [{float(plain[:, g0:g1].min()):.3f}, {float(plain[:, g0:g1].max()):.3f}]",
                )
            )

        ok = True
        for name, passed, detail in checks:
            ok &= passed
            print(f"[labels] {'PASS' if passed else 'FAIL'}  {name}  ({detail})", flush=True)
        print(
            f"[labels] {'ALL PASS' if ok else 'FAILED'} (task {args_cli.task}, fault '{args_cli.break_it}', margin {margin})",
            flush=True,
        )
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(
                    {"task": args_cli.task, "break_it": args_cli.break_it, "checks": [list(c) for c in checks]},
                    f,
                    indent=1,
                )
        env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
