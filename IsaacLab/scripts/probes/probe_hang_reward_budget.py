# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Arithmetic audit of the hang teacher's reward economy in the free-tree world.

Two halves. (1) The analytic budget: every reward term's weight and the bound on what
it can pay or cost over one 240-step episode, and the ordering inequalities the economy
relies on (success beats every partial path; the penalties along a successful hang
stay well under the hang's income). (2) The measured budget: a trained teacher rolled
out for a few episodes, every term's per-episode sum accumulated per env (in weight
units, i.e. func x weight, the manager's dt factor removed) and averaged per outcome
(task_complete / tree_toppled / time_out / robot_abnormal). Kitless. Run with
S2R_RAMPS_DONE=1 to audit the economy at full penalty weights.

  S2R_RAMPS_DONE=1 ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_hang_reward_budget.py \\
      --load_run 2026-09-11_06-05-08_s2r-teacher-tree-icf-adaptive-s42 --checkpoint model_1798.pt physics=newton \\
      env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3
"""

from __future__ import annotations

import argparse
import os
import sys

import warp as wp

wp.config.enable_backward = False

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Teacher-v0")
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--episodes", type=int, default=3, help="episode lengths to roll out")
args_cli, extra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + extra
os.environ.setdefault("TROSSEN_RAILS", "1")  # the rig with rails, the trained world

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.contrib.trossen_mug_tree.hang_fsm_core import (  # noqa: E402
    MILESTONE_BONUS,
    PHI_MAX,
    RATCHET_W,
    SUCCESS_BONUS,
)
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402


def analytic(cfg, steps: int) -> None:
    w = {n: t.weight for n, t in vars(cfg.rewards).items() if t is not None and hasattr(t, "weight")}
    income = sum(MILESTONE_BONUS) + sum(RATCHET_W) + PHI_MAX
    success = w["success_bonus"]
    print("[budget] ---- analytic, one episode of", steps, "steps, weight units (func x weight) ----")
    print(
        f"[budget] income before success: milestones {sum(MILESTONE_BONUS)} + ratchets {sum(RATCHET_W)} "
        f"+ phi {PHI_MAX} = {income}"
    )
    print(f"[budget] success bonus paid by the cfg: {success} (hang_fsm_core quotes SUCCESS_BONUS = {SUCCESS_BONUS})")
    print(f"[budget] successful hang, gross: {income + success}")
    # penalty bounds along a successful hang (what a clean hang plausibly costs)
    bounds = {
        "tree_displacement": (
            w.get("tree_displacement", 0.0),
            0.06,
            30,
            "1 cm shift + 0.05 rad tilt during ~30 contact steps",
        ),
        "tree_motion": (w.get("tree_motion", 0.0), 0.15, 20, "0.1 m/s + 0.5 rad/s over ~20 insertion steps"),
        "tree_load_mug": (
            w.get("tree_load_mug", 0.0),
            14.0,
            2,
            "a 22 N landing for 2 steps (14 N above the 8 N threshold)",
        ),
        "tree_load_arm": (w.get("tree_load_arm", 0.0), 7.0, 10, "a 15 N lean for 10 steps"),
        "action_rate": (w.get("action_rate", 0.0), 2.0, steps, "|da|^2 ~ 2 every step"),
        "action_jerk": (w.get("action_jerk", 0.0), 2.0, steps, "|dda|^2 ~ 2 every step"),
        "joint_vel": (w.get("joint_vel", 0.0), 24.0, steps // 2, "|qd|^2 ~ 24 for half the episode"),
        "action_l2": (w.get("action_l2", 0.0), 8.0, steps, "|a|^2 ~ 8 every step"),
    }
    total = 0.0
    print(f"[budget] {'term':20s} {'weight':>8s} {'per step':>10s} {'steps':>6s} {'episode':>9s}  assumption")
    for name, (wt, mag, n, why) in bounds.items():
        ep = wt * mag * n
        total += ep
        print(f"[budget] {name:20s} {wt:8.3f} {wt * mag:10.3f} {n:6d} {ep:9.2f}  {why}")
    share = -100 * total / (income + success)
    print(f"[budget] plausible penalties on a clean hang: {total:.1f}  ({share:.0f} % of the gross)")
    forfeited = sum(MILESTONE_BONUS[2:]) + sum(RATCHET_W[2:]) + success
    print(
        f"[budget] topple: {w.get('tree_toppled_penalty', 0.0)} fine + forfeited income beyond the stage reached "
        f"(insert onward = {forfeited})"
    )
    ok1 = income + success + total > income  # success still beats stopping before it, penalties included
    ok2 = -total < 0.25 * (income + success)
    print(f"[budget] CHECK success-with-penalties > best partial path: {'PASS' if ok1 else 'FAIL'}")
    print(f"[budget] CHECK penalties on a clean hang < 25 % of gross: {'PASS' if ok2 else 'FAIL'}")
    verdict = "consistent" if success >= income else f"the cfg bonus is BELOW the pre-success income {income}"
    print(f"[budget] NOTE hang_fsm_core quotes SUCCESS_BONUS {SUCCESS_BONUS}; the cfg pays {success}: {verdict}")


def main() -> int:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = 11
    apply_solver_choice(env_cfg, args_cli.solver)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        env, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=agent_cfg.device
    )
    runner.load(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run, args_cli.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    steps = int(u.max_episode_length)
    analytic(env_cfg, steps)

    rm, tm = u.reward_manager, u.termination_manager
    terms = list(rm.active_terms)
    outcomes = list(tm._term_names)
    sums = torch.zeros(u.num_envs, len(terms), device=u.device)
    per_outcome = {o: [] for o in outcomes}
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(steps * args_cli.episodes):
            obs, _, dones, _ = env.step(policy(obs))
            sums += rm._step_reward
            done_mask = dones > 0
            if bool(done_mask.any()):
                d = tm._term_dones
                for i, o in enumerate(outcomes):
                    sel = done_mask & d[:, i]
                    if bool(sel.any()):
                        per_outcome[o].append(sums[sel].clone())
                sums[done_mask] = 0.0
    print(
        "[budget] ---- measured, per-episode sums per outcome (weight units), policy",
        args_cli.load_run,
        args_cli.checkpoint,
        "----",
    )
    header = f"[budget] {'term':22s}" + "".join(f"{o[:14]:>16s}" for o in outcomes)
    print(header)
    counts = {o: int(sum(x.shape[0] for x in v)) for o, v in per_outcome.items()}
    print(f"[budget] {'episodes':22s}" + "".join(f"{counts[o]:16d}" for o in outcomes))
    means = {o: (torch.cat(v).mean(dim=0) if v else None) for o, v in per_outcome.items()}
    for j, t in enumerate(terms):
        if t.startswith("metric_"):
            continue
        print(
            f"[budget] {t:22s}"
            + "".join(f"{float(means[o][j]):16.2f}" if means[o] is not None else f"{'-':>16s}" for o in outcomes)
        )
    print(
        f"[budget] {'NET':22s}"
        + "".join(f"{float(means[o].sum()):16.2f}" if means[o] is not None else f"{'-':>16s}" for o in outcomes)
    )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
