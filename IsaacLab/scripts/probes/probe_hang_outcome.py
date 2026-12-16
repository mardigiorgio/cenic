# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The outcome reward of the rig-standard hang (trossen_mug_tree.hang_outcome), checked in its own task.

Without ``--checkpoint``: worlds started from every recorded state of the pick, carry, hang and return home, and from
the pre-grasp, on the heavy tree, in four phases.

1. known violations. The tree of some worlds is moved along the table at a set rate for ten steps: the episode's
   survival must fall by ``(1 - p clip((rate - allowance) / span, 0, 1))`` per step. Hanging mugs are pressed down by
   a set force: with the arm short of home the survival must fall by ``(1 - p clip((weight + force - allowance) /
   span, 0, 1))`` per step once the press has settled, and the hang's share is paid once, less the harder the press;
   with the arm at home the whole outcome is paid during the press, and must be paid less the harder the press.
2. standing still. Every world holds its start pose: the stage potential must sit where the recorded state's
   meaning puts it (below 1 at the pre-grasp, from 1 on the table up the carry without a step down to 4 threaded at
   depth, 6 and the share of the way home for a hanging mug, the arm's distance taken from the authored home), the
   outcome must be paid once, whole, to the worlds that start hanging with the arm at home, the hang's share once
   and nothing of the way home to the worlds that start hanging with the arm short of home, nothing to any other,
   no world may earn anything for standing where it is, and no constraint may be read as broken.
3. the way home. Worlds that start hanging with the arm part of the way home are driven: straight home and held
   there (the whole outcome, the way home paid over many steps, no step more than the hang's share); half the way,
   back to the start and then home (still the whole outcome and no more, nothing during the retreat); half the way,
   then the mug is taken off the branch and the arm goes home (nothing after the mug left); half the way and no
   further (nothing for standing there); through home without stopping, to a pose as far beyond it (the outcome is
   not complete and the share for staying at home is not paid: closeness counts once the arm has kept it for the
   hold time). When the arm turns, the payment so far must be the hang's share plus the coming's share of the way
   home at the closest the arm has kept, from the arm's own distances. The worlds that start just let go at the
   branch are driven straight home as well.
4. random actions, with the tree of some worlds thrown past its limit: episodes end both ways.

On every step of every phase: the guidance paid is ``gamma Phi(now) - Phi(before)`` of the stage potential read
from the state by this script, nothing on the first step of an episode, minus the potential before on a step that
ends the episode as a failure, and its discounted sum since the episode's start is the discounted potential now
minus the potential at the start; the survival never rises and stands still once the outcome is paid; and the
survival is the running product of ``1 - delta`` with delta rebuilt here from the instruments the standard hang's
probes checked (``standard_hang.loop_approach_overspeed``, ``standard_rewards.free_body_path``,
``mdp.tree_contact_excess``); a payment is the floor share plus the rest times that product, times the part of the
outcome the step earned (the hang's share on the step the hang has held, the share of the way home come beyond the
arm's mark while the mug hangs), rebuilt here from the hang test and the arm's joint positions; an episode is never
paid more than the whole outcome, and the outcome is complete only with the arm inside the home tolerance.

``--break <name>`` damages the reward or its wiring in one way before the run; every one of them must fail a check.

With ``--checkpoint`` (a hang policy of either reward): every world from the table pre-grasp on the real tree
(``--heavy_tree``: the training's first tree), noise off (``--stochastic``: the policy's own exploration noise), one
episode, with the per-step checks on. Reports what the policy would earn under this reward: how many hang, how many
are paid the hang and complete the outcome, the share of the return paid, the survival, each term's sum over the
episode, and the violations.

With ``--learner``: the task as a training run builds it and the learner its runner config describes, stepped with
sampled actions and no update: the actor reads the policy group and the critic the policy group plus the episode's
survival and what it has been paid, the noise starts at its ceiling inside the task's range, and the rewards are
finite.

    ./isaaclab.sh -p scripts/probes/probe_hang_outcome.py physics=newton
    ./isaaclab.sh -p scripts/probes/probe_hang_outcome.py --checkpoint <model.pt> physics=newton
    ./isaaclab.sh -p scripts/probes/probe_hang_outcome.py --learner --num_envs 64 physics=newton
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys

import warp as wp

wp.config.enable_backward = False

TASK = "IsaacContrib-MugHang-Trossen-Outcome-v0"
STD_TASK = "IsaacContrib-MugHang-Trossen-Std-v0"
GRAVITY = 9.81
HOME = (0.0, math.pi / 2.0, math.pi / 2.0, 0.0, 0.0, 0.0)
BREAKS = (
    "gamma",
    "home_tol",
    "load_allowance",
    "tree_span",
    "floor_one",
    "first_step_paid",
    "no_take_back",
    "pay_every_step",
    "stale_hang",
    "survival_not_reset",
    "failure_per_second",
    "hang_share",
    "home_mark_lost",
    "home_without_hang",
    "home_swing",
    "no_stay_share",
)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=288)
parser.add_argument("--pre_grasp_envs", type=int, default=16, help="worlds that always start at the pre-grasp")
parser.add_argument("--checkpoint", type=str, default="", help="a standard-hang teacher to audit under this reward")
parser.add_argument("--seconds", type=float, default=15.5, help="with --checkpoint: length of the audited episode")
parser.add_argument("--stochastic", action="store_true", help="with --checkpoint: sample the policy's actions")
parser.add_argument("--heavy_tree", action="store_true", help="with --checkpoint: the training's first tree mass")
parser.add_argument("--break", dest="break_", type=str, default="", choices=("",) + BREAKS)
parser.add_argument("--learner", action="store_true", help="build the task's learner and step it without an update")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


class _NoTermination:
    """An env that reports no terminated episode; everything else is the env's own."""

    def __init__(self, env, zeros):
        self._env = env
        self.termination_manager = type("T", (), {"terminated": zeros})()

    def __getattr__(self, name):
        return getattr(self._env, name)


def _apply_break(name: str, env_cfg, outcome, torch) -> None:
    """Damage the reward in one way (``--break``)."""
    hung = env_cfg.rewards.hung.params
    if name == "gamma":
        env_cfg.rewards.guidance.params["gamma"] = 1.0
    elif name == "home_tol":
        hung["home_tol"] = 10.0
    elif name == "load_allowance":
        hung["load"]["allowance_n"] = 0.0
    elif name == "tree_span":
        hung["motion"]["span"] = 2.0 * hung["motion"]["span"]
    elif name == "floor_one":
        hung["floor"] = 1.0
    elif name == "first_step_paid":
        reset = outcome.stage_potential_shaping.reset

        def reset_paid(self, env_ids=None):
            reset(self, env_ids)
            self._fresh[:] = False

        outcome.stage_potential_shaping.reset = reset_paid
    elif name == "no_take_back":
        call = outcome.stage_potential_shaping.__call__

        @functools.wraps(call)
        def call_kept(self, env, **kw):
            return call(self, _NoTermination(env, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)), **kw)

        outcome.stage_potential_shaping.__call__ = call_kept
    elif name == "hang_share":
        hung["hang_share"] = 0.0
    elif name == "home_swing":
        # the distance of the step itself counts: a swing through home completes the outcome
        hung["home_hold_steps"] = 1
    elif name == "no_stay_share":
        # the whole way home is paid for coming, nothing for staying
        hung["home_stay_share"] = 0.0
    elif name in ("pay_every_step", "stale_hang", "home_mark_lost", "home_without_hang"):
        call = outcome.hang_outcome.__call__

        @functools.wraps(call)
        def call_broken(self, env, **kw):
            mark, paid, done = self._home_mark.clone(), self._hang_paid.clone(), self._done.clone()
            out = call(self, env, **kw)
            d = self._home_hist.amax(dim=1)
            way = (self._home_from - kw["home_tol"]).clamp(min=1e-6)
            come = torch.where(
                d < kw["home_tol"], torch.ones_like(d), (1.0 - (d - kw["home_tol"]) / way).clamp(0.0, 1.0)
            )
            if name == "pay_every_step":
                # the hang is forgotten as soon as it is paid
                self._hang_paid[:] = False
            elif name == "stale_hang":
                self._holds = torch.zeros_like(self._holds)
            elif name == "home_mark_lost":
                # the mark follows the arm back instead of keeping the most it has come
                self._home_mark = torch.minimum(self._home_mark, come)
            else:
                # the way home is paid although the mug no longer hangs
                extra = (come - mark).clamp(min=0.0) * (paid & ~self._holds & ~done).float()
                self._home_mark = self._home_mark + extra
                share = kw["floor"] + (1.0 - kw["floor"]) * self._survival
                out = out + (1.0 - kw["hang_share"]) * extra * share / env.step_dt
            return out

        outcome.hang_outcome.__call__ = call_broken
    elif name == "failure_per_second":
        from isaaclab.envs import mdp as lab_mdp  # noqa: PLC0415

        env_cfg.rewards.failure.func = lab_mdp.is_terminated_term
    elif name == "survival_not_reset":
        reset = outcome.hang_outcome.reset

        def reset_kept(self, env_ids=None):
            kept = self._survival.clone()
            reset(self, env_ids)
            self._survival[:] = kept

        outcome.hang_outcome.reset = reset_kept


def _learner_check(env_cfg, agent_cfg) -> int:
    """The task as training builds it, and its learner, stepped with sampled actions and no update."""
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_mug_tree import trossen_hang_outcome_cfg as ocfg
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    fails: list[str] = []
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.sim.visualizer_cfgs = []
        env = gym.make(TASK, cfg=env_cfg)
        u = env.unwrapped
        env_w = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(
            env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=u.device
        )
        alg = runner.alg
        obs = env_w.get_observations()
        policy_dim, outcome_dim = obs["policy"].shape[1], obs["outcome"].shape[1]
        dist = alg.actor.distribution
        std = dist.log_std_param.exp() if dist.std_type == "log" else dist.std_param
        low, high = ocfg.OUTCOME_STD_RANGE
        report = {
            "reward_terms": list(u.reward_manager.active_terms),
            "curriculum_terms": list(u.curriculum_manager.active_terms),
            "actor_groups": list(alg.actor.obs_groups),
            "critic_groups": list(alg.critic.obs_groups),
            "actor_inputs": int(alg.actor.obs_dim),
            "critic_inputs": int(alg.critic.obs_dim),
            "policy_group": policy_dim,
            "outcome_group": outcome_dim,
            "noise_at_start_min_max": [round(float(std.min()), 4), round(float(std.max()), 4)],
            "noise_range": [float(v) for v in dist.std_range],
            "discount": float(alg.gamma),
        }
        if list(alg.actor.obs_groups) != ["policy"] or int(alg.actor.obs_dim) != policy_dim:
            fails.append(f"the actor reads {list(alg.actor.obs_groups)} ({int(alg.actor.obs_dim)} inputs)")
        if list(alg.critic.obs_groups) != ["policy", "outcome"] or int(alg.critic.obs_dim) != policy_dim + 4:
            fails.append(f"the critic reads {list(alg.critic.obs_groups)} ({int(alg.critic.obs_dim)} inputs)")
        if outcome_dim != 4:
            fails.append(f"the outcome group has {outcome_dim} entries")
        if "task_done" not in report["curriculum_terms"]:
            fails.append("the curriculum does not log the whole task's success from the table starts")
        if abs(float(std.min()) - high) > 1e-6 or abs(float(std.max()) - high) > 1e-6:
            fails.append(
                f"the noise starts at {float(std.min()):.4f}..{float(std.max()):.4f}, not at its ceiling {high}"
            )
        if [float(v) for v in dist.std_range] != [low, high]:
            fails.append(f"the noise is bounded to {list(dist.std_range)}, not {[low, high]}")
        if "action_rate_ramp" in report["curriculum_terms"] or "joint_vel_ramp" in report["curriculum_terms"]:
            fails.append("a reward-weight ramp is still in the curriculum")
        term = u.reward_manager.get_term_cfg("hung").func
        finite, gap, flags, total = True, 0.0, 0.0, torch.zeros(n, device=u.device)
        with torch.inference_mode():
            for _ in range(2 * agent_cfg.num_steps_per_env):
                obs, rew, _, _ = env_w.step(alg.act(obs))
                finite &= bool(torch.isfinite(rew).all()) and all(
                    bool(torch.isfinite(obs[g]).all()) for g in ("policy", "outcome")
                )
                gap = max(gap, float((obs["outcome"][:, 0] - term._survival).abs().max()))
                seen_flags = torch.stack((term._hang_paid.float(), term._home_mark, term._done.float()), dim=1)
                flags = max(flags, float((obs["outcome"][:, 1:] - seen_flags).abs().max()))
                total += rew
        report["reward_sum_min_median_max"] = [round(float(v), 3) for v in (total.min(), total.median(), total.max())]
        report["survival_seen_by_the_critic_min"] = round(float(obs["outcome"][:, 0].min()), 4)
        if not finite:
            fails.append("a reward or an observation is not finite")
        if gap > 1e-6:
            fails.append(f"the critic's survival entry is {gap:.5f} off the reward's")
        if flags > 1e-6:
            fails.append(f"the critic's paid entries are {flags:.5f} off the reward's")
        report["fails"] = fails
        print("[hang-outcome] " + json.dumps(report), flush=True)
        for f in fails:
            print(f"[hang-outcome] FAIL: {f}", flush=True)
        print(f"[hang-outcome] {'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}", flush=True)
        env.close()
    return 0 if not fails else 1


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab.managers import RewardTermCfg as RewTerm

    from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as std
    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags
    from isaaclab_tasks.contrib.trossen_mug_tree import hang_outcome as outcome
    from isaaclab_tasks.contrib.trossen_mug_tree import mdp as tree_mdp
    from isaaclab_tasks.contrib.trossen_mug_tree import standard_hang as hang
    from isaaclab_tasks.contrib.trossen_mug_tree import trossen_hang_outcome_cfg as ocfg
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_sim2real_cfg import (
        _HANG_HELD_STARTS,
        _HELD,
        _STD_GATE,
        HANG_APPROACH_RELEASE_WINDOW_S,
        HANG_APPROACH_SPEED_FLOOR,
        HANG_APPROACH_TIME_S,
        HANG_HOME_POTENTIAL_REACH,
        HANG_HOME_TOL,
        HANG_TREE_LOAD_ALLOWANCE_N,
    )
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    audit = bool(args_cli.checkpoint)
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    if args_cli.learner:
        return _learner_check(env_cfg, agent_cfg)
    _, std_agent_cfg = resolve_task_config(STD_TASK, "rsl_rl_cfg_entry_point")
    # the reward as the task has it, before any damage: what the checks expect
    p = ocfg.OUTCOME_VIOLATION_P
    floor = ocfg.OUTCOME_FLOOR
    hang_share = ocfg.OUTCOME_HANG_SHARE
    hold_steps = int(env_cfg.rewards.hung.params["hold_steps"])
    home_hold = ocfg.OUTCOME_HOME_HOLD_STEPS
    stay_share = ocfg.OUTCOME_HOME_STAY_SHARE
    gamma = float(env_cfg.rewards.guidance.params["gamma"])
    ret, stage_ret = ocfg.OUTCOME_RETURN, ocfg.OUTCOME_STAGE_RETURN
    speed_span, load_span = ocfg.OUTCOME_SPEED_SPAN, ocfg.OUTCOME_LOAD_SPAN_N
    rate_allow, rate_span = ocfg.OUTCOME_TREE_RATE_ALLOWANCE, ocfg.OUTCOME_TREE_RATE_SPAN

    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        n_pre = n if audit else args_cli.pre_grasp_envs
        env_cfg.scene.num_envs = n
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        env_cfg.sim.visualizer_cfgs = []
        mass = env_cfg.events.tree_mass.params
        if audit:
            if args_cli.heavy_tree:
                mass["end_range"] = tuple(mass["start_range"])
            else:
                mass["start_range"] = tuple(mass["end_range"])
            env_cfg.events.reset_held_start.params["fraction"] = 0.0
        else:
            mass["end_range"] = tuple(mass["start_range"])
            env_cfg.episode_length_s = 6.0
            env_cfg.events.reset_held_start.params["fraction"] = 1.0
            env_cfg.events.reset_held_start.params["trajectory"] = list(_HANG_HELD_STARTS)
            env_cfg.events.reset_held_start.params["skip_env_ids"] = tuple(range(n_pre))
        if args_cli.break_:
            _apply_break(args_cli.break_, env_cfg, outcome, torch)
        env = gym.make(TASK, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        dt = u.step_dt
        am, rm = u.action_manager, u.reward_manager
        names = list(rm.active_terms)
        col = {name: names.index(name) for name in names}
        hung_term = rm.get_term_cfg("hung").func
        # the guidance's own parameters, with the scene entities the reward manager resolved
        stage_params = {
            k: v for k, v in rm.get_term_cfg("guidance").params.items() if k not in ("gamma", "outcome_term")
        }
        arm = am.get_term("arm_action")
        terms = list(am.active_terms)
        a0 = sum(am.action_term_dim[: terms.index("arm_action")])
        a1 = a0 + am.action_term_dim[terms.index("arm_action")]
        robot, tree, mug = u.scene["robot"], u.scene["tree"], u.scene["object"]
        arm_ids = list(arm._joint_ids) if not isinstance(arm._joint_ids, slice) else list(range(6))
        home = torch.tensor(HOME, device=dev)
        every = torch.arange(n, device=dev)
        fails: list[str] = []
        report: dict = {"task": TASK, "solver": args_cli.solver, "num_envs": n, "break": args_cli.break_}

        def check(ok: bool, text: str) -> None:
            if not ok:
                fails.append(text)

        def quantiles(x):
            if x.numel() == 0:
                return []
            return [round(float(v), 4) for v in torch.quantile(x.float(), torch.tensor([0.0, 0.5, 1.0], device=dev))]

        def home_d():
            return torch.linalg.vector_norm(robot.data.joint_pos.torch[:, arm_ids] - home, dim=-1)

        def phi_now():
            return outcome.stage_potential(u, hung_term._holds, **stage_params)

        # the instruments of the standard hang's own probes, run beside the reward
        speed_cfg = RewTerm(
            func=hang.loop_approach_overspeed,
            params={
                "floor": HANG_APPROACH_SPEED_FLOOR,
                "time_to_branch": HANG_APPROACH_TIME_S,
                "release_window_s": HANG_APPROACH_RELEASE_WINDOW_S,
                "cap": speed_span,
                **_HELD,
                **_STD_GATE,
            },
            weight=1.0,
        )
        path_cfg = RewTerm(func=std.free_body_path, params={"asset_name": "tree", "angular_weight": 0.1}, weight=1.0)
        speed_meter = hang.loop_approach_overspeed(speed_cfg, u)
        path_meter = std.free_body_path(path_cfg, u)

        # per-world records of the running episode
        z = lambda dtype=torch.float32: torch.zeros(n, device=dev, dtype=dtype)  # noqa: E731
        first = torch.ones(n, dtype=torch.bool, device=dev)
        phi_prev, phi_start, disc_sum, steps = z(), z(), z(), z()
        s_probe = torch.ones(n, device=dev)
        s_prev = torch.ones(n, device=dev)
        paid_steps, paid_at, done_seen = z(), z() - 1.0, z(torch.bool)
        # the outcome's parts as this script rebuilds them, and what each world's first episode of the phase was paid
        hold_count, latch_probe, home_from, mark_probe = z(), z(torch.bool), z(), z()
        term_done_prev, ended_once = z(torch.bool), z(torch.bool)
        paid_total, paid_first, paid_peak, home_steps, way_paid = z(), z(), z(), z(), z()
        d_first, s_at_hang, s_at_done = z() - 1.0, z() - 1.0, z() - 1.0
        d_closest = z() + 1e9
        # the arm's distance from home over the last home_hold control steps, and whether it has been within the
        # home tolerance on any step of the episode
        d_hist, d_col, been_home = torch.zeros(n, home_hold, device=dev), [0], z(torch.bool)
        term_sums = torch.zeros(n, len(names), device=dev)
        viol = {k: z() for k in ("overspeed_m", "tree_load_Ns", "tree_path_m")}
        peak_load = z()
        ret_disc = z()
        worst = {
            "step": 0.0,
            "window": 0.0,
            "first": 0.0,
            "failure": 0.0,
            "survival": 0.0,
            "payment": 0.0,
            "rise": 0.0,
            "failure_cost": 0.0,
            "overpaid": 0.0,
            "complete_far": 0.0,
            "complete_flag": 0.0,
        }
        seen = {"normal": 0, "first": 0, "failure": 0, "time_out": 0, "drops": 0, "paid": 0}
        frozen = z(torch.bool)  # worlds whose first episode has ended (audit)

        def after_step() -> None:
            """The per-step checks, on the state the reward of this step was computed from (reset worlds aside)."""
            terminated, timed_out = u.reset_terminated.clone(), u.reset_time_outs.clone()
            ended = terminated | timed_out
            step_reward = rm._step_reward * dt
            guide = step_reward[:, col["guidance"]] / stage_ret
            pay = step_reward[:, col["hung"]] / ret
            live = ~ended
            phi = torch.where(live, phi_now(), torch.zeros(n, device=dev))
            # the instruments, on the same step; a reset world's state is already the next episode's
            over = speed_meter(u, **speed_cfg.params)
            rate = path_meter(u, **path_cfg.params)
            press = torch.maximum(
                tree_mdp.tree_contact_excess(
                    u, "object_tree_contact", HANG_TREE_LOAD_ALLOWANCE_N, HANG_TREE_LOAD_ALLOWANCE_N + load_span
                ),
                tree_mdp.tree_contact_excess(
                    u, "arm_tree_contact", HANG_TREE_LOAD_ALLOWANCE_N, HANG_TREE_LOAD_ALLOWANCE_N + load_span
                ),
            )
            over = over * (~first).float()
            rate = rate * (~first).float()
            moved = (rate - rate_allow).clamp(min=0.0, max=rate_span)
            delta = p * torch.stack((over / speed_span, press / load_span, moved / rate_span)).amax(dim=0)
            was_done = done_seen.clone()
            s_probe.copy_(torch.where(live & ~was_done, s_probe * (1.0 - delta), s_probe))
            s_term = hung_term._survival

            watch = live & ~frozen
            normal = watch & ~first
            # guidance
            if bool((watch & first).any()):
                worst["first"] = max(worst["first"], float(guide[watch & first].abs().max()))
                seen["first"] += int((watch & first).sum())
            if bool(normal.any()):
                err = (guide - (gamma * phi - phi_prev)).abs()
                worst["step"] = max(worst["step"], float(err[normal].max()))
                seen["normal"] += int(normal.sum())
                seen["drops"] += int((normal & (gamma * phi - phi_prev < -0.5)).sum())
            every_failed = terminated & ~frozen
            if bool(every_failed.any()):
                cost = step_reward[:, col["failure"]][every_failed]
                worst["failure_cost"] = max(
                    worst["failure_cost"], float((cost + ocfg.OUTCOME_FAILURE_COST).abs().max())
                )
            failed = terminated & ~first & ~frozen
            if bool(failed.any()):
                worst["failure"] = max(worst["failure"], float((guide + phi_prev)[failed].abs().max()))
                seen["failure"] += int(failed.sum())
            out = timed_out & ~terminated & ~first & ~frozen
            if bool(out.any()):
                kept = (guide + phi_prev)[out]
                check(
                    float(kept.min()) > -1e-3 and float(kept.max()) < gamma * outcome.STAGES + 1e-3,
                    f"time-out step: guidance + potential before spans {float(kept.min()):.4f}..{float(kept.max()):.4f}, outside 0..gamma x stages",
                )
                seen["time_out"] += int(out.sum())
            steps.copy_(torch.where(first, torch.zeros_like(steps), steps + 1.0))
            disc_sum.copy_(torch.where(first, torch.zeros_like(disc_sum), disc_sum + gamma ** (steps - 1.0) * guide))
            phi_start.copy_(torch.where(first & live, phi, phi_start))
            if bool(normal.any()):
                err = (disc_sum - (gamma**steps * phi - phi_start)).abs()
                worst["window"] = max(worst["window"], float(err[normal].max()))
            # survival and payment
            if bool(watch.any()):
                worst["survival"] = max(worst["survival"], float((s_term - s_probe)[watch].abs().max()))
            if bool(normal.any()):
                worst["rise"] = max(worst["rise"], float((s_term - s_prev)[normal].max()))
                still = normal & was_done
                if bool(still.any()):
                    worst["rise"] = max(worst["rise"], float((s_term - s_prev)[still].abs().max()))
            # the outcome's parts: the hang's share on the step the hang has held, and the share of the way home the
            # arm has come beyond its mark while the mug hangs
            holds = hung_term._holds & live
            d_now = home_d()
            d_hist[first] = d_now[first].unsqueeze(1)
            d_hist[:, d_col[0]] = d_now
            d_col[0] = (d_col[0] + 1) % home_hold
            d = d_hist.amax(dim=1)
            been_home.copy_(
                torch.where(first, torch.zeros_like(been_home), been_home) | (live & (d_now < HANG_HOME_TOL))
            )
            hold_count.copy_(torch.where(holds, hold_count + 1.0, torch.zeros_like(hold_count)))
            closes = (hold_count >= hold_steps) & ~latch_probe & live
            latch_probe.logical_or_(closes)
            home_from.copy_(torch.where(closes, d, home_from))
            way = (home_from - HANG_HOME_TOL).clamp(min=1e-6)
            come = torch.where(d < HANG_HOME_TOL, torch.ones_like(d), (1.0 - (d - HANG_HOME_TOL) / way).clamp(0.0, 1.0))
            gain = (come - mark_probe).clamp(min=0.0) * (latch_probe & holds & ~was_done).float()
            mark_probe.add_(gain)
            completes = latch_probe & holds & (d < HANG_HOME_TOL) & ~was_done
            way_home = (1.0 - stay_share) * gain + stay_share * completes.float()
            expect = (hang_share * closes.float() + (1.0 - hang_share) * way_home) * (floor + (1.0 - floor) * s_probe)
            if bool(watch.any()):
                worst["payment"] = max(worst["payment"], float((pay - expect)[watch].abs().max()))
                term_done = hung_term._done & live
                worst["complete_flag"] = max(
                    worst["complete_flag"], float((term_done != (was_done | completes))[watch].float().max())
                )
                new_done = term_done & ~term_done_prev & watch
                if bool(new_done.any()):
                    worst["complete_far"] = max(worst["complete_far"], float(d[new_done].max()))
            term_done_prev.copy_(hung_term._done & live)
            got = (pay > 0.0) & ~frozen
            if bool(got.any()):
                seen["paid"] += int(got.sum())
                # at a payment: no pad on the mug
                pads = _pad_force_mags(u, _HELD["sensor_name"]).amax(dim=1)
                check(
                    float(pads[got & live].max()) < _HELD["threshold"] if bool((got & live).any()) else True,
                    "an outcome was paid with a pad on the mug",
                )
            # what the world's first episode of the phase was paid
            mine = ~frozen & ~ended_once
            got = got & mine
            newly = got & (paid_steps == 0)
            paid_first.copy_(torch.where(newly, pay, paid_first))
            paid_at.copy_(torch.where(newly, steps, paid_at))
            d_first.copy_(torch.where(newly & live, d, d_first))
            home_steps.add_((got & ~newly).float())
            paid_steps.add_(got.float())
            paid_total.add_(torch.where(mine, pay, torch.zeros_like(pay)))
            paid_peak.copy_(torch.where(mine, torch.maximum(paid_peak, pay), paid_peak))
            way_paid.copy_(torch.where(mine & live, mark_probe, way_paid))
            d_closest.copy_(torch.where(mine & latch_probe & holds, torch.minimum(d_closest, d), d_closest))
            s_at_hang.copy_(torch.where(closes & mine, s_probe, s_at_hang))
            s_at_done.copy_(torch.where(completes & mine, s_probe, s_at_done))
            worst["overpaid"] = max(worst["overpaid"], float(paid_total.max()) - 1.0)
            done_seen.copy_((done_seen | completes) & live)
            # the audit's sums, over each world's first episode
            count = ~frozen
            term_sums.add_(step_reward * count.unsqueeze(1).float())
            ret_disc.add_(torch.where(count, gamma**steps * step_reward.sum(dim=1), torch.zeros(n, device=dev)))
            viol["overspeed_m"].add_(over * dt * count.float())
            viol["tree_load_Ns"].add_(press * dt * count.float())
            viol["tree_path_m"].add_(rate * dt * count.float())
            peak_load.copy_(torch.where(count, torch.maximum(peak_load, press), peak_load))
            if audit:
                frozen.logical_or_(ended)
            # the next step's "before"
            phi_prev.copy_(phi)
            s_prev.copy_(torch.where(live, s_term, torch.ones(n, device=dev)))
            first.copy_(ended)
            ended_once.logical_or_(ended)
            if bool(ended.any()):
                ids = ended.nonzero().flatten()
                speed_meter.reset(ids)
                path_meter.reset(ids)
                s_probe[ids] = 1.0
                hold_count[ids] = 0.0
                latch_probe[ids] = False
                home_from[ids] = 0.0
                mark_probe[ids] = 0.0
                term_done_prev[ids] = False

        def begin() -> None:
            """Reset every world and the records of its episode."""
            u.reset()
            first.fill_(True)
            done_seen.fill_(False)
            s_probe.fill_(1.0)
            s_prev.fill_(1.0)
            paid_steps.zero_()
            paid_at.fill_(-1.0)
            for record in (hold_count, home_from, mark_probe, paid_total, paid_first, paid_peak, home_steps, way_paid):
                record.zero_()
            for record in (d_first, s_at_hang, s_at_done):
                record.fill_(-1.0)
            d_closest.fill_(1e9)
            for record in (latch_probe, term_done_prev, ended_once):
                record.fill_(False)
            for total in viol.values():
                total.zero_()
            peak_load.zero_()
            speed_meter.reset(None)
            path_meter.reset(None)

        def hold_action():
            act = torch.zeros(n, am.total_action_dim, device=dev)
            act[:, a0:a1] = (robot.data.joint_pos.torch[:, arm._joint_ids] - arm._offset) / arm._scale
            return act

        def levels_now():
            """Each world's recorded start, by its arm pose; -99 for a pre-grasp start."""
            started = getattr(u, "_held_started", torch.zeros(n, dtype=torch.bool, device=dev))
            ref = torch.tensor(
                [[st["pose"][f"follower_left_joint_{i}"] for i in range(6)] for st in _HANG_HELD_STARTS], device=dev
            )
            which = torch.cdist(robot.data.joint_pos.torch[:, arm_ids], ref).argmin(dim=1)
            level = torch.tensor([st["level"] for st in _HANG_HELD_STARTS], device=dev)[which]
            return torch.where(started, level, torch.full_like(level, -99))

        def press(force_n) -> None:
            # world-frame components written as a body-frame force: see probe_tree_load_term
            force = torch.zeros(n, 1, 3, device=dev)
            force[:, 0, 2] = -force_n
            mug.permanent_wrench_composer.set_forces_and_torques_index(
                forces=force, torques=torch.zeros(n, 1, 3, device=dev), is_global=False
            )

        def move_tree(ids, shift_x) -> None:
            pose = torch.cat((tree.data.root_pos_w.torch[ids], tree.data.root_quat_w.torch[ids]), dim=1).clone()
            pose[:, 0] += shift_x
            tree.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            tree.write_root_velocity_to_sim_index(root_velocity=torch.zeros(ids.shape[0], 6, device=dev), env_ids=ids)

        if audit:
            from rsl_rl.runners import OnPolicyRunner

            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

            env_w = RslRlVecEnvWrapper(env, clip_actions=std_agent_cfg.clip_actions)
            runner = OnPolicyRunner(
                env_w, filter_unsupported_rsl_rl_kwargs(std_agent_cfg.to_dict()), log_dir=None, device=dev
            )
            # the actor alone: the audit steps the policy, and a checkpoint of either reward then loads
            runner.load(args_cli.checkpoint, load_cfg={"actor": True})
            policy = runner.get_inference_policy(device=dev)
            obs = env_w.get_observations()
            first.fill_(True)
            speed_meter.reset(None)
            path_meter.reset(None)
            hang_latched = z(torch.bool)
            ended_by = {"failure": z(torch.bool), "time_out": z(torch.bool)}
            with torch.inference_mode():
                for _ in range(int(round(args_cli.seconds / dt))):
                    obs, _, _, _ = env_w.step(
                        policy(obs, stochastic_output=True) if args_cli.stochastic else policy(obs)
                    )
                    running = ~frozen
                    hang_latched |= hung_term._succeeded & running & ~(u.reset_terminated | u.reset_time_outs)
                    ended_by["failure"] |= u.reset_terminated & running
                    ended_by["time_out"] |= u.reset_time_outs & ~u.reset_terminated & running
                    after_step()
            paid = paid_steps > 0
            complete = s_at_done >= 0.0
            report["audit"] = {
                "checkpoint": args_cli.checkpoint,
                "actions": "sampled" if args_cli.stochastic else "mean",
                "tree": "heavy" if args_cli.heavy_tree else "real",
                "worlds": n,
                "hang_latched": int(hang_latched.sum()),
                "hang_paid": int(paid.sum()),
                "outcome_complete": int(complete.sum()),
                "ended_by_failure": int(ended_by["failure"].sum()),
                "hang_paid_step_min_median_max": quantiles(paid_at[paid]),
                "share_of_the_return_paid_min_median_max": quantiles(paid_total[paid]),
                "share_of_the_return_paid_mean_over_all_worlds": round(float(paid_total.mean()), 4),
                "way_home_paid_min_median_max": quantiles(way_paid[paid]),
                "arm_from_home_at_the_hang_rad_min_median_max": quantiles(d_first[paid]),
                "survival_at_the_hang_min_median_max": quantiles(s_at_hang[s_at_hang >= 0.0]),
                "survival_of_complete_min_median_max": quantiles(s_at_done[complete]),
                "survival_of_complete_deciles": [
                    round(float(v), 3)
                    for v in torch.quantile(s_at_done[complete], torch.linspace(0.1, 0.9, 9, device=dev))
                ]
                if bool(complete.any())
                else [],
                "episode_sum_by_term_median_mean": {
                    name: [round(float(term_sums[:, i].median()), 3), round(float(term_sums[:, i].mean()), 3)]
                    for name, i in col.items()
                },
                "discounted_return_min_median_max": quantiles(ret_disc),
                "overspeed_m_min_median_max": quantiles(viol["overspeed_m"]),
                "tree_load_Ns_min_median_max": quantiles(viol["tree_load_Ns"]),
                "tree_load_excess_peak_n_min_median_max": quantiles(peak_load),
                "tree_path_m_min_median_max": quantiles(viol["tree_path_m"]),
            }
        else:
            # ---- 1. known violations ----
            begin()
            level = levels_now()
            act = hold_action()
            rates = torch.tensor([0.0, 0.004, 0.015, 0.03, 0.045, 0.055, 0.12], device=dev)
            forces = torch.tensor([0.0, 3.0, 10.0, 20.0, 30.0, 45.0], device=dev)
            carried = ((level >= 8) & (level <= 11)).nonzero().flatten()
            short = (level == -2).nonzero().flatten()
            at_home = (level == -1).nonzero().flatten()
            rate = torch.zeros(n, device=dev)
            rate[carried] = rates[torch.arange(carried.numel(), device=dev) % rates.numel()]
            force = torch.zeros(n, device=dev)
            force[short] = forces[torch.arange(short.numel(), device=dev) % forces.numel()]
            force[at_home] = forces[torch.arange(at_home.numel(), device=dev) % forces.numel()]
            check(carried.numel() >= rates.numel(), f"only {carried.numel()} worlds start on the carry")
            check(
                short.numel() >= forces.numel() and at_home.numel() >= forces.numel(),
                f"only {short.numel()} / {at_home.numel()} worlds start hanging short of home / at home",
            )
            weight = mug.data.body_mass.torch.reshape(n, -1).sum(dim=1) * GRAVITY
            report["mug_mass_kg_min_median_max"] = quantiles(weight / GRAVITY)
            report["tree_mass_kg_min_median_max"] = quantiles(tree.data.body_mass.torch.reshape(n, -1).sum(dim=1))
            second = int(round(1.0 / dt))
            ramp = torch.zeros(n, device=dev)
            s_mark = None
            for k in range(3 * second):
                # the worlds at home are pressed within a third of a second, before their outcome is due; the others
                # over the first second
                ramp[:] = min(1.0, (k + 1) / second)
                ramp[at_home] = min(1.0, (k + 1) / 10)
                press(force * ramp)
                # ten moved steps after the episode's first, which constrains nothing that needs the step before
                if 1 <= k <= 10:
                    move_tree(carried, rate[carried] * dt)
                if k == 11:
                    s_10 = hung_term._survival.clone()
                if k == 2 * second:
                    s_mark = hung_term._survival.clone()
                u.step(act)
                after_step()
            s_end = hung_term._survival.clone()
            press(torch.zeros(n, device=dev))
            want = (1.0 - p * ((rate - rate_allow) / rate_span).clamp(0.0, 1.0)) ** 10
            miss = (s_10 - want)[carried].abs()
            report["tree_moved"] = {
                "rates_m_s": [round(float(v), 4) for v in rates],
                "survival_after_ten_steps_by_rate": [
                    round(float(s_10[carried][rate[carried] == v].mean()), 5) for v in rates
                ],
                "expected": [
                    round(float((1.0 - p * min(max((float(v) - rate_allow) / rate_span, 0.0), 1.0)) ** 10), 5)
                    for v in rates
                ],
                "largest_miss": round(float(miss.max()), 6) if carried.numel() else None,
            }
            check(
                carried.numel() == 0 or float(miss.max()) < 2e-3,
                f"tree moved at a set rate: survival off by {float(miss.max()) if carried.numel() else 0.0:.5f}",
            )
            load = weight + force
            per_step = 1.0 - p * ((load - HANG_TREE_LOAD_ALLOWANCE_N) / load_span).clamp(0.0, 1.0)
            want = per_step**second
            ratio = s_end / s_mark.clamp(min=1e-9)
            hanging = hung_term._holds
            ok_short = short[hanging[short]]
            report["pressed_short_of_home"] = {
                "worlds_still_hanging": int(ok_short.numel()),
                "mug_weight_n_median": round(float(weight.median()), 3),
                "survival_ratio_over_a_second_by_force": [
                    round(float(ratio[ok_short][force[ok_short] == v].mean()), 4)
                    if bool((force[ok_short] == v).any())
                    else None
                    for v in forces
                ],
                "expected": [
                    round(
                        float(
                            (
                                1.0
                                - p
                                * min(
                                    max(
                                        (float(weight.median()) + float(v) - HANG_TREE_LOAD_ALLOWANCE_N) / load_span,
                                        0.0,
                                    ),
                                    1.0,
                                )
                            )
                            ** second
                        ),
                        4,
                    )
                    for v in forces
                ],
                "paid": int((paid_steps[short] > 0).sum()),
                "paid_share_by_force": [
                    round(float(paid_total[ok_short][force[ok_short] == v].mean()), 4)
                    if bool((force[ok_short] == v).any())
                    else None
                    for v in forces
                ],
            }
            # the reading of a settled press is the load within a few per cent: the product over a second follows it
            slack = 0.05 * load + 0.05
            low = (1.0 - p * ((load + slack - HANG_TREE_LOAD_ALLOWANCE_N) / load_span).clamp(0.0, 1.0)) ** second
            high = (1.0 - p * ((load - slack - HANG_TREE_LOAD_ALLOWANCE_N) / load_span).clamp(0.0, 1.0)) ** second
            off = torch.maximum(low - ratio, ratio - high).clamp(min=0.0)
            check(ok_short.numel() >= forces.numel(), f"only {ok_short.numel()} pressed mugs short of home still hang")
            check(
                ok_short.numel() == 0 or float(off[ok_short].max()) < 5e-3,
                f"pressed mug short of home: survival ratio off by {float(off[ok_short].max()) if ok_short.numel() else 0.0:.4f}",
            )
            # short of home the hang earns its share, once, and standing there earns none of the way home
            check(
                ok_short.numel() == 0 or int((paid_steps[ok_short] >= 1).sum()) == ok_short.numel(),
                "a pressed hang short of home was not paid",
            )
            check(
                ok_short.numel() == 0 or float(paid_total[ok_short].max()) <= hang_share + 1e-5,
                f"a hang short of home was paid {float(paid_total[ok_short].max()) if ok_short.numel() else 0.0:.4f} of the outcome, more than the hang's share",
            )
            check(
                ok_short.numel() == 0 or float((paid_total - paid_first)[ok_short].max()) <= 0.03,
                f"a hang standing short of home was paid {float((paid_total - paid_first)[ok_short].max()) if ok_short.numel() else 0.0:.4f} of the outcome for the way home",
            )
            free = ok_short[force[ok_short] == 0.0]
            check(
                free.numel() == 0 or float((paid_first[free] - hang_share).abs().max()) < 1e-5,
                "an unpressed hang short of home was not paid the hang's share",
            )
            numbers = [v for v in report["pressed_short_of_home"]["paid_share_by_force"] if v is not None]
            check(
                all(a >= b - 0.03 for a, b in zip(numbers, numbers[1:])) and (not numbers or numbers[-1] < numbers[0]),
                f"short of home the payment does not fall with the press: {numbers}",
            )
            share = [
                round(float(paid_total[at_home][force[at_home] == v].mean()), 4)
                if bool((force[at_home] == v).any())
                else None
                for v in forces
            ]
            report["pressed_at_home"] = {
                "paid": int((paid_steps[at_home] > 0).sum()),
                "of": int(at_home.numel()),
                "paid_share_by_force": share,
            }
            check(
                int((paid_steps[at_home] == 1).sum()) == at_home.numel(),
                "a pressed world at home was not paid exactly once",
            )
            free = at_home[force[at_home] == 0.0]
            hard = at_home[force[at_home] >= 20.0]
            check(
                free.numel() == 0 or float((paid_total[free] - 1.0).abs().max()) < 1e-5,
                "an unpressed hang at home was not paid whole",
            )
            check(
                hard.numel() == 0 or float(paid_total[hard].max()) < 0.9,
                f"a hang pressed with 20 N or more was paid {float(paid_total[hard].max()) if hard.numel() else 0.0:.3f} of the outcome",
            )
            numbers = [v for v in share if v is not None]
            check(
                all(a >= b - 1e-6 for a, b in zip(numbers, numbers[1:])),
                f"the payment does not fall with the press: {share}",
            )

            # ---- 2. standing still ----
            begin()
            level = levels_now()
            act = hold_action()
            default = robot.data.default_joint_pos.torch[:, arm_ids]
            report["home_reference_error_rad_max"] = round(float((default - home).abs().max()), 6)
            check(
                float((default - home).abs().max()) < 1e-4,
                f"the arm's default pose is {float((default - home).abs().max()):.4f} rad off the authored home",
            )
            guide_sum, late_sum = z(), z()
            phi_first, phi_2s = None, None
            horizon = int(round(u.max_episode_length)) - 1
            for k in range(horizon):
                u.step(act)
                after_step()
                both = (rm._step_reward[:, col["guidance"]] * dt / stage_ret) + (
                    rm._step_reward[:, col["hung"]] * dt / stage_ret
                )
                guide_sum += rm._step_reward[:, col["guidance"]] * dt / stage_ret
                if k >= 2 * second:
                    late_sum += both
                if k == 0:
                    phi_first = phi_now().clone()
                if k == 2 * second:
                    phi_2s = phi_now().clone()
            s_hold = hung_term._survival.clone()
            by_level = {}
            for lv in [-99] + sorted({int(st["level"]) for st in _HANG_HELD_STARTS}):
                m = level == lv
                check(int(m.sum()) >= 3, f"only {int(m.sum())} worlds at start {lv}")
                if not bool(m.any()):
                    continue
                by_level[lv] = {
                    "worlds": int(m.sum()),
                    "potential_first_step": round(float(phi_first[m].median()), 3),
                    "potential_after_2s": round(float(phi_2s[m].median()), 3),
                    "guidance_sum_stages_max": round(float(guide_sum[m].max()), 3),
                    "income_after_2s_stages_max": round(float(late_sum[m].max()), 4),
                    "survival_min_median": [round(float(s_hold[m].min()), 5), round(float(s_hold[m].median()), 5)],
                    "tree_load_excess_peak_n_median_max": [
                        round(float(peak_load[m].median()), 2),
                        round(float(peak_load[m].max()), 2),
                    ],
                    "tree_path_m_max": round(float(viol["tree_path_m"][m].max()), 5),
                    "paid": int((paid_steps[m] > 0).sum()),
                    "paid_step": quantiles(paid_at[m & (paid_steps > 0)]),
                    "paid_share_median": round(float(paid_total[m].median()), 4),
                    "paid_for_the_way_home_max": round(float((paid_total - paid_first)[m].max()), 5),
                }
            report["standing_still"] = {("pre-grasp" if lv == -99 else str(lv)): row for lv, row in by_level.items()}
            med = {lv: row["potential_first_step"] for lv, row in by_level.items()}
            if -99 in med:
                check(0.0 < med[-99] < 1.0, f"pre-grasp: potential {med[-99]} is not inside 0..1")
            carry = [lv for lv in range(0, 13) if lv in med]
            for a, b in zip(carry, carry[1:]):
                check(
                    med[a] >= med[b] - 0.02,
                    f"the potential steps down from level {b} ({med[b]}) to level {a} ({med[a]}) toward the hang",
                )
            if 0 in med:
                check(3.9 <= med[0] <= 4.0 + 1e-3, f"held threaded at depth: potential {med[0]}, not 4")
            # a recorded mug counts as lifted from the lift height above where the clamped mug stands on the table
            rest_z = min(st["object_pose"][2] for st in _HANG_HELD_STARTS)
            for st in _HANG_HELD_STARTS:
                lv = int(st["level"])
                if lv < 1 or lv not in med:
                    continue
                if st["object_pose"][2] - rest_z >= stage_params["minimal_height"]:
                    check(2.0 <= med[lv] <= 4.0, f"level {lv}, held and lifted: potential {med[lv]} outside 2..4")
                else:
                    check(
                        1.0 <= med[lv] < 2.0,
                        f"level {lv}, held under the lift height: potential {med[lv]} outside 1..2",
                    )
            d = home_d()
            for lv in (-1, -2, -3, -4):
                m = level == lv
                if not bool(m.any()):
                    continue
                expect = 6.0 + (1.0 - d[m].clamp(max=HANG_HOME_POTENTIAL_REACH) / HANG_HOME_POTENTIAL_REACH)
                gap = float((phi_2s[m] - expect).abs().max())
                check(gap < 0.03, f"hanging mug, start {lv}: potential off its stage value by {gap:.3f}")
            for lv, row in by_level.items():
                name = "pre-grasp" if lv == -99 else f"level {lv}"
                if lv == -1:
                    check(row["paid"] == row["worlds"], f"{name}: {row['paid']} of {row['worlds']} worlds paid")
                    m = level == lv
                    check(
                        float((paid_total[m] - 1.0).abs().max()) < 1e-5,
                        f"{name}: the outcome of a hang at rest was not paid whole",
                    )
                    check(
                        float(paid_steps[m].max()) <= 1.0, f"{name}: a world was paid {int(paid_steps[m].max())} times"
                    )
                    check(
                        float(paid_at[m].min()) >= 29 and float(paid_at[m].max()) <= 45,
                        f"{name}: paid at step {row['paid_step']}, not after the hold",
                    )
                elif lv in (-2, -3, -4):
                    # hanging with the arm short of home: the hang's share once, nothing of the way home
                    m = level == lv
                    check(row["paid"] == row["worlds"], f"{name}: {row['paid']} of {row['worlds']} hangs paid")
                    check(
                        float(paid_first[m].max()) <= hang_share + 1e-5,
                        f"{name}: a hang was paid {float(paid_first[m].max()):.4f} of the outcome",
                    )
                    if lv != -4:
                        check(
                            float((paid_first[m] - hang_share).abs().max()) < 1e-5,
                            f"{name}: a hang at rest was not paid the hang's share",
                        )
                    check(
                        row["paid_for_the_way_home_max"] <= (0.03 if lv == -2 else 0.005),
                        f"{name}: standing still was paid {row['paid_for_the_way_home_max']} of the outcome for the way home",
                    )
                    check(
                        float(paid_at[m].min()) >= 29 and float(paid_at[m].max()) <= (45 if lv != -4 else 100),
                        f"{name}: paid at step {row['paid_step']}, not after the hold",
                    )
                else:
                    check(row["paid"] == 0, f"{name}: {row['paid']} worlds paid while standing still")
                check(
                    row["guidance_sum_stages_max"] <= (0.25 if lv >= 0 or lv == -99 else 1.3),
                    f"{name}: standing still earned {row['guidance_sum_stages_max']} stages of guidance",
                )
                check(
                    row["income_after_2s_stages_max"] <= 0.02,
                    f"{name}: standing still earns {row['income_after_2s_stages_max']} stages after the first 2 s",
                )
                # a mug held on the branch bears on the tree and one just let go settles on it; elsewhere nothing
                # touches the tree and no constraint may read as broken
                if lv not in (-4, 0, 1, 2):
                    check(
                        row["survival_min_median"][0] >= 1.0 - 1e-6,
                        f"{name}: survival {row['survival_min_median'][0]} while standing still",
                    )
            u.step(act)
            after_step()

            # ---- 3. the way home ----
            # a longer episode: an arm that reaches home has to stay for the hold time, after its limiter settles
            u.cfg.episode_length_s = 12.0
            begin()
            horizon3 = int(round(u.max_episode_length)) - 1
            check(horizon3 > horizon, f"the way-home episode is {horizon3} steps, not longer than {horizon}")
            level = levels_now()
            q0 = robot.data.joint_pos.torch[:, arm_ids].clone()
            near = (level == -3).nonzero().flatten()
            far = (level == -4).nonzero().flatten()
            check(near.numel() >= 10, f"only {near.numel()} worlds start hanging with the arm part of the way home")
            # 1: home. 2: half the way, back to the start, home. 3: half the way, the mug taken off, home. 4: half.
            # 5: through home without stopping, to the mirror image of the start pose beyond it.
            plan = torch.zeros(n, dtype=torch.long, device=dev)
            plan[near] = 1 + torch.arange(near.numel(), device=dev) % 5
            plan[far] = 1
            taken = (plan == 3).nonzero().flatten()
            on_table = torch.tensor(
                next(st for st in _HANG_HELD_STARTS if st["level"] == 12)["object_pose"][:3], device=dev
            )
            hold = hold_action()
            go, turn, again, late = 35, 130, 190, horizon3 - 2 * second
            at_turn, at_back, at_again, at_late, want_turn = None, None, None, None, None
            through = torch.zeros(n, dtype=torch.bool, device=dev)
            hung_passing = torch.zeros(n, dtype=torch.bool, device=dev)
            for k in range(horizon3):
                frac = torch.zeros(n, device=dev)
                if k >= go:
                    frac[plan == 1] = 1.0
                    frac[(plan >= 2) & (plan <= 4)] = 0.5
                    frac[plan == 5] = 1.0
                    arrives = (plan == 5) & been_home & ~through
                    hung_passing |= arrives & hung_term._holds
                    through |= arrives
                    frac[through] = 2.0
                if k >= turn:
                    frac[plan == 2] = 0.0
                    frac[plan == 3] = 1.0
                if k >= again:
                    frac[plan == 2] = 1.0
                if k == turn:
                    at_turn = paid_total.clone()
                    come_turn = ((d_first - d_closest) / (d_first - HANG_HOME_TOL).clamp(min=1e-6)).clamp(0.0, 1.0)
                    want_turn = hang_share + (1.0 - hang_share) * torch.where(
                        d_closest < HANG_HOME_TOL, torch.ones_like(come_turn), (1.0 - stay_share) * come_turn
                    )
                    pose = torch.cat(
                        (mug.data.root_pos_w.torch[taken], mug.data.root_quat_w.torch[taken]), dim=1
                    ).clone()
                    pose[:, :3] = u.scene.env_origins[taken] + on_table
                    pose[:, 2] += 0.01
                    mug.write_root_pose_to_sim_index(root_pose=pose, env_ids=taken)
                    mug.write_root_velocity_to_sim_index(
                        root_velocity=torch.zeros(taken.shape[0], 6, device=dev), env_ids=taken
                    )
                # the distances the arm kept before it turned have left the hold window
                if k == turn + home_hold:
                    at_back = paid_total.clone()
                if k == again:
                    at_again = paid_total.clone()
                if k == late:
                    at_late = paid_total.clone()
                act = hold.clone()
                act[:, a0:a1] = (q0 + frac.unsqueeze(1) * (home - q0) - arm._offset) / arm._scale
                u.step(act)
                after_step()
            groups = {g: near[plan[near] == g] for g in (1, 2, 3, 4, 5)}
            clean = {g: ids[s_probe[ids] >= 1.0 - 1e-6] for g, ids in groups.items()}
            half_way = ((plan >= 2) & (plan <= 4)).nonzero().flatten()
            report["way_home"] = {
                "worlds_by_plan": {str(g): int(ids.numel()) for g, ids in groups.items()},
                "arm_from_home_at_the_hang_rad_median": round(float(d_first[near].median()), 4),
                "straight_home": {
                    "complete": int((s_at_done[groups[1]] >= 0.0).sum()),
                    "paid_share_min_max": quantiles(paid_total[groups[1]])[::2],
                    "steps_paid_for_the_way_min": int(home_steps[groups[1]].min()) if groups[1].numel() else None,
                    "largest_single_payment": round(float(paid_peak[groups[1]].max()), 4)
                    if groups[1].numel()
                    else None,
                },
                "half_back_home": {
                    "complete": int((s_at_done[groups[2]] >= 0.0).sum()),
                    "paid_share_min_max": quantiles(paid_total[groups[2]])[::2],
                    "paid_during_the_retreat_max": round(float((at_again - at_back)[groups[2]].max()), 6)
                    if groups[2].numel()
                    else None,
                },
                "half_mug_taken_off": {
                    "complete": int((s_at_done[groups[3]] >= 0.0).sum()),
                    "paid_after_the_mug_left_max": round(float((paid_total - at_turn)[groups[3]].max()), 6)
                    if groups[3].numel()
                    else None,
                },
                "half_and_stay": {
                    "paid_in_its_last_two_seconds_max": round(float((paid_total - at_late)[groups[4]].max()), 6)
                    if groups[4].numel()
                    else None,
                },
                "through_home": {
                    "came_within_the_home_tolerance": int(through[groups[5]].sum()),
                    "mug_hanging_as_it_passed": int(hung_passing[groups[5]].sum()),
                    "complete": int((s_at_done[groups[5]] >= 0.0).sum()),
                    "paid_share_min_max": quantiles(paid_total[groups[5]])[::2],
                },
                "paid_when_the_arm_turns_min_max": quantiles(at_turn[half_way])[::2],
                "from_the_closest_the_arm_has_kept_min_max": quantiles(want_turn[half_way])[::2],
                "just_let_go_straight_home": {
                    "worlds": int(far.numel()),
                    "complete": int((s_at_done[far] >= 0.0).sum()),
                    "paid_share_min_median_max": quantiles(paid_total[far]),
                    "survival_min_median_max": quantiles(s_probe[far]),
                },
            }
            for g in (1, 2):
                name = "straight home" if g == 1 else "half the way, back, home"
                check(clean[g].numel() >= 2, f"{name}: only {clean[g].numel()} worlds kept every constraint")
                if clean[g].numel():
                    check(
                        float((paid_total[clean[g]] - 1.0).abs().max()) < 1e-4,
                        f"{name}: paid {quantiles(paid_total[clean[g]])} of the outcome, not the whole once",
                    )
            if groups[1].numel():
                check(
                    float(home_steps[groups[1]].min()) >= 5,
                    f"straight home: the way was paid in {int(home_steps[groups[1]].min())} steps",
                )
                check(
                    float(paid_peak[groups[1]].max()) <= hang_share + 1e-5,
                    f"straight home: one step paid {float(paid_peak[groups[1]].max()):.4f} of the outcome",
                )
            if groups[2].numel():
                check(
                    float((at_again - at_back)[groups[2]].max()) < 2e-3,
                    f"going back was paid {float((at_again - at_back)[groups[2]].max()):.5f} of the outcome",
                )
            if groups[3].numel():
                check(
                    float((paid_total - at_turn)[groups[3]].max()) < 2e-3,
                    f"the way home was paid {float((paid_total - at_turn)[groups[3]].max()):.5f} of the outcome after the mug left the branch",
                )
                check(int((s_at_done[groups[3]] >= 0.0).sum()) == 0, "an outcome was completed without the mug")
            if groups[4].numel():
                check(
                    float((paid_total - at_late)[groups[4]].max()) < 2e-3,
                    f"standing half the way home was paid {float((paid_total - at_late)[groups[4]].max()):.5f} of the outcome in its last two seconds",
                )
            if groups[5].numel():
                passed = groups[5][hung_passing[groups[5]]]
                check(
                    passed.numel() >= 1,
                    f"through home: {int(through[groups[5]].sum())} of {groups[5].numel()} arms came within the home tolerance, {passed.numel()} with the mug hanging",
                )
                if passed.numel():
                    check(
                        int((s_at_done[passed] >= 0.0).sum()) == 0,
                        f"through home without stopping: {int((s_at_done[passed] >= 0.0).sum())} of {passed.numel()} outcomes complete",
                    )
                    check(
                        float(paid_total[passed].max()) <= 1.0 - (1.0 - hang_share) * stay_share + 1e-5,
                        f"through home without stopping: paid {quantiles(paid_total[passed])} of the outcome, the share for staying among it",
                    )
            if half_way.numel():
                check(
                    float((at_turn - want_turn)[half_way].abs().max()) < 1e-4,
                    f"when the arm turns: paid {quantiles(at_turn[half_way])}, the closest the arm has kept gives {quantiles(want_turn[half_way])}",
                )
                check(
                    float(at_turn[half_way].min()) > hang_share + 0.1 and float(at_turn[half_way].max()) < 0.99,
                    f"when the arm turns: paid {quantiles(at_turn[half_way])}, not part of the way home",
                )
            check(
                far.numel() == 0 or int((s_at_done[far] >= 0.0).sum()) >= far.numel() // 2,
                f"just let go, driven straight home: only {int((s_at_done[far] >= 0.0).sum())} of {far.numel()} complete the outcome",
            )
            u.cfg.episode_length_s = 6.0

            # ---- 4. random actions, some trees thrown past their limit ----
            begin()
            gen = torch.Generator(device=dev).manual_seed(args_cli.seed + 1)
            thrown = (levels_now() != -99) & (every % 6 == 0)
            for k in range(horizon + 1):
                if k % 8 == 0:
                    act = 0.6 * (2.0 * torch.rand(n, am.total_action_dim, device=dev, generator=gen) - 1.0)
                if k == 2 * second:
                    move_tree(thrown.nonzero().flatten(), 0.10)
                u.step(act)
                after_step()

        report["per_step"] = {"largest_error": {k: round(v, 7) for k, v in worst.items()}, "steps_seen": seen}
        check(worst["first"] < 1e-6, f"first step of an episode: guidance {worst['first']:.5f} paid")
        check(
            worst["step"] < 2e-4,
            f"guidance differs from gamma x potential now - potential before by {worst['step']:.5f}",
        )
        check(
            worst["window"] < 2e-3,
            f"discounted guidance since the start differs from the potentials' difference by {worst['window']:.5f}",
        )
        check(
            worst["failure"] < 2e-4,
            f"failure step: guidance differs from minus the potential before by {worst['failure']:.5f}",
        )
        check(
            worst["failure_cost"] < 1e-3 * ocfg.OUTCOME_FAILURE_COST,
            f"a failure was charged {worst['failure_cost']:.4f} off the failure cost",
        )
        check(worst["survival"] < 1e-4, f"survival differs from the instruments' product by {worst['survival']:.5f}")
        check(worst["rise"] < 1e-6, f"survival rose, or moved after the outcome was paid, by {worst['rise']:.6f}")
        check(
            worst["payment"] < 1e-4,
            f"a payment differs from its part of the outcome x (floor + (1 - floor) x survival) by {worst['payment']:.5f}",
        )
        check(worst["overpaid"] < 1e-5, f"an episode was paid {1.0 + worst['overpaid']:.4f} of the outcome")
        check(
            worst["complete_far"] < HANG_HOME_TOL,
            f"an outcome was completed with the arm {worst['complete_far']:.3f} rad from home",
        )
        check(worst["complete_flag"] < 0.5, "the reward's complete flag differs from hung, let go and home")
        if not audit:
            check(seen["failure"] >= 5, f"only {seen['failure']} failure steps seen")
            check(seen["time_out"] >= 5, f"only {seen['time_out']} time-out steps seen")
            check(seen["drops"] >= 5, f"only {seen['drops']} steps with a fall of the potential seen")
        report["fails"] = fails
        print("[hang-outcome] " + json.dumps(report), flush=True)
        for f in fails:
            print(f"[hang-outcome] FAIL: {f}", flush=True)
        print(f"[hang-outcome] {'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}", flush=True)
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(report, f, indent=1)
        env.close()
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
