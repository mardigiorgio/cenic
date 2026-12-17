# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Outcome reward of the rig-standard mug hang (RIG_STANDARD.md).

The task is paid as an outcome, in its two parts, each once: the mug hangs on the branch, and the arm is back at
home with the mug still hanging (the binary task reward of AlphaNIST, Zhang et al. 2026, per part). The hang is paid
when it has held. The return is paid as the arm comes home, each share of the way once, so the whole return earns
the same wherever the hang left the arm and no pose on the way earns anything for being kept. Nothing is paid per
second for being in a state, so no state is worth staying in and none is worth rushing to; the discount is the only
price of time.

What the hang must not do is a set of constraints on that outcome, not charges against it (Constraints as
Terminations, Chane-Sane et al. 2024): each control step the worst violation gives a probability of losing the
outcome, ``delta = max_i p_i clip(c_i / span_i, 0, 1)``, and the outcome is paid times the episode's survival, the
product of ``1 - delta`` over its steps. A violation costs a share of what the hang is worth to the policy at that
moment: nothing while no hang is in reach, and never more than the hang. The survival weighs the outcome down to
``floor`` at most, so a hang that violates the constraints still earns more than no hang, and keeping away from the
tree is never the better choice (the feasibility collapse of termination-based constraints on tasks whose goal lies
inside the constrained region, Arora et al. 2026).

The guidance toward the outcome is a potential over the task's stages (Ng, Harada and Russell 1999): each step pays
``gamma Phi(s') - Phi(s)`` and a terminal state has potential zero. Over an episode the guidance sums to the
discounted potential of where it ended minus the potential of where it started, whatever happened in between, so it
ranks no two policies differently than the outcome and its constraints do. For the same reason it cannot stand in
for the outcome: once the critic has learned the potential, a state is worth what the outcome pays from it and no
more (Wiewiora 2003). So a part of the task that must be kept while the next part is learned is paid on its own: a
hang earns its share whether or not the arm then comes home, and the way home earns as it is covered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from ..trossen_mug_lift import standard_rewards as std
from ..trossen_mug_lift.mdp import _finite, _pad_force_mags, mug_rim_ee_distance
from . import standard_hang as hang
from .mdp import branch_frame, branch_through_handle, tree_contact_excess, tree_tilt

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# The stages of the hang, each worth 1: reached, clamped, lifted, carried to the branch, threaded to depth, let go on
# the branch, hanging at rest, arm home.
STAGES = 7.0


def home_distance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint-space distance of the arm from its authored home [rad]."""
    asset = env.scene[asset_cfg.name]
    return torch.linalg.vector_norm(
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids],
        dim=-1,
    )


def stage_potential(
    env: ManagerBasedRLEnv,
    hung: torch.Tensor,
    reach: dict,
    held: dict,
    minimal_height: float,
    carry: dict,
    branch: dict,
    asset_cfg: SceneEntityCfg,
    home_reach: float,
) -> torch.Tensor:
    """The hang's potential in stages, from the current state alone: the stages done plus the share of the one under
    way, in [0, STAGES].

    Hand empty and mug not on the branch: the reach to the rim, two kernels, below 1. Mug clamped: 1; lifted: 2 plus
    the carry to the pre-insertion pose and the threading to depth (``standard_hang.carry_insert_value``, 0 to 2).
    Mug threaded on the branch and let go: 5, plus 1 while it hangs at rest (``hung``), plus the share of the way
    home the arm has come. Each stage starts at or above the most the stage before can reach, so no step forward
    lowers the potential, and a mug dropped, knocked off the branch or left behind falls back to the reach."""
    threaded = branch_through_handle(env, **branch).float()
    clamped = std.object_held(env, **held)
    lifted = std.object_lifted_held(env, minimal_height, **held)
    reaching = 0.5 * (
        mug_rim_ee_distance(env, reach["std_fine"], reach["rim_height"], reach["rim_radius"])
        + mug_rim_ee_distance(env, reach["std_coarse"], reach["rim_height"], reach["rim_radius"])
    )
    carrying = hang.carry_insert_value(
        env, branch_base_env=branch["branch_base_env"], branch_axis_env=branch["branch_axis_env"], **carry
    )
    home = 1.0 - home_distance(env, asset_cfg).clamp(max=home_reach) / home_reach
    in_hand = 1.0 + lifted * (1.0 + carrying)
    on_branch = 5.0 + hung.float() + home
    let_go = threaded * (1.0 - clamped)
    return _finite(let_go * on_branch + (1.0 - let_go) * (clamped * in_hand + (1.0 - clamped) * reaching))


class hang_outcome(ManagerTermBase):
    """The hang's outcome, each part paid once. The weight is the return of a hang that broke no constraint and
    brought the arm home; a payment is its part of that return times ``floor + (1 - floor) survival`` on the step it
    is made (1 / step time, which the reward manager multiplies back in).

    * the hang, ``hang_share`` of the return: on the step the mug has hung for ``hold_steps`` (the branch threads
      the handle, no pad touches the mug, the mug is at rest and rests on the tree, the tree stands);
    * the return, the rest, in two parts. The arm's distance from home is taken as the farthest it has been over
      the last ``home_hold_steps`` control steps, so closeness counts once it has been kept that long. Coming: the
      way home runs from that distance on the step the hang is paid down to ``home_tol``, and each step pays the
      share of that way the arm has come beyond the most it had come before, on steps the mug hangs. Going back and
      coming again earns nothing twice, standing earns nothing, and a mug knocked off the branch on the way home
      ends the payments. Staying: ``home_stay_share`` of the return's part is paid on the step the arm has been kept
      within ``home_tol`` for those steps, which completes the outcome; an arm that swings through home and rests
      elsewhere is not paid it.

    The survival starts each episode at 1 and is multiplied every step, until the outcome is paid, by ``1 - delta``
    with ``delta = max_i p_i clip(c_i / span_i, 0, 1)`` over the constraints:

    * approach speed: how much faster than its distance to the branch allows the handle loop moved over the step
      (``standard_hang.approach_overspeed``), while the mug is held and for ``release_window_s`` after [m/s];
    * tree load: the contact force on the tree above ``allowance_n``, from the mug and from the arm's links, each
      its own constraint [N];
    * tree motion: the rate at which the tree's origin was moved over the step, plus ``angular_weight`` of the rate
      it was turned, above ``allowance`` [m/s].

    The first step of an episode reads the poses the reset wrote and constrains nothing that needs the step before.
    The survival runs on until the outcome is complete, so the way home is under the same constraints as the hang.

    ``_succeeded`` (the hang latched) and ``_holds`` (the mug hangs this step) are what the hung-and-released income
    of the standard reward exposes: the curricula and the guidance read them; ``_done`` is the complete outcome.
    The curriculum can instead read ``_stable`` or ``_home_stable`` for a hang or completed return
    maintained over the latest hold window. Losing the mug clears both without paying twice.
    Logged per finished episode: Metrics/hang_success, Metrics/task_done (the outcome was completed), Metrics/way_home
    (share of the way home paid, of the episodes that hung), Metrics/survival (of the completed episodes), and the
    episode's violations: Metrics/overspeed_m (distance the loop travelled above its allowance),
    Metrics/tree_load_Ns (force-time above the allowance) and Metrics/tree_path_m (path the tree was moved along)."""

    _NEVER_HELD = 1 << 20

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self._count = torch.zeros(n, device=dev)
        self._succeeded = torch.zeros(n, dtype=torch.bool, device=dev)
        self._stable = torch.zeros_like(self._succeeded)
        self._home_stable = torch.zeros_like(self._succeeded)
        self._holds = torch.zeros(n, dtype=torch.bool, device=dev)
        self._done = torch.zeros(n, dtype=torch.bool, device=dev)
        self._hang_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self._home_from = torch.zeros(n, device=dev)
        self._home_mark = torch.zeros(n, device=dev)
        # the arm's distance from home at each of the last home_hold_steps control steps, written round-robin
        self._home_hist = torch.zeros(n, max(1, int(cfg.params.get("home_hold_steps", 1))), device=dev)
        self._home_col = 0
        self._survival = torch.ones(n, device=dev)
        self._delta = torch.zeros(n, device=dev)
        self._steps_since_held = torch.full((n,), self._NEVER_HELD, device=dev, dtype=torch.long)
        self._fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self._loop = hang._loop_centre(env).clone()
        tree = env.scene[cfg.params.get("tree_name", "tree")]
        self._tree_p = tree.data.root_pos_w.torch.clone()
        self._tree_q = tree.data.root_quat_w.torch.clone()
        self._sums = {k: torch.zeros(n, device=dev) for k in ("overspeed_m", "tree_load_Ns", "tree_path_m")}

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        log = self._env.extras.setdefault("log", {})
        done = self._done[env_ids]
        log["Metrics/hang_success"] = float(self._succeeded[env_ids].float().mean())
        log["Metrics/task_done"] = float(done.float().mean())
        latched = self._succeeded[env_ids]
        if bool(latched.any()):
            log["Metrics/way_home"] = float(self._home_mark[env_ids][latched].mean())
        if bool(done.any()):
            log["Metrics/survival"] = float(self._survival[env_ids][done].mean())
        for key, total in self._sums.items():
            log[f"Metrics/{key}"] = float(total[env_ids].mean())
            total[env_ids] = 0.0
        self._count[env_ids] = 0.0
        self._succeeded[env_ids] = False
        self._stable[env_ids] = False
        self._home_stable[env_ids] = False
        self._holds[env_ids] = False
        self._done[env_ids] = False
        self._hang_paid[env_ids] = False
        self._home_from[env_ids] = 0.0
        self._home_mark[env_ids] = 0.0
        self._survival[env_ids] = 1.0
        self._delta[env_ids] = 0.0
        self._steps_since_held[env_ids] = self._NEVER_HELD
        self._fresh[env_ids] = True

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        held: dict,
        tree_sensor_name: str,
        arm_tree_sensor_name: str,
        branch: dict,
        max_speed: float,
        max_tree_tilt: float,
        hold_steps: int,
        asset_cfg: SceneEntityCfg,
        home_tol: float,
        hang_share: float,
        speed: dict,
        load: dict,
        motion: dict,
        floor: float,
        tree_name: str = "tree",
        home_hold_steps: int = 1,
        home_stay_share: float = 0.0,
    ) -> torch.Tensor:
        dt = env.step_dt
        obj = env.scene["object"]
        threshold = held["threshold"]
        # the hang, as the standard reward's hung-and-released income tests it
        released = (_pad_force_mags(env, held["sensor_name"]) < threshold).all(dim=1)
        calm = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=-1) < max_speed
        on_tree = (_pad_force_mags(env, tree_sensor_name) > threshold).any(dim=1)
        upright = tree_tilt(env, tree_name) < max_tree_tilt
        hung = branch_through_handle(env, **branch) & released & calm & on_tree & upright
        self._count = torch.where(hung, self._count + 1.0, torch.zeros_like(self._count))
        self._succeeded |= self._count >= hold_steps
        self._stable = (self._count >= hold_steps) & ~env.termination_manager.terminated
        self._holds = hung

        # the constraints of this step
        started = ~self._fresh
        self._fresh[:] = False
        loop = hang._loop_centre(env)
        b0, ax = branch_frame(env, branch["branch_base_env"], branch["branch_axis_env"], loop)
        over = hang.approach_overspeed(
            self._loop, loop, b0, ax, branch["s_range"], speed["floor"], speed["time_to_branch"], dt, speed["span"]
        )
        self._loop[:] = loop
        clamped = std.object_held(env, **held) > 0.5
        self._steps_since_held = torch.where(clamped, 0, self._steps_since_held + 1).clamp(max=self._NEVER_HELD)
        # whole control steps, so the window does not hinge on a float product at its edge
        over = over * (started & (self._steps_since_held <= round(speed["release_window_s"] / dt))).float()

        cap = load["allowance_n"] + load["span"]
        press = torch.maximum(
            tree_contact_excess(env, tree_sensor_name, load["allowance_n"], cap),
            tree_contact_excess(env, arm_tree_sensor_name, load["allowance_n"], cap),
        )

        tree = env.scene[tree_name]
        p, q = tree.data.root_pos_w.torch, tree.data.root_quat_w.torch
        path = torch.linalg.vector_norm(p - self._tree_p, dim=-1) + motion["angular_weight"] * std._turn_angle(
            q, self._tree_q
        )
        self._tree_p[:] = p
        self._tree_q[:] = q
        path = _finite(path) * started.float()
        moved = (path / dt - motion["allowance"]).clamp(min=0.0, max=motion["span"])

        delta = torch.stack(
            (
                speed["p"] * over / speed["span"],
                load["p"] * press / load["span"],
                motion["p"] * moved / motion["span"],
            )
        ).amax(dim=0)
        self._delta = _finite(delta).clamp(0.0, 1.0)
        open_ = ~self._done
        self._survival = torch.where(open_, self._survival * (1.0 - self._delta), self._survival)
        self._sums["overspeed_m"] += over * dt
        self._sums["tree_load_Ns"] += press * dt
        self._sums["tree_path_m"] += path

        # the hang, on the step its latch closes
        latched = self._succeeded & ~self._hang_paid
        # the farthest the arm has been from home over the hold time; an episode's first step fills its history
        now = home_distance(env, asset_cfg)
        self._home_hist[~started] = now[~started].unsqueeze(1)
        self._home_hist[:, self._home_col] = now
        self._home_col = (self._home_col + 1) % self._home_hist.shape[1]
        d = self._home_hist.amax(dim=1)
        self._home_stable = self._stable & (self._count >= home_hold_steps) & (d < home_tol)
        self._home_from = torch.where(latched, d, self._home_from)
        self._hang_paid |= latched
        # the return: the share of the way home the arm has come, counted beyond its mark and while the mug hangs
        way = (self._home_from - home_tol).clamp(min=1e-6)
        come = torch.where(d < home_tol, torch.ones_like(d), (1.0 - (d - home_tol) / way).clamp(0.0, 1.0))
        gain = (come - self._home_mark).clamp(min=0.0) * (self._hang_paid & hung & open_).float()
        self._home_mark = self._home_mark + gain
        stays = self._hang_paid & hung & (d < home_tol) & open_
        self._done |= stays
        home = (1.0 - home_stay_share) * gain + home_stay_share * stays.float()
        paid = hang_share * latched.float() + (1.0 - hang_share) * home
        return paid * (floor + (1.0 - floor) * self._survival) / dt


class stage_potential_shaping(ManagerTermBase):
    """Guidance by the stage potential: each step pays ``gamma Phi(s') - Phi(s)`` of :func:`stage_potential`, divided
    by the step time so the weight is return per stage. A state that ends the episode as a failure (a termination
    that is not the time limit) has potential zero, so what the guidance paid on the way there is taken back. The
    first step of an episode pays nothing and takes its state as the start, since the start's own potential is not
    read before the simulation has stepped once. From there the discounted sum of the guidance over an episode is the
    discounted potential of its last state minus the potential of that start, whatever the actions were.

    ``outcome_term`` is the reward term whose ``_holds`` says the mug hangs this step; it must come before this
    term in the reward config."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._phi = torch.zeros(env.num_envs, device=env.device)
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._phi[env_ids] = 0.0
        self._fresh[env_ids] = True

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        gamma: float,
        outcome_term: str,
        reach: dict,
        held: dict,
        minimal_height: float,
        carry: dict,
        branch: dict,
        asset_cfg: SceneEntityCfg,
        home_reach: float,
    ) -> torch.Tensor:
        hung = env.reward_manager.get_term_cfg(outcome_term).func._holds
        phi = stage_potential(env, hung, reach, held, minimal_height, carry, branch, asset_cfg, home_reach)
        phi = torch.where(env.termination_manager.terminated, torch.zeros_like(phi), phi)
        shaped = torch.where(self._fresh, torch.zeros_like(phi), gamma * phi - self._phi)
        self._fresh[:] = False
        self._phi[:] = phi
        return shaped / env.step_dt


def episode_failed(env: ManagerBasedRLEnv, term_keys: tuple[str, ...]) -> torch.Tensor:
    """1 / step time on the step one of the terminations ``term_keys`` ends the episode, so the term's weight is a
    cost paid once per failed episode whatever the step time."""
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for key in term_keys:
        failed |= env.termination_manager.get_term(key)
    return failed.float() / env.step_dt


def outcome_survival(env: ManagerBasedRLEnv, outcome_term: str = "hung") -> torch.Tensor:
    """The episode's survival so far, whether the hang has been paid, the share of the way home that has been paid,
    and whether the outcome is complete, (N, 4): what the value of a state depends on besides the state. For the
    critic; the hang's best action does not depend on any of them."""
    manager = getattr(env, "reward_manager", None)
    if manager is None:
        # the observation manager sizes its terms before the reward manager exists
        return torch.cat(
            (torch.ones(env.num_envs, 1, device=env.device), torch.zeros(env.num_envs, 3, device=env.device)), dim=1
        )
    term = manager.get_term_cfg(outcome_term).func
    return torch.stack((term._survival, term._hang_paid.float(), term._home_mark, term._done.float()), dim=1)
