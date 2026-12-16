"""Per-world adaptive step-doubling over the ICF solver (CENIC, arXiv:2511.08771).

`SolverICFAdaptive` marches every world from one control boundary to the next
with its own inner step, sized by the paper's first-order step-doubling scheme
(§V-A): per accepted step, one full solve at δt and two half solves at δt/2,
with the position-only L∞ error estimate `e = ||q_soln - q_full||_∞` (§V-E,
S = I) driving Drake's standard step-selection logic (§V-F: safety 0.9,
deadband (0.9, 1.2), growth cap 5.0, shrink clamp 0.1, p = 2).

With a collision pipeline attached (`attach_collision_pipeline`, the
IsaacLab manager's default), geometry is re-queried mid-march at x^n and
x^{n+1/2} of every attempt -- the paper's two queries per step (already-done
worlds are masked out; DEVIATIONS.md entry 7). Without one, contacts are
the caller's, collided once per boundary and frozen across the march, the
standalone/test mode. Patches, Jacobians and the dynamics matrix are always
rebuilt from the marching state.

Warm starts follow CENIC (§VI-A): the full step is seeded from v_n, the first
half step from (v_n + v_full)/2, the second from v_full. Every seed is an
unconditional full copy into the solve's `v_flat`, so a rejected attempt's
terminal velocity can never leak into the next attempt -- the property that
makes the Richardson pair a truncation-error estimate.

Divergence containment: a failed inner solve forces that world's error to the
divergence sentinel, so the controller rejects and retries smaller; `diverged`
latches only at the floor (or on march exhaustion), freezing the world's last
committed state with its clock snapped to the boundary. The latch is the
consumer's only signal; recovery is `reset(state, world_mask=...)`.
"""

from __future__ import annotations

import os

import newton
import warp as wp

from icf_warp.adaptive_params import IcfAdaptiveParams
from icf_warp.model_types import resolve_joint_targets
from icf_warp.params import IcfParams
from icf_warp.solver import SolverICF

wp.config.enable_backward = False

__all__ = ["SolverICFAdaptive"]

# CENIC §V-F / Drake CalcAdjustedStepSize constants, error-estimate order 2.
_SAFETY = wp.constant(wp.float32(0.9))
_K_LOW = wp.constant(wp.float32(0.9))
_K_HIGH = wp.constant(wp.float32(1.2))
_MIN_SHRINK = wp.constant(wp.float32(0.1))
_MAX_GROW = wp.constant(wp.float32(5.0))
# Error values at or above this are a blow-up, not a measurement.
_DIVERGENCE_SENTINEL = wp.constant(wp.float32(1.0e10))
_DIVERGENCE_THRESHOLD = wp.constant(wp.float32(1.0e9))
# Divergence sanity depth: a non-finite state yields a non-finite error at
# ANY step size, so shrinking cannot recover it. No live world marches at
# 1e-3 of the boundary seed -- a boundary cannot even be completed from
# there within max_substeps -- so reaching this depth with a non-finite
# error proves the world is dead without burning the exhaustion budget.
_SANITY_SHRINK = wp.constant(wp.float32(1.0e-3))


@wp.kernel(enable_backward=False)
def _open_frame(
    boundary: wp.float32,
    sim_time: wp.array(dtype=wp.float32),
    next_time: wp.array(dtype=wp.float32),
    substeps_frame: wp.array(dtype=wp.int32),
    diverged: wp.array(dtype=wp.bool),
    unfinished: wp.array(dtype=wp.int32),
    boundary_count: wp.array(dtype=wp.int32),
):
    # Rebase the clock pair so float32 magnitudes never grow with run length:
    # residual overshoot from the previous boundary is preserved bit-exactly.
    w = wp.tid()
    sim_time[w] = sim_time[w] - next_time[w]
    next_time[w] = boundary
    substeps_frame[w] = 0
    diverged[w] = False
    if w == 0:
        boundary_count[0] = boundary_count[0] + 1
    if sim_time[w] < next_time[w]:
        wp.atomic_add(unfinished, 0, 1)


@wp.kernel(enable_backward=False)
def _stage_dt(
    sim_time: wp.array(dtype=wp.float32),
    next_time: wp.array(dtype=wp.float32),
    ideal_dt: wp.array(dtype=wp.float32),
    dt_min: wp.float32,
    eff_dt_max: wp.float32,
    dt_init: wp.float32,
    dt: wp.array(dtype=wp.float32),
    dt_half: wp.array(dtype=wp.float32),
    limited: wp.array(dtype=wp.int32),
    done: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    fail: wp.array(dtype=wp.int32),
    march_iters: wp.array(dtype=wp.int32),
):
    w = wp.tid()
    fail[w] = 0
    if w == 0:
        march_iters[0] = march_iters[0] + 1
    remaining = next_time[w] - sim_time[w]
    if remaining <= wp.float32(0.0):
        # DONE world: it still runs the batched evals, but at a benign nonzero
        # dt (a zero dt puts 1/dt² in the near-rigid limit stiffness) and with
        # its commit and clock masked off in the controller. `active` is the
        # collide participation mask: a done world's geometry queries are pure
        # discarded work, so the masked re-query skips them.
        done[w] = 1
        active[w] = 0
        limited[w] = 0
        dt[w] = dt_init
        dt_half[w] = wp.float32(0.5) * dt_init
        return
    done[w] = 0
    active[w] = 1
    h = wp.clamp(ideal_dt[w], dt_min, eff_dt_max)
    if h > remaining:
        # Boundary-truncated ("sliver") step: committed as real physics, but
        # excluded from controller resizing -- its artificially small error
        # says nothing about the error-limited step size.
        h = remaining
        limited[w] = 1
    else:
        limited[w] = 0
    dt[w] = h
    dt_half[w] = wp.float32(0.5) * h


@wp.kernel(enable_backward=False)
def _seed_half1(
    v_n: wp.array(dtype=wp.float32),
    v_full: wp.array(dtype=wp.float32),
    v_guess: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    v_guess[i] = wp.float32(0.5) * (v_n[i] + v_full[i])


@wp.kernel(enable_backward=False)
def _fold_solve_failure(
    converged_env: wp.array(dtype=wp.int32),
    newton_iters_env: wp.array(dtype=wp.int32),
    ls_iters_env: wp.array(dtype=wp.int32),
    fail: wp.array(dtype=wp.int32),
    fail_count: wp.array(dtype=wp.int32),
    newton_iter_sum: wp.array(dtype=wp.int32),
    newton_iter_max: wp.array(dtype=wp.int32),
    ls_iter_sum: wp.array(dtype=wp.int32),
):
    # Runs once per inner march solve, so the accumulators census exactly
    # the solves the march pays for; the boundary readout solve is excluded.
    w = wp.tid()
    if converged_env[w] == 0:
        fail[w] = 1
        fail_count[w] = fail_count[w] + 1
    it = newton_iters_env[w]
    newton_iter_sum[w] = newton_iter_sum[w] + it
    newton_iter_max[w] = wp.max(newton_iter_max[w], it)
    ls_iter_sum[w] = ls_iter_sum[w] + ls_iters_env[w]


@wp.kernel(enable_backward=False)
def _error_norm(
    q_soln: wp.array(dtype=wp.float32),
    q_full: wp.array(dtype=wp.float32),
    v_soln: wp.array(dtype=wp.float32),
    nq_per_env: int,
    nv_per_env: int,
    rtol_over_tol: wp.float32,
    fail: wp.array(dtype=wp.int32),
    err: wp.array(dtype=wp.float32),
    argmax: wp.array(dtype=wp.int32),
):
    """Position-only weighted L∞ error per world (CENIC §V-E, S = I).

    Velocities are excluded from the estimate but checked for finiteness: a
    world whose q agrees while v blew up must not commit. Non-finite values
    are detected per component -- `wp.max` on CUDA returns the non-NaN operand,
    so a plain running max would silently launder a NaN.
    """
    w = wp.tid()
    if fail[w] != 0:
        err[w] = _DIVERGENCE_SENTINEL
        argmax[w] = 0
        return
    qb = w * nq_per_env
    best = wp.float32(-1.0)
    best_i = int(0)
    bad = int(0)
    for i in range(nq_per_env):
        a = q_soln[qb + i]
        b = q_full[qb + i]
        if not (wp.isfinite(a) and wp.isfinite(b)):
            bad = 1
        d = wp.abs(a - b)
        if rtol_over_tol > wp.float32(0.0):
            d = d / (wp.float32(1.0) + rtol_over_tol * wp.max(wp.abs(a), wp.abs(b)))
        if d > best:
            best = d
            best_i = i
    vb = w * nv_per_env
    for i in range(nv_per_env):
        if not wp.isfinite(v_soln[vb + i]):
            bad = 1
    if bad != 0:
        err[w] = _DIVERGENCE_SENTINEL
        argmax[w] = 0
    else:
        err[w] = best
        argmax[w] = best_i


@wp.kernel(enable_backward=False)
def _adapt_dt(
    tol: wp.float32,
    dt_min: wp.float32,
    dt_seed: wp.float32,
    mode_fixed: int,
    max_substeps: int,
    err: wp.array(dtype=wp.float32),
    argmax: wp.array(dtype=wp.int32),
    dt: wp.array(dtype=wp.float32),
    ideal_dt: wp.array(dtype=wp.float32),
    limited: wp.array(dtype=wp.int32),
    done: wp.array(dtype=wp.int32),
    sim_time: wp.array(dtype=wp.float32),
    next_time: wp.array(dtype=wp.float32),
    substeps_frame: wp.array(dtype=wp.int32),
    accepted: wp.array(dtype=wp.bool),
    diverged: wp.array(dtype=wp.bool),
    last_dt_accepted: wp.array(dtype=wp.float32),
    accepted_count: wp.array(dtype=wp.int32),
    rejected_count: wp.array(dtype=wp.int32),
    floor_count: wp.array(dtype=wp.int32),
    argmax_hist: wp.array(dtype=wp.int32),
    accepted_err_sum: wp.array(dtype=wp.float32),
    rejected_finite_count: wp.array(dtype=wp.int32),
    rejected_err_sum: wp.array(dtype=wp.float32),
    unfinished: wp.array(dtype=wp.int32),
):
    w = wp.tid()
    if done[w] != 0:
        accepted[w] = False
        return
    step = dt[w]
    e = err[w]
    finite = e < _DIVERGENCE_THRESHOLD
    at_floor = dt_min > wp.float32(0.0) and step <= dt_min * wp.float32(1.001)

    # Floorless divergence exit: without it, a dead world's only escape is
    # march exhaustion at max_substeps -- every boundary, until the env-level
    # termination resets it -- and the batch pays that full depth in masked
    # launches. Fires on non-finite error ONLY: a finite world this deep is
    # left to the ordinary exhaustion path, its error control intact.
    if not finite and step <= dt_seed * _SANITY_SHRINK:
        diverged[w] = True
        accepted[w] = False
        sim_time[w] = next_time[w]
        ideal_dt[w] = dt_seed
        return

    # Drake CalcAdjustedStepSize at p = 2, with the deadband hysteresis.
    new_step = _SAFETY * step * wp.sqrt(tol / wp.max(e, wp.float32(1.0e-30)))
    if _K_LOW * step < new_step < _K_HIGH * step:
        new_step = step
    new_step = wp.clamp(new_step, _MIN_SHRINK * step, _MAX_GROW * step)

    if mode_fixed != 0:
        accept = finite
        new_step = step
    else:
        accept = finite and (e <= tol or new_step >= step)
        if at_floor and finite:
            # The floor cannot be subdivided: commit and suspend the accuracy
            # guarantee for this step. `new_step` is still sized by the rule so
            # the world lifts off the floor once the difficulty passes --
            # pinning it to the floor is the known permanent-collapse trap.
            accept = True

    if at_floor and not finite:
        diverged[w] = True
        accepted[w] = False
        sim_time[w] = next_time[w]
        ideal_dt[w] = dt_min
        return

    substeps_frame[w] = substeps_frame[w] + 1
    if accept:
        accepted[w] = True
        sim_time[w] = sim_time[w] + step
        last_dt_accepted[w] = step
        accepted_count[w] = accepted_count[w] + 1
        if finite:
            accepted_err_sum[w] = accepted_err_sum[w] + e
        if at_floor:
            floor_count[w] = floor_count[w] + 1
        if limited[w] == 0:
            ideal_dt[w] = new_step
            wp.atomic_add(argmax_hist, argmax[w], 1)
        # A limited (sliver) step keeps the carried ideal_dt and stays out of
        # the argmax histogram: its error is a truncation artifact.
    else:
        accepted[w] = False
        rejected_count[w] = rejected_count[w] + 1
        if finite:
            rejected_finite_count[w] = rejected_finite_count[w] + 1
            rejected_err_sum[w] = rejected_err_sum[w] + e
        ideal_dt[w] = new_step

    if substeps_frame[w] >= max_substeps and sim_time[w] < next_time[w]:
        # March exhaustion: freeze the last committed state, snap the clock.
        diverged[w] = True
        sim_time[w] = next_time[w]

    # All early returns are finished worlds. Count only after the exhaustion
    # check, using the same final clocks that gate the next attempt.
    if sim_time[w] < next_time[w]:
        wp.atomic_add(unfinished, 0, 1)


@wp.kernel(enable_backward=False)
def _commit(
    accepted: wp.array(dtype=wp.bool),
    nq_per_env: int,
    nv_per_env: int,
    q_soln: wp.array(dtype=wp.float32),
    v_soln: wp.array(dtype=wp.float32),
    q_cur: wp.array(dtype=wp.float32),
    v_cur: wp.array(dtype=wp.float32),
):
    # Reject is a data branch, not control flow: the solution buffers are
    # scratch, so a rejected world simply keeps q_cur/v_cur untouched.
    w, i = wp.tid()
    if not accepted[w]:
        return
    if i < nq_per_env:
        q_cur[w * nq_per_env + i] = q_soln[w * nq_per_env + i]
    if i < nv_per_env:
        v_cur[w * nv_per_env + i] = v_soln[w * nv_per_env + i]


@wp.kernel(enable_backward=False)
def _bump_counter(counter: wp.array(dtype=wp.int32)):
    if wp.tid() == 0:
        counter[0] = counter[0] + 1


@wp.kernel(enable_backward=False)
def _set_wide_continue(
    unfinished: wp.array(dtype=wp.int32),
    cap: int,
    wide_continue: wp.array(dtype=wp.int32),
):
    # Gate the wide march phase: stay wide while more than `cap` worlds are
    # still marching; hand off to the narrow (compacted) phase once the tail
    # fits the narrow grid. `unfinished[0]` is the active-world count from
    # `_open_frame` or `_adapt_dt`.
    if wp.tid() == 0:
        if unfinished[0] > cap:
            wide_continue[0] = 1
        else:
            wide_continue[0] = 0


@wp.kernel(enable_backward=False)
def _build_active_worlds(
    sim_time: wp.array(dtype=wp.float32),
    next_time: wp.array(dtype=wp.float32),
    counts: wp.array(dtype=wp.int32),
    active_idx: wp.array(dtype=wp.int32),
):
    # Compact the still-marching worlds (sim_time < next_time) into an index
    # list; `counts[0]` (zeroed before launch) becomes the compacted length.
    # List order is atomic and so nondeterministic, but every consumer writes
    # world-private rows indexed through the list, so order cannot perturb any
    # result.
    w = wp.tid()
    if sim_time[w] < next_time[w]:
        active_idx[wp.atomic_add(counts, 0, 1)] = w


@wp.kernel(enable_backward=False)
def _reset_adaptive_worlds(
    world_mask: wp.array(dtype=wp.bool),
    dt_init: wp.float32,
    sim_time: wp.array(dtype=wp.float32),
    next_time: wp.array(dtype=wp.float32),
    dt: wp.array(dtype=wp.float32),
    ideal_dt: wp.array(dtype=wp.float32),
    last_dt_accepted: wp.array(dtype=wp.float32),
    limited: wp.array(dtype=wp.int32),
    substeps_frame: wp.array(dtype=wp.int32),
    accepted: wp.array(dtype=wp.bool),
    diverged: wp.array(dtype=wp.bool),
):
    w = wp.tid()
    if not world_mask[w]:
        return
    # Reset both clocks together so the world restarts a clean interval.
    sim_time[w] = wp.float32(0.0)
    next_time[w] = wp.float32(0.0)
    dt[w] = dt_init
    ideal_dt[w] = dt_init
    last_dt_accepted[w] = dt_init
    limited[w] = 0
    substeps_frame[w] = 0
    accepted[w] = False
    diverged[w] = False


class SolverICFAdaptive(SolverICF):
    """CENIC first-order step-doubling march over the ICF stages.

    Drop-in for `SolverICF` at the manager's cadence: `step()` advances one
    outer boundary (the caller's `dt`), with contacts frozen across the march.
    The same `IcfParams` reaches both arms of a fixed/adaptive comparison, so
    only the stepping scheme differs between them.
    """

    def __init__(
        self,
        model: newton.Model,
        params: IcfParams | None = None,
        adaptive: IcfAdaptiveParams | None = None,
    ):
        super().__init__(model, params=params or IcfParams())
        self.adaptive = adaptive or IcfAdaptiveParams()
        W = max(self.num_envs, 1)
        dev = model.device
        a = self.adaptive

        self.nq_per_env = int(model.joint_coord_count) // W
        self.nv_per_env = self.dof_per_env

        f32z = lambda: wp.zeros(W, dtype=wp.float32, device=dev)
        i32z = lambda: wp.zeros(W, dtype=wp.int32, device=dev)
        self._sim_time = f32z()
        self._next_time = f32z()
        self._dt_march = wp.full(W, a.dt_inner_init, dtype=wp.float32, device=dev)
        self._dt_march_half = wp.full(W, 0.5 * a.dt_inner_init, dtype=wp.float32, device=dev)
        self._ideal_dt = wp.full(W, a.dt_inner_init, dtype=wp.float32, device=dev)
        self._last_dt_accepted = wp.full(W, a.dt_inner_init, dtype=wp.float32, device=dev)
        self._err = f32z()
        self._argmax = i32z()
        self._limited = i32z()
        self._done = i32z()
        self._world_active = wp.full(W, 1, dtype=wp.int32, device=dev)
        self._substeps_frame = i32z()
        self._fail = i32z()
        self.accepted = wp.zeros(W, dtype=wp.bool, device=dev)
        self.diverged = wp.zeros(W, dtype=wp.bool, device=dev)
        self.accepted_count = i32z()
        self.rejected_count = i32z()
        self.floor_count = i32z()
        # Reject forensics: an unconverged inner solve is indistinguishable
        # from a divergent state in `err` (both carry the sentinel), so the
        # controller telemetry alone cannot say WHY a world rejects. These
        # split it three ways: solve failures, finite over-tolerance rejects
        # (with their error mass), and the accepted steps' error headroom.
        self.solve_fail_count = i32z()
        # Inner-solve effort census: Newton and line-search iterations summed
        # (and Newton max held) per world across every march solve, so the
        # solve stack's depth is readable without leaving the device.
        self.newton_iter_sum = i32z()
        self.newton_iter_max = i32z()
        self.ls_iter_sum = i32z()
        self.accepted_err_sum = f32z()
        self.rejected_finite_count = i32z()
        self.rejected_err_sum = f32z()
        # §3.1 attribution diagnostic: which coordinate is the L∞ argmax on
        # each non-sliver accepted step, pooled over worlds (homogeneous
        # layout, so per-env coordinate indices align across worlds).
        self.argmax_hist = wp.zeros(max(self.nq_per_env, 1), dtype=wp.int32, device=dev)
        # March-continue gate for `wp.capture_while`, plus device-side
        # cumulative counters: python-side counters would freeze under a
        # manager-level CUDA graph capture, where step() records once and
        # replays without re-entering python.
        self._march_continue = wp.zeros(1, dtype=wp.int32, device=dev)
        self._march_iters = wp.zeros(1, dtype=wp.int32, device=dev)
        self._boundary_count = wp.zeros(1, dtype=wp.int32, device=dev)

        # March compaction (opt-in, ICF_MARCH_COMPACT=1): the march runs as two
        # sequential capture_while phases -- a wide phase over all worlds until
        # the unfinished count falls to `_mc_cap`, then a narrow phase that
        # finishes the tail over a compacted active-world list at the fixed
        # width `_mc_cap`. `_march_continue` already holds the unfinished count
        # from the clock updates. `_wide_continue` gates the wide phase on that
        # count exceeding the cap. Default off keeps the single-phase march
        # byte-for-byte.
        self._march_compact = os.environ.get("ICF_MARCH_COMPACT", "0") != "0"
        # Narrow-grid width. The active count on a settled stiff-contact
        # boundary decays fast, so a tier near W/4 covers most of the tail
        # iterations while still shedding ~3/4 of the grid (measured ceiling
        # ~2.2x at W/4 vs ~1.9x at W/16 on the clutter scene at 8192).
        _cap_env = os.environ.get("ICF_MARCH_COMPACT_WIDTH")
        self._mc_cap = int(_cap_env) if _cap_env else max(64, W // 4)
        self._mc_cap = max(1, min(self._mc_cap, max(1, W // 2)))
        self._wide_continue = wp.zeros(1, dtype=wp.int32, device=dev)
        self._active_idx = wp.zeros(W, dtype=wp.int32, device=dev)
        self._active_count = wp.zeros(1, dtype=wp.int32, device=dev)
        # Phase execution counters (device-side so they survive graph replay).
        self._wide_iters = wp.zeros(1, dtype=wp.int32, device=dev)
        self._narrow_iters = wp.zeros(1, dtype=wp.int32, device=dev)

        # Marching states: `cur` is the committed inner state; `full`, `half`
        # and `soln` hold the three step-doubling evals. All are Model.state()
        # clones so the integrate mixin and FK can treat them as real states.
        self._st_cur = model.state()
        self._st_full = model.state()
        self._st_half = model.state()
        self._st_soln = model.state()

        # Only one private FK result is live at a time. The half step consumes
        # its own poses, then commit rebuilds cur even after a rejected trial.
        # Keep independent buffers if any body could be untouched by FK.
        self._reuse_march_fk = model.body_count == model.joint_count
        if self._reuse_march_fk:
            for state in (self._st_cur, self._st_half):
                state.body_q = self.free_motion.body_q
                state.body_qd = self.free_motion.body_v_s

        # Optional narrow-phase re-query (CENIC §V-A: geometry at x^n and
        # x^{n+1/2} for every attempt). Attached by the host that owns the
        # collision pipeline; without one the march runs on the caller's
        # boundary-frozen contact set.
        self._collision_pipeline = None
        self._mask_requery = True

    # ------------------------------------------------------------------ step

    def attach_collision_pipeline(self, pipeline) -> None:
        """Enable mid-march geometry re-query (the paper's 2 queries per step).

        `pipeline.collide(state, contacts)` is launch-only under Newton, so the
        re-queries record into a captured march exactly like every other stage.
        The queries write the caller's `contacts` buffer in place: after
        `step()` it holds the committed-state query the readout solve (and the
        contact sensors) consumed. Worlds already at the control boundary are
        masked out of the mid-march queries when the pipeline supports
        `world_mask` (DEVIATIONS.md; cost only — their evals are discarded by
        the commit mask and the boundary-close readout query is always full).
        Detach with `attach_collision_pipeline(None)`.
        """
        self._collision_pipeline = pipeline
        # The masked pass needs a Newton whose collide() takes world_mask;
        # on older Newtons the march degrades to the full (pre-mask) query.
        supports_mask = False
        if pipeline is not None:
            import inspect

            supports_mask = "world_mask" in inspect.signature(pipeline.collide).parameters
        self._mask_requery = supports_mask

    @property
    def dt(self) -> wp.array:
        """Per-world inner step of the most recent march iteration [s]."""
        return self._dt_march

    def cumulative_substeps(self) -> int:
        """Convex solves issued so far: 3 per march iteration (1 in fixed
        mode) plus one readout solve per boundary. Host transfer; call out of
        the physics loop only."""
        per_iter = 1 if self.adaptive.mode == "fixed" else 3
        return per_iter * int(self._march_iters.numpy()[0]) + int(self._boundary_count.numpy()[0])

    def cumulative_accepted_steps(self) -> int:
        return int(self.accepted_count.numpy().sum())

    def _march_eval(
        self, state, dt_arr, seed, out_state, contacts, control, target_pos, target_qd, pr=None
    ):
        """One convex solve at `dt_arr` from `state`, integrated into `out_state`.

        Passing `pr` reuses the patch build of a previous eval AT THE SAME
        STATE: pools, Jacobians and the dynamics matrix are dt-independent
        (§V-A: the full-step problem's quantities are the first half-step's),
        so only the momentum residual is refreshed at the new dt.
        """
        if pr is None:
            pr = self.contact_patches.compute(
                state, contacts, control=control, dt=dt_arr, kinematics_ready=self._reuse_march_fk
            )
        else:
            self.free_motion.refresh_momentum(dt_arr)
        seed()
        sr = self.contact_solve.solve(
            pr,
            self.free_motion.free_motion_joint_r,
            dt_arr,
            state=state,
            joint_target_pos=target_pos,
            joint_target_vel=target_qd,
            joint_act=None,
            world_active=self._world_active,
        )
        wp.launch(
            _fold_solve_failure,
            dim=self.num_envs,
            inputs=[
                sr.converged_env,
                self.contact_solve.newton_iterations_env,
                self.contact_solve.ls_iterations_total,
                self._fail,
                self.solve_fail_count,
                self.newton_iter_sum,
                self.newton_iter_max,
                self.ls_iter_sum,
            ],
            device=self.model.device,
        )
        self._integrate_state(state, out_state, self.contact_solve.v_flat, dt_arr)
        return pr, sr

    def _march_body(
        self, contacts=None, control=None, target_pos=None, target_qd=None, eff_dt_max=0.0
    ):
        """One march iteration over every world; launch-only, capture-safe."""
        a = self.adaptive
        W = self.num_envs
        dev = self.model.device
        v_flat = self.contact_solve.v_flat
        wp.launch(
            _stage_dt,
            dim=W,
            inputs=[
                self._sim_time,
                self._next_time,
                self._ideal_dt,
                float(a.dt_inner_min),
                float(eff_dt_max),
                float(a.dt_inner_init),
                self._dt_march,
                self._dt_march_half,
                self._limited,
                self._done,
                self._world_active,
                self._fail,
                self._march_iters,
            ],
            device=dev,
        )

        # Geometry query at x^n (CENIC §V-A), shared by the full and first
        # half evals. Re-queried every iteration: after a reject st_cur is
        # unchanged so the query is redundant there, but a data-dependent skip
        # cannot live in a recorded graph (DEVIATIONS.md). Done worlds are
        # masked out of the query (their evals are discarded by the commit
        # mask); the boundary-close readout query below is always full.
        if self._collision_pipeline is not None and contacts is not None:
            if self._mask_requery:
                self._collision_pipeline.collide(self._st_cur, contacts, world_mask=self._world_active)
            else:
                self._collision_pipeline.collide(self._st_cur, contacts)

        # CENIC §V-A with §VI-A warm starts. Every seed is an unconditional
        # full copy into v_flat: nothing from a rejected attempt survives.
        pr_full, _ = self._march_eval(
            self._st_cur,
            self._dt_march,
            lambda: wp.copy(dest=v_flat, src=self._st_cur.joint_qd),
            self._st_full,
            contacts,
            control,
            target_pos,
            target_qd,
        )
        if a.mode == "fixed":
            # The paper's fixed-step mode IS plain ICF at dt_inner_init:
            # commit the single full step, no doubling, NaN guard only.
            st_soln = self._st_full
        else:
            st_soln = self._st_soln
            self._march_eval(
                self._st_cur,
                self._dt_march_half,
                lambda: wp.launch(
                    _seed_half1,
                    dim=self.dof_count,
                    inputs=[self._st_cur.joint_qd, self._st_full.joint_qd, v_flat],
                    device=dev,
                ),
                self._st_half,
                contacts,
                control,
                target_pos,
                target_qd,
                pr=pr_full,
            )
            self.free_motion.forward_kinematics(self._st_half)
            # Geometry query at x^{n+1/2}: the second half step sees contacts
            # born inside the attempt -- the passthrough channel a boundary-
            # frozen contact set cannot see.
            if self._collision_pipeline is not None and contacts is not None:
                if self._mask_requery:
                    self._collision_pipeline.collide(self._st_half, contacts, world_mask=self._world_active)
                else:
                    self._collision_pipeline.collide(self._st_half, contacts)
            self._march_eval(
                self._st_half,
                self._dt_march_half,
                lambda: wp.copy(dest=v_flat, src=self._st_full.joint_qd),
                self._st_soln,
                contacts,
                control,
                target_pos,
                target_qd,
            )

        wp.launch(
            _error_norm,
            dim=W,
            inputs=[
                st_soln.joint_q,
                self._st_full.joint_q,
                st_soln.joint_qd,
                self.nq_per_env,
                self.nv_per_env,
                float(a.rtol / a.tol) if a.tol > 0.0 else 0.0,
                self._fail,
                self._err,
                self._argmax,
            ],
            device=dev,
        )
        self._march_continue.zero_()
        wp.launch(
            _adapt_dt,
            dim=W,
            inputs=[
                float(a.tol),
                float(a.dt_inner_min),
                float(a.dt_inner_init),
                1 if a.mode == "fixed" else 0,
                int(a.max_substeps),
                self._err,
                self._argmax,
                self._dt_march,
                self._ideal_dt,
                self._limited,
                self._done,
                self._sim_time,
                self._next_time,
                self._substeps_frame,
                self.accepted,
                self.diverged,
                self._last_dt_accepted,
                self.accepted_count,
                self.rejected_count,
                self.floor_count,
                self.argmax_hist,
                self.accepted_err_sum,
                self.rejected_finite_count,
                self.rejected_err_sum,
                self._march_continue,
            ],
            device=dev,
        )
        wp.launch(
            _commit,
            dim=(W, max(self.nq_per_env, self.nv_per_env)),
            inputs=[
                self.accepted,
                self.nq_per_env,
                self.nv_per_env,
                st_soln.joint_q,
                st_soln.joint_qd,
                self._st_cur.joint_q,
                self._st_cur.joint_qd,
            ],
            device=dev,
        )
        self.free_motion.forward_kinematics(self._st_cur)

    def _march_body_wide(self, contacts=None, control=None, target_pos=None, target_qd=None, eff_dt_max=0.0):
        """Wide-phase body: one full-width march iteration, then refresh the
        wide-phase gate from the unfinished count `_march_body` just wrote."""
        self._march_body(
            contacts=contacts, control=control, target_pos=target_pos,
            target_qd=target_qd, eff_dt_max=eff_dt_max,
        )
        wp.launch(_bump_counter, dim=1, inputs=[self._wide_iters], device=self.model.device)
        wp.launch(
            _set_wide_continue,
            dim=1,
            inputs=[self._march_continue, self._mc_cap, self._wide_continue],
            device=self.model.device,
        )

    def _march_body_narrow(self, contacts=None, control=None, target_pos=None, target_qd=None, eff_dt_max=0.0):
        """Narrow-phase body: refresh the compacted active-world list for this
        iteration, then run one march iteration whose direction solve is
        launched over that list (width `_mc_cap`)."""
        dev = self.model.device
        self._active_count.zero_()
        wp.launch(
            _build_active_worlds,
            dim=self.num_envs,
            inputs=[self._sim_time, self._next_time, self._active_count, self._active_idx],
            device=dev,
        )
        self._march_body(
            contacts=contacts, control=control, target_pos=target_pos,
            target_qd=target_qd, eff_dt_max=eff_dt_max,
        )
        wp.launch(_bump_counter, dim=1, inputs=[self._narrow_iters], device=dev)

    def _march_two_phase(self, contacts, control, target_pos, target_qd, eff_dt_max):
        """Run the march as a wide phase (all worlds) then a narrow phase over
        the compacted tail. The wide phase uses the full-width solve; the
        narrow phase points the contact solve at the compacted active-world
        list so its direction solve runs at the fixed narrow width."""
        dev = self.model.device
        self.contact_solve.reset_active_set()
        wp.launch(
            _set_wide_continue,
            dim=1,
            inputs=[self._march_continue, self._mc_cap, self._wide_continue],
            device=dev,
        )
        wp.capture_while(
            self._wide_continue,
            while_body=self._march_body_wide,
            contacts=contacts,
            control=control,
            target_pos=target_pos,
            target_qd=target_qd,
            eff_dt_max=eff_dt_max,
        )
        self.contact_solve.set_active_set(self._active_idx, self._active_count, self._mc_cap)
        wp.capture_while(
            self._march_continue,
            while_body=self._march_body_narrow,
            contacts=contacts,
            control=control,
            target_pos=target_pos,
            target_qd=target_qd,
            eff_dt_max=eff_dt_max,
        )
        self.contact_solve.reset_active_set()

    def step(self, state_in, state_out, control, contacts, dt: float) -> None:
        if state_in.requires_grad:
            raise NotImplementedError("SolverICFAdaptive does not support gradients.")
        boundary = float(dt)
        a = self.adaptive
        eff_dt_max = min(a.dt_inner_max, boundary) if a.dt_inner_max is not None else boundary
        model = self.model
        W = self.num_envs
        dev = model.device
        target_q, target_qd = resolve_joint_targets(control)
        target_pos = self._dof_position_target(target_q)
        joint_act = None
        v_flat = self.contact_solve.v_flat
        r = self.free_motion.free_motion_joint_r

        wp.copy(dest=self._st_cur.joint_q, src=state_in.joint_q)
        wp.copy(dest=self._st_cur.joint_qd, src=state_in.joint_qd)
        self._march_continue.zero_()
        wp.launch(
            _open_frame,
            dim=W,
            inputs=[
                boundary, self._sim_time, self._next_time, self._substeps_frame, self.diverged,
                self._march_continue, self._boundary_count,
            ],
            device=dev,
        )
        # The env layer may have written joint coordinates since the last
        # close; body poses must match the joint state the march starts from.
        self.free_motion.forward_kinematics(self._st_cur)

        # The march never reads the unscaled Hessian copy; only the boundary
        # readout (below) publishes it for IcfSolveResult consumers.
        self.contact_solve.emit_hessian = False
        if self._march_compact:
            self._march_two_phase(contacts, control, target_pos, target_qd, float(eff_dt_max))
        else:
            wp.capture_while(
                self._march_continue,
                while_body=self._march_body,
                contacts=contacts,
                control=control,
                target_pos=target_pos,
                target_qd=target_qd,
                eff_dt_max=float(eff_dt_max),
            )

        # Boundary close: publish the committed state, then run ONE readout
        # solve at that state with each world's last-accepted dt. The march's
        # final iteration may be a discarded trial (or, for early-finished
        # worlds, a void eval at an unrelated dt), so its impulses divided by
        # the accepted dt are garbage; the readout makes last_patch_result /
        # last_solve_result / free_motion.body_q all describe one coherent
        # state, which is what the contact-force writeback (and through it the
        # contact sensors and any reward built on them) consumes.
        wp.copy(dest=state_out.joint_q, src=self._st_cur.joint_q)
        wp.copy(dest=state_out.joint_qd, src=self._st_cur.joint_qd)
        wp.copy(dest=self._dt_world, src=self._last_dt_accepted)
        # With re-query attached, the sensor-facing readout also gets the
        # committed state's own contact set (the march may have left the
        # buffer at a rejected attempt's half state).
        if self._collision_pipeline is not None and contacts is not None:
            self._collision_pipeline.collide(self._st_cur, contacts)
        self.contact_solve.emit_hessian = True
        pr = self.contact_patches.compute(
            self._st_cur, contacts, control=control, dt=self._dt_world, kinematics_ready=self._reuse_march_fk
        )
        wp.copy(dest=v_flat, src=self._st_cur.joint_qd)
        sr = self.contact_solve.solve(
            pr,
            r,
            self._dt_world,
            state=self._st_cur,
            joint_target_pos=target_pos,
            joint_target_vel=target_qd,
            joint_act=joint_act,
        )
        # The readout is not committed: restore the committed velocity as the
        # externally visible warm start.
        wp.copy(dest=v_flat, src=self._st_cur.joint_qd)
        self.free_motion.forward_kinematics(state_out)

        self.last_contacts = contacts
        self.last_patch_result = pr
        self.last_solve_result = sr
        self._last_dt = boundary
        self.sim_time += boundary
        self.frame_id += 1

    # ----------------------------------------------------------------- reset

    def reset(self, state, world_mask=None, flags=None) -> None:
        super().reset(state, world_mask=world_mask, flags=flags)
        mask = self._normalize_reset_world_mask(world_mask)
        if mask is None:
            # None means "every world" in the SolverBase contract.
            if not hasattr(self, "_all_worlds_mask"):
                self._all_worlds_mask = wp.full(
                    self.num_envs + 1, True, dtype=wp.bool, device=self.model.device
                )
            mask = self._all_worlds_mask
        wp.launch(
            _reset_adaptive_worlds,
            dim=self.num_envs,
            inputs=[
                mask,
                float(self.adaptive.dt_inner_init),
                self._sim_time,
                self._next_time,
                self._dt_march,
                self._ideal_dt,
                self._last_dt_accepted,
                self._limited,
                self._substeps_frame,
                self.accepted,
                self.diverged,
            ],
            device=self.model.device,
        )

    # ------------------------------------------------------------- telemetry

    def status_summary(self) -> dict:
        """One host transfer per array; read out of the physics loop only."""
        acc = self.accepted_count.numpy()
        rej = self.rejected_count.numpy()
        flo = self.floor_count.numpy()
        sfl = self.solve_fail_count.numpy()
        rfin = self.rejected_finite_count.numpy()
        return {
            "boundaries": int(self._boundary_count.numpy()[0]),
            "march_iterations": int(self._march_iters.numpy()[0]),
            "convex_solves": self.cumulative_substeps(),
            "accepted_total": int(acc.sum()),
            "rejected_total": int(rej.sum()),
            "floor_total": int(flo.sum()),
            "floor_fraction": float(flo.sum() / max(acc.sum(), 1)),
            "diverged_worlds": int(self.diverged.numpy().sum()),
            "solve_failures": int(sfl.sum()),
            "rejected_finite": int(rfin.sum()),
            "accepted_err_mean": float(self.accepted_err_sum.numpy().sum() / max(acc.sum(), 1)),
            "rejected_finite_err_mean": float(self.rejected_err_sum.numpy().sum() / max(rfin.sum(), 1)),
            "newton_iter_sum": int(self.newton_iter_sum.numpy().sum()),
            "newton_iter_max": int(self.newton_iter_max.numpy().max()),
            "ls_iter_sum": int(self.ls_iter_sum.numpy().sum()),
        }
