"""The ICF Newton solve, under CUDA graph conditionals.

Minimizes, per environment and in parallel,

    ℓ(v) = ½vᵀ A v - rᵀv + ℓc(v),

with A the per-env dynamics matrix, r = A v₀ + δt·τ the inverse-dynamics
residual and ℓc the convex constraint cost of the contact patches and the
per-dof gain/limit terms. `r` comes straight out of inverse dynamics, so the
whole objective is available without a linear solve.

On free-body layouts the assembly is block structured and the direction is
factored block-sparse (see CLAUDE.md, "one linear solver"); other layouts keep
the dense paths below.

Everything is graph-capturable: the Newton loop runs under
`wp.capture_while(active_count, ...)`, and every kernel in it is masked by
per-env active flags, so converged environments drop out of the computation
without changing any launch dimension. The line search needs no conditional of
its own -- it is one cooperative-tile launch that runs each environment's whole
root find inside its own block.

Two properties shape the implementation:

  - There are no per-contact Jacobians. Gradients and Hessians are built from
    one 6 x nv body-frame Jacobian per body via per-patch quantities
    (`kernels_contact.py`), so the Jacobian is applied once per patch rather than
    once per contact. The Hessian's GEMM operands are never materialized either:
    the tiled assembly builds them in shared memory as it goes.
  - Evaluating the line search at a trial alpha is O(bodies + contact pairs):
    body velocities advance linearly as V + alpha·U, patch quantities are
    re-evaluated at body level, and the quadratic momentum part is captured
    exactly by two scalars per env computed once per Newton step. The whole
    search runs in one block per env (`ls_solve_tiled`), so its trip count is
    per-environment rather than the maximum over all of them.

Frames, units and the spatial-vector ordering follow `docs/icf.md`.
"""

# NOTE: no `from __future__ import annotations` -- see contact_law.py.
from dataclasses import dataclass

import newton
import warp as wp

from icf_warp.blocked_cholesky import BlockCholeskySolverBatched, single_tile_cholesky_block_dim
from icf_warp.copy_kernels import copy_many, zero_many
from icf_warp.kernels import _make_icf_kernel_table
from icf_warp.kernels_contact import patch_relative_velocities_compact
from icf_warp.kernels_linesearch import (
    ls_commit_compact,
    ls_momentum_coeffs_compact,
    make_ls_solve_tiled,
    reduce_patch_cost_compact,
)
from icf_warp.kernels_newton import (
    assemble_gradient_blocked,
    assemble_gradient_blocked_compact,
    assemble_gradient_terms_compact,
    build_body_patch_maps,
    deactivate_masked_worlds,
    gnorm_partial,
    hessian_base_blocked,
    hessian_base_blocked_compact,
    hessian_diag_pass1,
    hessian_diag_pass1_compact,
    hessian_diag_pass2,
    hessian_diag_pass2_compact,
    hessian_offdiag_blocks,
    hessian_offdiag_blocks_compact,
    make_tiled_hessian_assembly,
    pack_patch_jc,
    reset_pair_patch,
    scale_tol_finalize,
    scale_tol_partial,
    update_active_finalize,
)
from icf_warp.linalg import (
    make_padded_solve_kernels,
    make_tiled_cholesky_kernel,
)
from icf_warp.model_maps import (
    dof_index_maps,
    model_can_have_limit_terms,
    model_can_have_pd_terms,
    model_can_have_velocity_limit_terms,
)
from icf_warp.model_support import check_supported_constraints
from icf_warp.params import IcfParams
from icf_warp.patches import IcfContactPatches, IcfPatchResult

wp.config.enable_backward = False

# Widest matrix `BlockCholeskySolverBatched` will take as a *single* tile, where
# it uses `wp.tile_cholesky_solve` and never spills the factor to memory between
# the factorization and the substitutions. Above 64 that kernel fails to build
# (the tile no longer fits), so wider systems fall back to the blocked walk.
_MAX_SINGLE_TILE = 64

# Widest tile of the *blocked* walk, for matrices too big for a single tile.
_MAX_BLOCKED_TILE = 32


# Rows the tiled Hessian assembly stages per step, as a multiple of 6 so a step
# boundary never splits a patch. Deep k-blocks lose because the staged operands
# stop fitting alongside the n x n accumulator, which is what caps how many
# blocks an SM can host. Measured at robot_h1's shape (n=25, 102 rows), median
# ms per frame at 2048 / 512 worlds:
#
#   12 rows  5.77 / 1.84      24 rows  5.59 / 1.78      48 rows  5.67 / 1.86
#   18 rows  5.64 / 1.84      36 rows  5.64 / 1.77
_HESSIAN_K_BLOCK = 24

# Threads per block for the tiled Hessian *assembly*. 128 was the best of {32,
# 64, 128, 256, 512} on the contraction at that shape, by 1.4x over 256 and 2.7x
# over 64: the assembly is a GEMM, so it wants lanes.
_HESSIAN_TILE_THREADS = 128

# Threads per block for the tiled Cholesky, which is *not* the assembly's shape
# of problem and must not inherit its width -- see
# `single_tile_cholesky_block_dim` for the rule and the measurements behind it.
# Sharing the assembly's 128 cost 2.0x at robot_h1's n=25 and 2.1x at
# robot_anymal_d's n=18.

# Threads per block of the fused line search, one block per environment. Each
# thread strides over the env's contact pairs and dofs, so the useful width is
# max(pairs, dofs) -- a few dozen on every model measured. Rounded to a warp and
# clamped: below a warp the reduction wastes lanes, and past _MAX_LS_THREADS the
# extra warps only add barrier latency to a search whose trip count is 2-3.
#
# 64 measured best of {32, 64, 128} at the shapes that matter (robot_h1, 2048
# worlds: 6.35 / 6.48 / 6.57 ms per frame), and the three are within a couple of
# percent everywhere else, so this is a shallow optimum rather than a cliff.
_MIN_LS_THREADS = 32
_MAX_LS_THREADS = 64


def _ls_block_dim(dof_per_env: int, pair_capacity: int) -> int:
    """Block width of `ls_solve_tiled` for one environment's shape."""
    want = max(int(dof_per_env), int(pair_capacity))
    want = (want + 31) // 32 * 32
    return max(_MIN_LS_THREADS, min(want, _MAX_LS_THREADS))

# Most shared memory per block the tiled assembly may ask for. The tiles are the
# n x n accumulator plus two k x n staging operands, and shared memory is what
# caps how many blocks an SM can host: at 128 threads a block, staying under
# 12.5 KB leaves room for eight blocks (1024 threads) on an Ada SM's 100 KB.
#
# The cutoff is not cosmetic — measured against the thread-per-entry path it
# replaces, on wall clock at 4096 worlds:
#
#   robot_h1        n=25 P=17   7.3 KB   +9.2%
#   robot_anymal_d  n=18 P=13   4.8 KB   +0.9%
#   basic_urdf      n=18 P=13   4.8 KB   -0.6%
#   robot_g1        n=49 P=42  19.0 KB   -3.9%  (-0.7% at 4096)
#
# robot_g1's accumulator alone is 9.6 KB, so no k-block choice brings it under;
# wide models keep the thread-per-entry assembly, which has no such limit — and
# with it `J_pack`/`GJ_pack`, which only that path allocates.
_HESSIAN_TILE_SHARED_BYTES = 12800


def _hessian_k_block(rows: int) -> int:
    """Contraction k-block for an environment with `rows` = 6*P."""
    return max(min(rows, _HESSIAN_K_BLOCK) // 6, 1) * 6


def _default_cholesky_block_size(dof_per_env: int) -> int:
    """Tile width for the `dof_per_env`-square dense Cholesky.

    Up to `_MAX_SINGLE_TILE` the whole matrix is one tile, which puts the solve
    on the single-tile kernel. That is the faster path across the range measured
    on an RTX 4070 (2048 environments, factor+solve alone): at 18 and 25 DOF it
    beats a one-block blocked walk by ~8%, and where the blocked alternative
    needs two tiles it wins outright — 1.3x at 40 DOF, 1.7x at 49, 1.7x at 60.
    Only 56 came out marginally the other way.

    Beyond that the matrix is split into the fewest tiles that keep each within
    `_MAX_BLOCKED_TILE`, then balanced, which also minimizes the padding
    `ceil(n/b)*b - n` at that tile count. Tile *count* dominates padding there:
    on a 49-DOF system an exactly-fitting 7-wide tile — seven blocks, no padding
    at all — measured slower than two 25-wide blocks carrying one padded column.

    Overridden by `IcfParams.cholesky_block_size` when that is not None.
    """
    n = max(int(dof_per_env), 1)
    if n <= _MAX_SINGLE_TILE:
        return n
    blocks = max((n + _MAX_BLOCKED_TILE - 1) // _MAX_BLOCKED_TILE, 1)
    return (n + blocks - 1) // blocks


@dataclass(frozen=True)
class IcfSolveResult:
    """Views into buffers owned by `IcfContactSolve` after `solve()`.

    See docs/icf.md for frames and units. E = num envs, N = dof/env,
    P = patch slots/env. Generalized velocities are in Newton dof order. Float
    arrays
    are f32.
    """

    v_env: wp.array  # [E, N]: solved next-step generalized velocity
    #   v_{n+1} (the minimizer of the ICF cost).              [m/s, rad/s]
    v_flat: wp.array  # same data as v_env, flat [E*N] view (integration input).
    grad: wp.array  # [E, N]: cost gradient ∇ℓ = A v - r - impulse at the
    #   returned v; ~0 at convergence.       [N·s] (per generalized coord)
    hessian: wp.array  # [E, N, N]: per-env Hessian ∇²ℓ = A + Σ JᵀG_BpJ + diag
    #   (gain/limit) at the returned v.        [N·s/m or N·m·s/rad blocks]
    constraint_impulse: wp.array  # [E, N]: generalized contact impulse JᵀΓ
    #   summed over patches (the contact part of the momentum balance). [N·s]
    momentum_cost: wp.array  # [E]: ½vᵀA v - rᵀv, the momentum part of ℓ. [J]
    cost_c: wp.array  # [E]: constraint cost ℓc (contact + gain/limit).      [J]
    patch_Gamma_Bcm_W: wp.array  # spatial [E, P]: per-patch spatial impulse on
    #   body B about its COM, expressed in W, at the solution.  [N·s; N·m·s]
    alpha: wp.array  # [E]: last accepted line-search step length.           [-]
    newton_iterations_env: wp.array  # int [E]: Newton iterations taken.     [-]
    line_search_iterations_env: wp.array  # int [E]: total line-search
    #   (root-find) iterations summed over the env's Newton steps.          [-]
    converged_env: wp.array  # int [E]: 1 if the env met a convergence
    #   criterion, 0 if it hit the iteration cap.                           [-]
    ls_status: wp.array  # int [E]: line-search status/error code (0 = OK;
    #   negative codes flag e.g. a non-descent direction, reported off-graph).

    # Optional (trailing, default None so hand-built results omit it): per-pair
    # contact impulse at C, world frame, A->B, at the solution [E,C] [N·s];
    # consumed by contact-force writeback (SolverICF.update_contacts).
    pair_gamma_W: wp.array | None = None


class IcfContactSolve:
    """Solves the convex ICF problem for every environment in parallel."""

    def __init__(
        self,
        patches: IcfContactPatches,
        *,
        # Required, no default: `IcfParams` is the single definition of every
        # solver default. A default here would be a second one to diverge.
        params: IcfParams,
    ):
        if not isinstance(params, IcfParams):
            raise TypeError(
                f"IcfContactSolve requires an IcfParams, got {type(params).__name__}."
            )
        self.params = params
        block_size = params.cholesky_block_size
        self.patches = patches
        self.model = patches.model
        # Sizes come from the one Layout the patch builder derived from the
        # model, not re-derived here.
        layout = patches.layout
        self.device = layout.device
        self.num_envs = layout.num_envs
        self.dof_per_env = layout.dof_per_env
        self.dof_count = layout.dof_count
        self.body_count = layout.body_count
        self.bodies_per_env = layout.bodies_per_env
        self.num_patches = max(patches.num_patches, 1)
        self.jacobi_shift = float(params.hessian_jacobi_shift)
        self._mode_none = int(newton.JointTargetMode.NONE)

        self.k = _make_icf_kernel_table(params.limit_beta)

        if block_size is None:
            block_size = _default_cholesky_block_size(self.dof_per_env)
        self.block_solver = BlockCholeskySolverBatched(
            max_num_equations=self.dof_per_env,
            batch_size=self.num_envs,
            block_size=int(block_size),
            device=self.device,
            dtype=wp.float32,
        )
        self.padded_dof = self.block_solver.max_num_equations

        # Per-dof constraint (gain/limit) model introspection.
        check_supported_constraints(patches.model)
        dof_maps = dof_index_maps(patches.model, self.device)
        self.dof_coord_index = dof_maps.dof_coord_index
        self.limit_supported = dof_maps.limit_supported
        self._model_can_have_pd_terms = model_can_have_pd_terms(patches.model)
        self._model_can_have_limit_terms = model_can_have_limit_terms(
            patches.model, self.limit_supported
        )
        self._model_can_have_velocity_limit_terms = model_can_have_velocity_limit_terms(
            patches.model, self.limit_supported
        )
        # A model may carry no `joint_velocity_limit` at all (a hand-built
        # `Model` that never went through `finalize`); the gate above is then
        # False and this stand-in is only ever read as a launch argument.
        self.joint_velocity_limit = getattr(patches.model, "joint_velocity_limit", None)

        self._allocate()

    def refresh_dof_constraint_gates(self) -> None:
        """Re-derive whether this model can have PD-gain, joint-limit or
        velocity-limit terms.

        The per-dof constraint kernel is skipped entirely when neither can
        apply, which needs the answer on the host — and the answer is a
        *property of the model*, so a host that writes new `joint_target_ke`,
        `joint_target_kd`, `joint_limit_ke` or `joint_velocity_limit` can
        change it. All three gates are
        read from those arrays with `.numpy()`, so this synchronizes; it is
        meant to run from `SolverICF.notify_model_changed`, once per model
        change, not per step.

        Only the all-off answer costs anything to get wrong: the kernel gates
        each dof on its own `joint_target_mode`, `joint_limit_ke` and
        `joint_velocity_limit` anyway, so
        a stale gate can only drop constraints wholesale, never apply a wrong
        one. That is why the gates exist at all — a model with neither saves
        the launch.
        """
        self._model_can_have_pd_terms = model_can_have_pd_terms(self.model)
        self._model_can_have_limit_terms = model_can_have_limit_terms(
            self.model, self.limit_supported
        )
        self._model_can_have_velocity_limit_terms = model_can_have_velocity_limit_terms(
            self.model, self.limit_supported
        )

    def _allocate(self) -> None:
        E, N, B, P = self.num_envs, self.dof_per_env, self.body_count, self.num_patches
        C = int(self.patches.max_rigid_contact)  # per-env contact-pair capacity
        dev = self.device
        S = wp.float32
        svec3 = self.k.vec3
        smat33 = self.k.mat33
        sspatial = self.k.spatial

        def zeros(shape, dtype=S):
            return wp.zeros(shape, dtype=dtype, device=dev)

        # All buffers follow docs/icf.md (frames W/A/B, units, the
        # [v(3); omega(3)] spatial ordering). Shapes use E envs, N dof/env,
        # B = E*bodies_per_env total bodies, P patch slots/env. Float arrays
        # are f32.

        # Decision variables and search direction (generalized velocities,
        # dof order; flat [E*N] and [E,N] views share storage).   [m/s, rad/s]
        # `v_flat` is also the warm start: it is never cleared between steps,
        # so a solve begins at the previous step's solution with no seeding
        # kernel and no flag. `SolverICF.reset()` is what re-seeds it.
        self.v_flat = zeros(E * N)        # current iterate v_k (flat)
        self.v_env = self.v_flat.reshape((E, N))
        self.dv_flat = zeros(E * N)       # Newton search direction w = -H^-1 g
        self.dv_env = self.dv_flat.reshape((E, N))
        self.r_env = zeros((E, N))        # inverse-dynamics residual r = A v0 + dt*tau

        # Per-body spatial velocities about the COM, expressed in W [m/s; rad/s].
        self.V_WB = zeros(B, dtype=sspatial)      # V_WB at the current v
        self.U_WB = zeros(B, dtype=sspatial)      # U_WB = J·w (search-dir image)
        self.U_AbB_W = zeros((E, P), dtype=sspatial)  # per-patch B-rel-A vel of w
        # There is no V_trial array: the line search's V + alpha*U is formed
        # inline by `eval_patch_quantities`, which is its only consumer.

        # Per-patch constraint data (see eval_patch_quantities outputs):
        #   cost [J]; Gamma_Bcm_W spatial impulse on B about its COM, in W
        #   [N·s;N·m·s]; minus_Gamma_Acm_W the A-side shifted impulse; G_{ww,wv,vv} the 3x3
        #   blocks of the 6x6 patch Hessian G_Bp about B's COM, in W.
        # There is one pool, evaluated at the Newton iterate v. The line search
        # used to keep a second one at v + alpha*w; `ls_trial_terms` contracts
        # the same quantities against the search direction as it derives them,
        # so nothing is stored per patch at a trial point.
        self.pool = {
            "cost": zeros((E, P)),
            "Gamma_Bcm_W": zeros((E, P), dtype=sspatial),
            "minus_Gamma_Acm_W": zeros((E, P), dtype=sspatial),
            "G_ww": zeros((E, P), dtype=smat33),
            "G_wv": zeros((E, P), dtype=smat33),
            "G_vv": zeros((E, P), dtype=smat33),
            # Per-pair contact impulse gamma at C, world frame, A->B [N·s];
            # consumed by contact-force writeback (SolverICF.update_contacts).
            "pair_gamma_W": zeros((E, C), dtype=svec3),
        }

        # Gradient / Hessian (generalized coordinates).
        self.constraint_impulse = zeros((E, N))   # JᵀΓ over patches      [N·s]
        self.grad = zeros((E, N))                 # ∇ℓ = A v - r - impulse [N·s]
        self.hessian = zeros((E, N, N))           # ∇²ℓ = A + XᵀGX + diag
        # GEMM operands for the contact Hessian, for the thread-per-entry path
        # only: rows 6p+r pack the implicit patch Jacobian X_p (J_pack) and
        # G_Bp·X_p (GJ_pack), so that Σ_p X_pᵀ G_Bp X_p = J_packᵀ · GJ_pack (a
        # row contraction). The tiled assembly stages the same operands in
        # shared memory and never materializes them -- at 2048 worlds these are
        # 21 MB each, written and re-read once per Newton iteration -- so it
        # allocates neither. They are sized below, once that choice is made.
        self.J_pack = None
        self.GJ_pack = None
        # Block-structured assembly (uniform 6-dof bodies): compact 12-column
        # packs plus the patch adjacency, sized in `_setup_blocked_assembly`.
        self._blocked_assembly = False
        self._sparse_chol = False
        self.emit_hessian = True
        self.Jc_pack = None
        self.GJc_pack = None

        # Costs (per env) [J]. The trial cost and its two derivatives along the
        # search line are block reductions inside `ls_solve_tiled`, not arrays.
        self.momentum_cost = zeros(E)     # ½vᵀA v - rᵀv
        self.cost_c = zeros(E)            # constraint cost ℓc at v
        self.cost_prev = zeros(E)         # previous-iterate total cost (cost stopping criterion)

        # Per-dof constraints (PD gains + joint limits), diagonal terms.
        self.gain_active = wp.zeros((E, N), dtype=int, device=dev)
        self.gain_K = zeros((E, N))
        self.gain_b = zeros((E, N))
        self.gain_e = zeros((E, N))
        self.limit_lower_active = wp.zeros((E, N), dtype=int, device=dev)
        self.limit_upper_active = wp.zeros((E, N), dtype=int, device=dev)
        self.limit_vhat_lower = zeros((E, N))
        self.limit_vhat_upper = zeros((E, N))
        self.limit_Rinv = zeros((E, N))
        self.dof_impulse = zeros((E, N))
        self.dof_hdiag = zeros((E, N))
        self.a_inv_diag = zeros((E, N))
        self.zero_control = wp.zeros(self.dof_count, dtype=wp.float32, device=dev)
        self._dof_constraints_enabled = 0

        # Convergence bookkeeping (see update_active_conditional).
        self.d_scale = zeros((E, N))          # D_ii = diag(A)^(-1/2)        [-]
        self.scaled_tolerance = zeros(E)      # eps·max(1,||D·r||) threshold
        self.step_norm_sq = zeros(E)          # ||D^-1·Δv||² of the last step
        self.newton_active = wp.zeros(E, dtype=int, device=dev)
        self.converged_env = wp.zeros(E, dtype=int, device=dev)
        self.newton_iterations_env = wp.zeros(E, dtype=int, device=dev)
        self.active_count = wp.zeros(1, dtype=int, device=dev)

        # Exact line search state. The 1-D problem solves
        # f(alpha) = ℓ'(alpha)/(-ℓ'(0)) = 0 over [0, αmax]
        # by Newton-with-bisection. The momentum part of ℓ'(alpha) is the
        # affine `mom_b + mom_a·alpha` (exact, precomputed once per Newton
        # step); the constraint part is recomputed per iterate.
        #
        # Only what outlives the search has an array. The bracket, the step
        # history, the normalizing scale and the three trial accumulators are
        # registers and block reductions inside `ls_solve_tiled`, which runs the
        # whole root find in one launch.
        self.alpha = zeros(E)         # accepted step length α                 [-]
        self.mom_a = zeros(E)         # ΔvᵀAΔv  (curvature of momentum cost)   [J]
        self.mom_b = zeros(E)         # (A v - r)ᵀΔv  (momentum slope at α=0)  [J]
        self.dell0 = zeros(E)         # gradᵀΔv = ℓ'(0); must be < 0 (descent) [J]
        self.ls_status = wp.zeros(E, dtype=int, device=dev)    # 0 OK, <0 error code
        self.ls_iterations = wp.zeros(E, dtype=int, device=dev)        # this step
        self.ls_iterations_total = wp.zeros(E, dtype=int, device=dev)  # summed
        self._ls_block_dim = _ls_block_dim(N, C)
        self._ls_solve = make_ls_solve_tiled(self._ls_block_dim)

        # Dense Cholesky scratch: the padded Hessian, rhs and solution.
        self.chol_a = wp.zeros((E, self.padded_dof, self.padded_dof), dtype=wp.float32, device=dev)
        self.chol_rhs = wp.zeros((E, self.padded_dof, 1), dtype=wp.float32, device=dev)
        self.chol_x = wp.zeros((E, self.padded_dof, 1), dtype=wp.float32, device=dev)
        # Per-row Jacobi scale factors, written by `_hessian_scale_and_rhs` and
        # consumed by the Hessian assembly (to scale `chol_a`) and by the unpack
        # (to undo the change of variables). See linalg.py.
        self.chol_scale = wp.zeros((E, self.padded_dof), dtype=wp.float32, device=dev)
        (
            init_padding_block,
            self._hessian_scale_and_rhs,
            self._unpack_solution,
            self._flag_usable_solution,
        ) = make_padded_solve_kernels()
        # The padding outside the active block is invariant, so it is filled
        # once here; the per-iteration passes write the active block only.
        if self.padded_dof > self.dof_per_env:
            wp.launch(
                init_padding_block,
                dim=(E, self.padded_dof, self.padded_dof),
                inputs=[self.chol_a, self.chol_rhs, self.chol_scale, self.dof_per_env],
                device=dev,
            )
        # Per-env verdict on whether the factorization produced a usable
        # solution; drives the steepest-descent fallback in the unpack.
        self.chol_usable = wp.zeros(E, dtype=int, device=dev)

        # Cooperative-tile Hessian assembly and solve, where the environment is
        # small enough to hold an n x n tile. `_default_cholesky_block_size`
        # already routes those to the single-tile Cholesky, so `padded_dof ==
        # dof_per_env` is exactly the condition. Wider models keep the
        # thread-per-entry assembly and the blocked walk.
        self._tiled_solve = None
        self._tiled_block_dim = _HESSIAN_TILE_THREADS
        self._chol_block_dim = single_tile_cholesky_block_dim(self.dof_per_env)
        k_block = _hessian_k_block(6 * P)
        tile_bytes = 4 * (self.dof_per_env**2 + 2 * k_block * self.dof_per_env)
        if (
            self.padded_dof == self.dof_per_env
            and P > 0
            and tile_bytes <= _HESSIAN_TILE_SHARED_BYTES
        ):
            self._tiled_solve = (
                make_tiled_hessian_assembly(
                    self.dof_per_env, k_block, self._tiled_block_dim
                ),
                make_tiled_cholesky_kernel(self.dof_per_env, self._chol_block_dim),
            )
        else:
            self._setup_blocked_assembly()
            if not self._blocked_assembly:
                self.J_pack = zeros((E, 6 * P, N))
                self.GJ_pack = zeros((E, 6 * P, N))

        self._ones_envs = wp.full(E, 1, dtype=int, device=dev)

        # March-compaction active set. The narrow march tail solves over a
        # compacted world-index list of fixed width `active_dim`, indexing
        # worlds through `active_map` and exiting past `active_count[0]`; a
        # separate set of `*_compact` kernels does that indexing so the
        # full-width (default / training) kernels stay byte-for-byte. Defaults
        # (None map, full count, width E) select the original full-width path.
        import numpy as _np

        # NOTE: `_mc_count`, not `active_count` -- `self.active_count` is the
        # Newton loop's own convergence counter (allocated above), a different
        # quantity that must not be aliased.
        self._identity_map = wp.array(_np.arange(E, dtype=_np.int32), dtype=int, device=dev)
        self._full_count = wp.array([E], dtype=int, device=dev)
        self.active_map = self._identity_map
        self._mc_count = self._full_count
        self.active_dim = E
        self._compacting = False

    def set_active_set(self, active_map, active_count, active_dim: int) -> None:
        """Route the compact solve over a world-index list of width
        `active_dim`; `active_count[0]` bounds the live prefix."""
        self.active_map = active_map
        self._mc_count = active_count
        self.active_dim = int(active_dim)
        self._compacting = True

    def reset_active_set(self) -> None:
        """Restore the full-width path (original kernels)."""
        self.active_map = self._identity_map
        self._mc_count = self._full_count
        self.active_dim = self.num_envs
        self._compacting = False

    def _setup_blocked_assembly(self) -> None:
        """Arm the block-structured Hessian assembly where the layout allows.

        The blocked kernels index a patch's contribution by its two bodies'
        6-column spans, so they require every dof-carrying body to own
        exactly 6 columns (free/floating bodies), spans to be disjoint and
        to cover the env, and the layout to be identical across envs. A
        many-body clutter scene qualifies; an articulated robot (whose
        bodies share their articulation's whole span) keeps the flat
        `J_pack` contraction. One host read of two constant layout maps,
        at construction only.
        """
        import numpy as np

        E, B, N, P = self.num_envs, self.bodies_per_env, self.dof_per_env, self.num_patches
        if P <= 0 or B <= 0:
            return
        cols = self.patches.body_cols.numpy().reshape(E, B)
        starts = self.patches.body_local_dof_start.numpy().reshape(E, B)
        if not ((cols == cols[0]).all() and (starts == starts[0]).all()):
            return
        dof_body = np.full(N, -1, dtype=np.int32)
        dof_local = np.zeros(N, dtype=np.int32)
        for b in range(B):
            c = int(cols[0, b])
            if c == 0:
                continue
            if c != 6:
                return
            s = int(starts[0, b])
            if s < 0 or s + 6 > N or (dof_body[s : s + 6] != -1).any():
                return
            dof_body[s : s + 6] = b
            dof_local[s : s + 6] = np.arange(6, dtype=np.int32)
        if (dof_body < 0).any():
            return
        dev = self.device
        self._dof_body = wp.array(dof_body, dtype=int, device=dev)
        self._dof_local = wp.array(dof_local, dtype=int, device=dev)
        self.Jc_pack = wp.zeros((E, 6 * P, 12), dtype=wp.float32, device=dev)
        self.GJc_pack = wp.zeros((E, 6 * P, 12), dtype=wp.float32, device=dev)
        self._pair_patch = wp.zeros((E, B, B), dtype=int, device=dev)
        self._body_patch_count = wp.zeros((E, B), dtype=int, device=dev)
        self._body_patches = wp.zeros((E, B, P), dtype=int, device=dev)
        self._diag_blk = wp.zeros((E, B, 36), dtype=wp.float32, device=dev)
        self._red_partial = wp.zeros((E, B), dtype=wp.float32, device=dev)
        self._blocked_assembly = True
        # Block-sparse Cholesky over 12-dof (two-body) blocks: needs an even
        # body count so the blocks tile the env, and every body 6-dof.
        # Block width: 24 dofs (four bodies) where it tiles the env -- fewer,
        # larger tile ops shorten the per-env serial chain (measured 0.33 ms
        # vs 0.59 ms for 12-dof blocks vs 0.78 ms dense, 2048 worlds) -- else
        # 12 dofs (two bodies).
        self._sparse_chol = (N % 12 == 0) and (B * 6 == N) and (self.padded_dof == N)
        self._sparse_bs = 24 if N % 24 == 0 else 12
        self._sparse_nb = N // self._sparse_bs

    def _refresh_patch_maps(self, result) -> None:
        """Rebuild the patch adjacency for this solve's patch table."""
        wp.launch(
            reset_pair_patch,
            dim=(self.num_envs, self.bodies_per_env, self.bodies_per_env),
            inputs=[self._pair_patch],
            device=self.device,
        )
        wp.launch(
            build_body_patch_maps,
            dim=(self.num_envs, self.bodies_per_env),
            inputs=[
                self.bodies_per_env,
                result.env_active_patch_count,
                result.patch_pair_count_eff,
                result.patch_body_b_local,
                result.patch_body_a_local,
                self._pair_patch,
                self._body_patch_count,
                self._body_patches,
            ],
            device=self.device,
        )

    def _solve_direction_blocked(self, result) -> None:
        """The thread-per-entry direction solve on the compact patch blocks.

        When `_compacting` the three assembly kernels run over the compacted
        active-world list (`*_compact` variants at width `active_dim`); the
        Cholesky factor/solve and the usability flag stay full-width and
        masked (they are correct either way -- they touch only their own
        env's rows -- and skip inactive envs GPU-side)."""
        N = self.dof_per_env
        adim = self.active_dim
        amap = self.active_map
        acount = self._mc_count
        if self._compacting:
            base_k, d1_k, d2_k, off_k = (
                hessian_base_blocked_compact, hessian_diag_pass1_compact,
                hessian_diag_pass2_compact, hessian_offdiag_blocks_compact,
            )
            pre = [amap, acount]
        else:
            base_k, d1_k, d2_k, off_k = (
                hessian_base_blocked, hessian_diag_pass1, hessian_diag_pass2, hessian_offdiag_blocks,
            )
            pre = []
        wp.launch(
            d1_k,
            dim=(adim, self.bodies_per_env, 36),
            inputs=pre + [
                self.newton_active, self.bodies_per_env,
                result.body_local_dof_start, result.body_cols, result.dynamics_matrix_env,
                result.patch_body_b_local, self._body_patch_count, self._body_patches,
                self.Jc_pack, self.pool["G_ww"], self.pool["G_wv"], self.pool["G_vv"], self.dof_hdiag, self.grad,
                self._diag_blk, self.chol_scale, self.chol_rhs,
            ],
            device=self.device,
        )
        # Under the block-sparse factorization the march reads only masked
        # blocks (the sparse kernel zeroes the unmarked ones itself), so the
        # N*N base pass is needed only when the unscaled Hessian is published.
        if not (self._sparse_chol and not self.emit_hessian):
            wp.launch(
                base_k,
                dim=(adim, N, N),
                inputs=pre + [self.newton_active, int(self.emit_hessian), N, result.dynamics_matrix_env,
                              self.chol_scale, self.hessian, self.chol_a],
                device=self.device,
            )
        wp.launch(
            d2_k,
            dim=(adim, self.bodies_per_env, 36),
            inputs=pre + [
                self.newton_active, int(self.emit_hessian), self.bodies_per_env,
                result.body_local_dof_start, result.body_cols,
                self._diag_blk, self.chol_scale, self.jacobi_shift, self.hessian, self.chol_a,
            ],
            device=self.device,
        )
        wp.launch(
            off_k,
            dim=(adim, self.num_patches, 12),
            inputs=pre + [
                self.newton_active, int(self.emit_hessian), self.bodies_per_env,
                result.env_active_patch_count, result.patch_pair_count_eff,
                result.patch_body_b_local, result.patch_body_a_local,
                result.body_local_dof_start, result.dynamics_matrix_env,
                self.Jc_pack, self.pool["G_ww"], self.pool["G_wv"], self.pool["G_vv"], self.chol_scale,
                self.hessian, self.chol_a,
            ],
            device=self.device,
        )
        if self._sparse_chol:
            self.block_solver.factorize_and_solve_sparse(
                self.chol_a, self.chol_rhs, self.chol_x, self.newton_active, self._pair_patch,
                self._sparse_nb, self._sparse_bs, self._sparse_bs // 6, 64, self.chol_usable,
                active_map=amap if self._compacting else None,
                active_count=acount if self._compacting else None,
                active_dim=adim if self._compacting else None,
            )
        elif self._compacting:
            self.block_solver.factorize_and_solve_masked_compact(
                self.chol_a, self.chol_rhs, self.chol_x, self.dof_per_env,
                self.newton_active, amap, acount, adim,
            )
        else:
            self.block_solver.factorize_and_solve_masked(
                self.chol_a, self.chol_rhs, self.chol_x, self.dof_per_env, self.newton_active
            )
        if not self._sparse_chol:
            # The sparse kernel writes the verdict itself.
            wp.launch(
                self._flag_usable_solution,
                dim=self.num_envs,
                inputs=[self.chol_x, self.dof_per_env, self.chol_usable],
                device=self.device,
            )

    def report_buffer_bytes(self) -> dict[str, int]:
        """Categorized solver-owned buffer sizes for memory benchmarking."""

        def nbytes(arr):
            return 0 if arr is None else int(arr.capacity)

        return {
            "velocities": sum(
                nbytes(a)
                for a in (self.v_flat, self.dv_flat, self.grad,
                          self.constraint_impulse)
            ),
            "body_velocities": sum(
                nbytes(a) for a in (self.V_WB, self.U_WB, self.U_AbB_W)
            ),
            "patch_pools": sum(nbytes(a) for a in self.pool.values()),
            "hessian": nbytes(self.hessian),
            "hessian_gemm_scratch": nbytes(self.J_pack) + nbytes(self.GJ_pack),
            "cholesky": sum(
                nbytes(a)
                for a in (self.chol_a, self.chol_rhs, self.chol_x, self.chol_scale,
                          self.block_solver.L)
            ),
        }

    # -- Evaluation pipeline -------------------------------------------------

    def _launch_eval_patches(self, result, active, dt: wp.array) -> None:
        """eval_patch_quantities at the Newton iterate's body velocities."""
        wp.launch(
            self.k.eval_patch_quantities,
            dim=(self.num_envs, self.num_patches),
            inputs=[
                active,
                result.num_patches,
                self.bodies_per_env,
                dt,
                self.params.contact_stiction_tolerance,
                result.patch_pair_start,
                result.patch_pair_count_eff,
                result.patch_body_b_local,
                result.patch_body_a_local,
                result.patch_p_AB_W,
                result.patch_Rt,
                result.pair_p_BcmC_W,
                result.pair_nhat_AB_W,
                result.pair_stiffness,
                result.pair_fe0,
                result.pair_fn0,
                result.pair_dissipation,
                result.pair_mu_net,
                self.V_WB,
                self.pool["cost"],
                self.pool["Gamma_Bcm_W"],
                self.pool["minus_Gamma_Acm_W"],
                self.pool["G_ww"],
                self.pool["G_wv"],
                self.pool["G_vv"],
                self.pool["pair_gamma_W"],
            ],
            device=self.device,
        )

    def _launch_body_velocities(self, result, v_flat, V_out, active) -> None:
        wp.launch(
            self.k.body_spatial_velocities,
            dim=self.body_count,
            inputs=[
                active,
                result.body_active,
                result.body_jacobian,
                result.body_src_row_start,
                result.body_local_dof_start,
                result.body_cols,
                result.body_col_stride,
                result.body_is_floating,
                v_flat,
                self.dof_per_env,
                self.bodies_per_env,
                V_out,
            ],
            device=self.device,
        )

    def _advance_body_velocities(self, result, active) -> None:
        """V_WB += alpha U_WB, in place of recomputing J v. See the kernel."""
        wp.launch(
            self.k.advance_body_velocities,
            dim=self.body_count,
            inputs=[
                active,
                result.body_active,
                self.alpha,
                self.U_WB,
                self.bodies_per_env,
            ],
            outputs=[self.V_WB],
            device=self.device,
        )

    def _eval_state(
        self,
        result,
        dt: wp.array,
        active,
        *,
        after_line_search: bool = False,
        accumulators_zeroed: bool = False,
    ) -> None:
        """Evaluate V_WB, patch quantities, impulse, gradient and costs at v.

        Four launches once the cost accumulators are clear (the Newton loop
        clears them in the launch before, a standalone call clears them here):
        body velocities, patch quantities, every per-dof term in one pass, and
        the patch-cost reduction. The per-dof terms must reach `cost_c` before
        the patch terms; see `assemble_gradient_terms`.

        `after_line_search` says the caller has just committed `v += alpha dv`,
        which lets the first of those launches advance `V_WB` by the step the
        search accepted rather than re-forming `J v` -- the same answer for a
        fifth of the memory traffic, since `J` is a constant of the Newton loop.
        Only the evaluation *before* the loop has no such step behind it.
        """
        if not accumulators_zeroed:
            zero_many(self.momentum_cost, self.cost_c)
        if after_line_search:
            self._advance_body_velocities(result, active)
        else:
            self._launch_body_velocities(result, self.v_flat, self.V_WB, active)
        self._launch_eval_patches(result, active, dt)
        _gc = self._compacting
        _pre = [self.active_map, self._mc_count] if _gc else []
        if self._blocked_assembly:
            _grad_k = assemble_gradient_blocked_compact if _gc else assemble_gradient_blocked
            _grad_extra = [self._dof_body, self._body_patch_count, self._body_patches]
        else:
            _grad_k = assemble_gradient_terms_compact if _gc else self.k.assemble_gradient_terms
            _grad_extra = []
        wp.launch(
            _grad_k,
            dim=(self.active_dim, self.dof_per_env),
            inputs=_pre + [
                active,
                result.num_patches,
            ] + _grad_extra + [
                self.dof_per_env,
                self.bodies_per_env,
                int(self._dof_constraints_enabled),
                dt,
                result.patch_pair_count_eff,
                result.patch_body_b_local,
                result.patch_body_a_local,
                result.body_jacobian,
                result.body_src_row_start,
                result.body_local_dof_start,
                result.body_cols,
                result.body_col_stride,
                result.body_is_floating,
                self.pool["Gamma_Bcm_W"],
                self.pool["minus_Gamma_Acm_W"],
                self.gain_active,
                self.gain_K,
                self.gain_b,
                self.gain_e,
                self.limit_lower_active,
                self.limit_upper_active,
                self.limit_vhat_lower,
                self.limit_vhat_upper,
                self.limit_Rinv,
                result.dynamics_matrix_env,
                self.v_env,
                self.r_env,
                self.constraint_impulse,
                self.dof_impulse,
                self.dof_hdiag,
                self.grad,
                self.momentum_cost,
                self.cost_c,
            ],
            device=self.device,
        )
        wp.launch(
            reduce_patch_cost_compact if _gc else self.k.reduce_patch_cost,
            dim=(self.active_dim, self.num_patches),
            inputs=_pre + [
                active,
                result.num_patches,
                result.patch_pair_count_eff,
                self.pool["cost"],
                self.cost_c,
            ],
            device=self.device,
        )

    def _update_active(self, max_iterations: int, *, closing_an_iteration: bool) -> None:
        self.active_count.zero_()
        if self._blocked_assembly:
            wp.launch(
                gnorm_partial,
                dim=(self.num_envs, self.bodies_per_env),
                inputs=[self.bodies_per_env, self.patches.body_local_dof_start, self.patches.body_cols,
                        self.newton_active, self.d_scale, self.grad, self._red_partial],
                device=self.device,
            )
            wp.launch(
                update_active_finalize,
                dim=self.num_envs,
                inputs=[
                    self.bodies_per_env,
                    int(max_iterations),
                    int(closing_an_iteration),
                    self._red_partial,
                    self.scaled_tolerance,
                    self.momentum_cost,
                    self.cost_c,
                    self.cost_prev,
                    self.step_norm_sq,
                    self.ls_iterations,
                    self.ls_iterations_total,
                    self.newton_iterations_env,
                    self.newton_active,
                    self.converged_env,
                    self.active_count,
                ],
                device=self.device,
            )
            return
        wp.launch(
            self.k.update_active_conditional,
            dim=self.num_envs,
            inputs=[
                self.dof_per_env,
                int(max_iterations),
                int(closing_an_iteration),
                self.d_scale,
                self.grad,
                self.scaled_tolerance,
                self.momentum_cost,
                self.cost_c,
                self.cost_prev,
                self.step_norm_sq,
                self.ls_iterations,
                self.ls_iterations_total,
                self.newton_iterations_env,
                self.newton_active,
                self.converged_env,
                self.active_count,
            ],
            device=self.device,
        )

    # -- Newton direction ------------------------------------------------------

    def _solve_direction_tiled(self, result) -> None:
        """Assemble H, scale it and solve, as two cooperative-tile launches.

        Same stages as the thread-per-entry path and the same outputs
        (`hessian`, `chol_scale`, `chol_rhs`, `chol_x`, `chol_usable`), so the
        unpack below is shared. The order differs: here the diagonal is read
        back off the assembled Hessian rather than re-derived, because the
        matmul has already produced it -- and each block does that, and the
        usability scan, on its own outputs, so neither needs a launch.
        """
        assemble, factor_solve = self._tiled_solve
        E, N = self.num_envs, self.dof_per_env
        wp.launch_tiled(
            assemble,
            dim=E,
            inputs=[
                self.newton_active,
                self.dof_per_env,
                self.bodies_per_env,
                result.env_active_patch_count,
                result.patch_pair_count_eff,
                result.patch_body_b_local,
                result.patch_body_a_local,
                result.patch_p_AB_W,
                result.body_jacobian,
                result.body_src_row_start,
                result.body_local_dof_start,
                result.body_cols,
                result.body_col_stride,
                self.pool["G_ww"],
                self.pool["G_wv"],
                self.pool["G_vv"],
                result.dynamics_matrix_env,
                self.dof_hdiag,
                self.grad,
                self.hessian,
                self.chol_scale,
                self.chol_rhs,
            ],
            block_dim=self._tiled_block_dim,
            device=self.device,
        )
        wp.launch_tiled(
            factor_solve,
            dim=E,
            inputs=[
                self.newton_active,
                self.hessian,
                self.chol_scale,
                self.chol_rhs.reshape((E, N)),
                self.jacobi_shift,
                self.block_solver.L,
                self.chol_x.reshape((E, N)),
                self.chol_usable,
                self.dv_env,
            ],
            block_dim=self._chol_block_dim,
            device=self.device,
        )

    def _solve_newton_direction(self, result) -> None:
        """Solve H dv = -g per active env, leaving dv in `self.dv_env`.

        H = A + Σ_p X_pᵀ G_Bp X_p + diag(dof_hdiag) is assembled from the
        per-patch quantities, Jacobi-rescaled, and factored. Inactive envs are
        skipped GPU-side, so the launch dimensions stay static and the whole
        thing is graph-capturable.

        Two paths. The tiled one assembles and factors an environment on one
        cooperative tile and stages the assembly's operands in shared memory, so
        it needs no global scratch at all. The thread-per-entry fallback, for
        environments too wide for that tile, first packs those operands into
        `J_pack`/`GJ_pack` and contracts them from there.
        """
        if self._tiled_solve is not None:
            self._solve_direction_tiled(result)
        elif self._blocked_assembly:
            self._solve_direction_blocked(result)
        else:
            wp.launch(
                self.k.pack_patch_hessian_products,
                dim=(self.num_envs, self.num_patches, self.dof_per_env),
                inputs=[
                    self.newton_active,
                    result.num_patches,
                    self.dof_per_env,
                    self.bodies_per_env,
                    result.env_active_patch_count,
                    result.patch_pair_count_eff,
                    result.patch_body_b_local,
                    result.patch_body_a_local,
                    result.patch_p_AB_W,
                    result.body_jacobian,
                    result.body_src_row_start,
                    result.body_local_dof_start,
                    result.body_cols,
                    result.body_col_stride,
                    self.pool["G_ww"],
                    self.pool["G_wv"],
                    self.pool["G_vv"],
                    self.J_pack,
                    self.GJ_pack,
                ],
                device=self.device,
            )

            # Row scales first: scaling H[i,j] needs H_ii and H_jj, so the
            # diagonal of the contraction has to exist before the full matrix is
            # assembled.
            wp.launch(
                self._hessian_scale_and_rhs,
                dim=(self.num_envs, self.dof_per_env),
                inputs=[
                    self.newton_active,
                    result.env_active_patch_count,
                    self.dof_per_env,
                    result.dynamics_matrix_env,
                    self.J_pack,
                    self.GJ_pack,
                    self.dof_hdiag,
                    self.grad,
                    self.chol_scale,
                    self.chol_rhs,
                ],
                device=self.device,
            )
            wp.launch(
                self.k.hessian_from_products,
                dim=(self.num_envs, self.dof_per_env, self.dof_per_env),
                inputs=[
                    self.newton_active,
                    result.env_active_patch_count,
                    self.dof_per_env,
                    result.dynamics_matrix_env,
                    self.J_pack,
                    self.GJ_pack,
                    self.dof_hdiag,
                    self.chol_scale,
                    self.jacobi_shift,
                    self.hessian,
                    self.chol_a,
                ],
                device=self.device,
            )
            self.block_solver.factorize_and_solve_masked(
                self.chol_a, self.chol_rhs, self.chol_x, self.dof_per_env, self.newton_active
            )
            # The tiled path's factorization writes this itself; the blocked
            # walk has no per-env block to hang it on, so it takes a launch.
            wp.launch(
                self._flag_usable_solution,
                dim=self.num_envs,
                inputs=[self.chol_x, self.dof_per_env, self.chol_usable],
                device=self.device,
            )
        if self._tiled_solve is not None:
            return  # the tiled factor-solve unpacked into dv_env itself
        wp.launch(
            self._unpack_solution,
            dim=(self.num_envs, self.padded_dof),
            inputs=[
                self.chol_x,
                self.chol_rhs,
                self.dv_env,
                self.chol_scale,
                self.chol_usable,
                self.dof_per_env,
            ],
            device=self.device,
        )

    # -- Exact line search ------------------------------------------------------

    def _run_exact_line_search(
        self, result, dt: wp.array, *, alpha_max: float, ls_tolerance: float, max_ls_iterations: int
    ) -> None:
        """Find the minimizer of ℓ along `dv`, leaving it in `self.alpha`.

        Three preparatory launches for the search-direction data — U_WB = J·dv,
        its per-patch image, and the exact quadratic momentum coefficients — and
        then one launch for the entire root find: `ls_solve_tiled` gives each
        environment a block, which evaluates the trial derivatives, reduces them
        across its threads, steps the bracket and loops on its own. Nothing about
        the search crosses a launch boundary, so an environment that converges in
        one trip pays for one trip.
        """
        # Search-direction data: U_WB = J dv, per-patch U, momentum coeffs.
        self._launch_body_velocities(result, self.dv_flat, self.U_WB, self.newton_active)
        _gc = self._compacting
        _pre = [self.active_map, self._mc_count] if _gc else []
        wp.launch(
            patch_relative_velocities_compact if _gc else self.k.patch_relative_velocities,
            dim=(self.active_dim, self.num_patches),
            inputs=_pre + [
                self.newton_active,
                result.num_patches,
                self.bodies_per_env,
                result.patch_pair_count_eff,
                result.patch_body_b_local,
                result.patch_body_a_local,
                result.patch_p_AB_W,
                self.U_WB,
                self.U_AbB_W,
            ],
            device=self.device,
        )
        # Accumulated with atomics over the env's dofs, so clear first.
        zero_many(self.mom_a, self.mom_b, self.dell0)
        wp.launch(
            ls_momentum_coeffs_compact if _gc else self.k.ls_momentum_coeffs,
            dim=(self.active_dim, self.dof_per_env),
            inputs=_pre + [
                self.newton_active,
                self.dof_per_env,
                result.dynamics_matrix_env,
                self.grad,
                self.constraint_impulse,
                self.dof_impulse,
                self.dv_env,
                self.mom_a,
                self.mom_b,
                self.dell0,
            ],
            device=self.device,
        )
        wp.launch_tiled(
            self._ls_solve,
            dim=self.num_envs,
            inputs=[
                self.dof_per_env,
                self.bodies_per_env,
                int(self._dof_constraints_enabled),
                dt,
                self.params.contact_stiction_tolerance,
                float(alpha_max),
                float(ls_tolerance),
                int(max_ls_iterations),
                self.newton_active,
                self.mom_a,
                self.mom_b,
                self.dell0,
                self.momentum_cost,
                self.cost_c,
                result.env_pair_total,
                result.pair_patch,
                result.patch_body_b_local,
                result.patch_body_a_local,
                result.patch_p_AB_W,
                result.patch_Rt,
                result.pair_p_BcmC_W,
                result.pair_nhat_AB_W,
                result.pair_stiffness,
                result.pair_fe0,
                result.pair_fn0,
                result.pair_dissipation,
                result.pair_mu_net,
                self.V_WB,
                self.U_WB,
                self.U_AbB_W,
                self.gain_active,
                self.gain_K,
                self.gain_b,
                self.gain_e,
                self.limit_lower_active,
                self.limit_upper_active,
                self.limit_vhat_lower,
                self.limit_vhat_upper,
                self.limit_Rinv,
                self.v_env,
                self.dv_env,
                self.alpha,
                self.ls_status,
                self.ls_iterations,
            ],
            block_dim=self._ls_block_dim,
            device=self.device,
        )


    # -- Newton loop -------------------------------------------------------------

    def _newton_body(
        self,
        *,
        result,
        dt: wp.array,
        max_iterations: int,
        alpha_max: float,
        ls_tolerance: float,
        max_ls_iterations: int,
    ) -> None:
        self._solve_newton_direction(result)
        self._run_exact_line_search(
            result,
            dt,
            alpha_max=float(alpha_max),
            ls_tolerance=float(ls_tolerance),
            max_ls_iterations=int(max_ls_iterations),
        )
        self.step_norm_sq.zero_()
        _gc = self._compacting
        _pre = [self.active_map, self._mc_count] if _gc else []
        wp.launch(
            ls_commit_compact if _gc else self.k.ls_commit,
            dim=(self.active_dim, self.dof_per_env),
            inputs=_pre + [
                self.dof_per_env,
                self.newton_active,
                self.alpha,
                self.dv_env,
                self.d_scale,
                self.v_env,
                self.v_flat,
                self.step_norm_sq,
                self.momentum_cost,
                self.cost_c,
            ],
            device=self.device,
        )
        self._eval_state(
            result, dt, self.newton_active, after_line_search=True, accumulators_zeroed=True
        )
        self._update_active(int(max_iterations), closing_an_iteration=True)

    def _newton_loop_capture(
        self,
        *,
        result,
        dt: wp.array,
        max_iterations: int,
        alpha_max: float,
        ls_tolerance: float,
        max_ls_iterations: int,
    ) -> None:
        self._eval_state(result, dt, self.newton_active, accumulators_zeroed=True)
        self._update_active(int(max_iterations), closing_an_iteration=False)
        wp.capture_while(
            self.active_count,
            while_body=self._newton_body,
            result=result,
            dt=dt,
            max_iterations=int(max_iterations),
            alpha_max=float(alpha_max),
            ls_tolerance=float(ls_tolerance),
            max_ls_iterations=int(max_ls_iterations),
        )

    # -- Entry point ---------------------------------------------------------------

    def _build_dof_constraints(
        self,
        joint_target_pos,
        joint_target_vel,
        joint_act,
        dt: wp.array,
    ) -> None:
        """Build the per-dof PD-gain, joint-limit and velocity-limit data.

        The three target arrays are DOF-indexed `wp.array`s or None; the caller
        has already gathered `joint_target_q` out of its per-joint indexing (see
        `SolverIntegrateMixin._dof_position_target`) so nothing here has to.
        """
        has_pd = self._model_can_have_pd_terms and joint_target_pos is not None
        has_limits = self._model_can_have_limit_terms
        has_vel_limits = self._model_can_have_velocity_limit_terms
        self._dof_constraints_enabled = 1 if (has_pd or has_limits or has_vel_limits) else 0
        if not self._dof_constraints_enabled:
            zero_many(self.dof_impulse, self.dof_hdiag)
            return

        # Free motion already snapshotted this step's `joint_q` — same source
        # array, same step, taken in `IcfContactPatches.compute()` just before
        # this runs — so read its copy rather than making a second one.
        joint_q_input = self.patches.free_motion.joint_q_input

        def or_zero(arr):
            return arr if arr is not None else self.zero_control

        wp.launch(
            self.k.build_dof_constraints,
            dim=(self.num_envs, self.dof_per_env),
            inputs=[
                1 if has_pd else 0,
                1 if has_limits else 0,
                1 if has_vel_limits else 0,
                self.dof_per_env,
                dt,
                self._mode_none,
                self.dof_coord_index,
                self.model.joint_target_mode,
                self.model.joint_target_ke,
                self.model.joint_target_kd,
                self.model.joint_effort_limit,
                joint_q_input,
                or_zero(joint_target_pos),
                or_zero(joint_target_vel),
                or_zero(joint_act),
                self.limit_supported,
                self.model.joint_limit_lower,
                self.model.joint_limit_upper,
                self.model.joint_limit_ke,
                or_zero(self.joint_velocity_limit),
                self.a_inv_diag,
                self.gain_active,
                self.gain_K,
                self.gain_b,
                self.gain_e,
                self.limit_lower_active,
                self.limit_upper_active,
                self.limit_vhat_lower,
                self.limit_vhat_upper,
                self.limit_Rinv,
            ],
            device=self.device,
        )

    def solve(
        self,
        result: IcfPatchResult,
        r: wp.array,
        dt: wp.array,
        *,
        state=None,
        joint_target_pos: wp.array | None = None,
        joint_target_vel: wp.array | None = None,
        joint_act: wp.array | None = None,
        world_active: wp.array | None = None,
    ) -> IcfSolveResult:
        """Minimize ℓ(v) = ½vᵀA v - rᵀv + ℓc(v); on return `v_flat` holds v_{n+1}.

        The first Newton iterate is whatever `v_flat` already holds — the
        previous step's solution, so every step warm-starts, and there is
        nothing to seed and no first-step flag. `SolverICF.reset()` re-seeds it
        from the state's velocity when a world is reset.

        Args:
          result:      the patch constraints for this step.
          r:           the inverse-dynamics residual r = A v₀ + δt·τ, flat in
            Newton dof order. It is the only momentum input the objective needs.
          dt:          per-world time step δt, an f32 device array with one
            entry per world.                                              [s]
          state:       present iff the per-dof gain/limit/velocity-limit
            constraints should be
            built at all; without it, only contact constraints act.
          joint_target_pos/vel, joint_act: PD targets and feed-forward effort in
            DOF order, or None for "no actuation".

        Convergence and line-search settings come from `self.params`. To vary
        one, build the solve with `dataclasses.replace(params, ...)` -- there is
        no per-call override, so `IcfParams` stays the only place they live.
        """
        E, N = self.num_envs, self.dof_per_env
        p = self.params
        tolerance = p.newton_tolerance
        max_iterations = p.newton_max_iterations
        alpha_max = p.line_search_alpha_max
        ls_tolerance = p.line_search_tolerance
        max_ls_iterations = p.line_search_max_iterations
        # Momentum arrives flat in dof order; snapshot it into solver-owned
        # scratch. The velocity iterate needs no snapshot: `v_flat` is both the
        # warm start and the iterate.
        copy_many((r, self.r_env.reshape(E * N)))

        if self._blocked_assembly:
            wp.launch(
                scale_tol_partial,
                dim=(E, self.bodies_per_env),
                inputs=[self.bodies_per_env, result.body_local_dof_start, result.body_cols,
                        result.dynamics_matrix_env, self.r_env, self.d_scale, self.a_inv_diag,
                        self._red_partial],
                device=self.device,
            )
            wp.launch(
                scale_tol_finalize,
                dim=E,
                inputs=[self.bodies_per_env, float(tolerance), self._red_partial, self.scaled_tolerance],
                device=self.device,
            )
        else:
            wp.launch(
                self.k.compute_scale_and_tolerance,
                dim=E,
                inputs=[
                    N,
                    float(tolerance),
                    result.dynamics_matrix_env,
                    self.r_env,
                    self.d_scale,
                    self.a_inv_diag,
                    self.scaled_tolerance,
                ],
                device=self.device,
            )

        if self._blocked_assembly:
            self._refresh_patch_maps(result)

        if state is not None:
            self._build_dof_constraints(
                joint_target_pos, joint_target_vel, joint_act, dt
            )
        else:
            self._dof_constraints_enabled = 0
            zero_many(self.dof_impulse, self.dof_hdiag)

        # Every env enters the Newton loop, including those with no constraints
        # at all: there ℓ is the plain quadratic ½vᵀA v - rᵀv, so the first
        # Newton direction is the exact step to A⁻¹r, the line search takes
        # α = 1 without iterating, and the env converges after one iteration.
        wp.launch(
            self.k.init_newton_state,
            dim=E,
            inputs=[
                self.newton_active,
                self.converged_env,
                self.newton_iterations_env,
                self.ls_iterations_total,
                self.momentum_cost,
                self.cost_c,
            ],
            device=self.device,
        )
        # March-level dropout: worlds already at their control boundary start
        # inactive so the Newton loop skips their (discarded) solve entirely.
        # Fixed launch shape, so capture-safe; active worlds are untouched.
        if world_active is not None:
            wp.launch(
                deactivate_masked_worlds,
                dim=E,
                inputs=[world_active, self.newton_active, self.converged_env],
                device=self.device,
            )

        if self._blocked_assembly:
            # The patch Jacobian is a constant of the Newton loop; pack it once
            # here, for the worlds the loop will actually solve.
            wp.launch(
                pack_patch_jc,
                dim=(E, self.num_patches, 12),
                inputs=[
                    self.newton_active,
                    result.num_patches,
                    self.bodies_per_env,
                    result.env_active_patch_count,
                    result.patch_pair_count_eff,
                    result.patch_body_b_local,
                    result.patch_body_a_local,
                    result.patch_p_AB_W,
                    result.body_jacobian,
                    result.body_src_row_start,
                    result.body_cols,
                    result.body_col_stride,
                    self.Jc_pack,
                ],
                device=self.device,
            )
        self._newton_loop_capture(
            result=result,
            dt=dt,
            max_iterations=int(max_iterations),
            alpha_max=float(alpha_max),
            ls_tolerance=float(ls_tolerance),
            max_ls_iterations=int(max_ls_iterations),
        )

        return IcfSolveResult(
            v_env=self.v_env,
            v_flat=self.v_flat,
            grad=self.grad,
            hessian=self.hessian,
            constraint_impulse=self.constraint_impulse,
            momentum_cost=self.momentum_cost,
            cost_c=self.cost_c,
            patch_Gamma_Bcm_W=self.pool["Gamma_Bcm_W"],
            pair_gamma_W=self.pool["pair_gamma_W"],
            alpha=self.alpha,
            newton_iterations_env=self.newton_iterations_env,
            line_search_iterations_env=self.ls_iterations_total,
            converged_env=self.converged_env,
            ls_status=self.ls_status,
        )


__all__ = ["IcfContactSolve", "IcfSolveResult"]
