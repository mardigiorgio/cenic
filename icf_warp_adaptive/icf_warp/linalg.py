"""Dense linear-solve packing kernels and model-introspection maps.

Three pieces the ICF Newton solve needs that are not themselves contact math:

1. `make_padded_solve_kernels` — the pack/unpack kernels that move the assembled
   Hessian and gradient into the padded, batched layout the blocked Cholesky
   solver wants, and read the solution back out. Padding to a fixed
   `padded_dof` keeps every environment the same shape so the factorization is
   one batched launch under a CUDA graph.

2. `make_tiled_cholesky_kernel` — the Jacobi-scaled dense Cholesky factor and
   solve for one environment on one cooperative tile. The Hessian *assembly*
   that feeds it is not here: it reads body Jacobians and patch topology, so it
   lives with the rest of the contact math in `kernels_newton.py`.

3. `SolveModelMapsMixin` — DOF/coordinate index maps and the "does this model
   carry PD or joint-limit terms at all" checks. Both are pure model
   introspection done once at construction; the answers gate whether the solve
   launches the PD/limit kernels each iteration.
"""

# NB: deliberately no `from __future__ import annotations` here. The kernels
# below are generated inside a closure and take `dtype` from it via their
# *annotations*. PEP 563 would turn those annotations into strings, which do
# not count as references when Python decides which closure cells to create,
# so `dtype` would be missing at kernel-build time (NameError).
from functools import cache

import warp as wp

wp.config.enable_backward = False


@cache
def make_padded_solve_kernels(dtype=wp.float32):
    """Build the kernels supporting the padded dense solve.

    A **symmetric Jacobi (diagonal) rescaling** is applied on the way in — the
    row scales here, the scaling itself folded into the Hessian assembly — and
    undone by the unpack, so the factorization sees a matrix with unit
    diagonal. This is an exact change of variables, not a regularization: with
    `S = diag(1/sqrt(H_ii))`, solving `(S H S) y = -S g` and returning `dv = S y`
    gives the same `dv` as solving `H dv = -g`.

    It is here because f32 cannot factor the raw Hessian on stiff scenes. `H`
    is `A + Σ JᵀG J + diag`, and the two terms have wildly different scales: a
    Franka arm has DOFs whose effective inertia is ~1e-6 (small links, no
    armature) while a hydroelastic contact at k = 1e9 N/m contributes entries
    ~1e4. The assembled diagonal then spans eight orders of magnitude, the
    Schur-complement updates cancel catastrophically, and a pivot that should be
    positive goes negative — `wp.tile_cholesky` takes its square root and the
    whole solve becomes NaN. Equalizing the diagonal removes that spread, which
    is the part of the conditioning the factorization actually chokes on.

    Cached so repeated solver constructions reuse one compiled module.
    """
    # Below this the diagonal carries no usable information in f32, so the row
    # is left unscaled rather than amplified by an enormous factor.
    tiny = dtype(1.0e-30)

    @wp.func
    def _row_scale(d: dtype) -> dtype:
        if d > tiny:
            return dtype(1.0) / wp.sqrt(d)
        return dtype(1.0)

    @wp.kernel(module="unique")
    def _init_padding_block(
        chol_a: wp.array(dtype=dtype, ndim=3),
        rhs: wp.array(dtype=dtype, ndim=3),
        scale: wp.array(dtype=dtype, ndim=2),
        active_size: int,
    ):
        """One-time fill of everything outside the active block.

        Identity on the padding diagonal keeps the padded matrix SPD so the
        batched factorization succeeds regardless of the active size; the scaled
        active block also has unit diagonal, so the padding sits on the same
        scale as the rest rather than dwarfing it.

        The padding never changes — its extent is fixed by `dof_per_env` and the
        Cholesky tile width — so it is written once at allocation instead of on
        every Newton iteration, which is what lets the per-iteration pass touch
        the active block alone.
        """
        env, i, j = wp.tid()
        if i < active_size and j < active_size:
            return
        if i == j:
            chol_a[env, i, j] = dtype(1.0)
        else:
            chol_a[env, i, j] = dtype(0.0)
        if j == 0:
            scale[env, i] = dtype(1.0)
            rhs[env, i, 0] = dtype(0.0)

    @wp.kernel(module="unique")
    def _hessian_scale_and_rhs(
        active: wp.array(dtype=int),
        env_active_patch_count: wp.array(dtype=int),
        active_size: int,
        a_env: wp.array(dtype=dtype, ndim=3),
        J_pack: wp.array(dtype=dtype, ndim=3),
        GJ_pack: wp.array(dtype=dtype, ndim=3),
        dof_hdiag: wp.array(dtype=dtype, ndim=2),
        grad: wp.array(dtype=dtype, ndim=2),
        scale: wp.array(dtype=dtype, ndim=2),
        rhs: wp.array(dtype=dtype, ndim=3),
    ):
        """Jacobi row scales and the scaled right-hand side, ahead of the Hessian.

        Re-derives the *diagonal* of H by the same contraction
        `hessian_from_products` uses for the full matrix. That is deliberate
        duplication: the scale for entry (i, j) needs H_ii and H_jj, which
        belong to other threads, so a kernel assembling H cannot also scale it
        without either a second pass over the matrix or recomputing two diagonal
        entries per thread. Recomputing the diagonal once, in its own pass, is
        1/N of the contraction — far cheaper than the full extra read+write of an
        N x N matrix that the separate pack used to cost.
        """
        env, i = wp.tid()
        if i >= active_size:
            return
        if active[env] == 0:
            # Leaving a converged env's row alone is what the pack did too: it
            # rescaled a Hessian this iteration did not rewrite, so it kept
            # reproducing the value already here.
            return
        h = a_env[env, i, i]
        num_rows = 6 * env_active_patch_count[env]
        for r in range(num_rows):
            h += J_pack[env, r, i] * GJ_pack[env, r, i]
        h += dof_hdiag[env, i]
        si = _row_scale(h)
        scale[env, i] = si
        rhs[env, i, 0] = -grad[env, i] * si

    @wp.kernel(module="unique")
    def _flag_usable_solution(
        src: wp.array(dtype=dtype, ndim=3),
        active_size: int,
        usable: wp.array(dtype=int),
    ):
        """Per environment: is the factorization's solution finite throughout?

        One thread per environment scanning `active_size` entries. A single NaN
        anywhere means the whole solve is garbage, so this is a per-environment
        verdict, never per entry — mixing good rows with fallback rows would
        produce a direction that is neither.
        """
        env = wp.tid()
        ok = int(1)
        for i in range(active_size):
            v = src[env, i, 0]
            if wp.isnan(v) or wp.abs(v) > dtype(1.0e30):
                ok = int(0)
        usable[env] = ok

    @wp.kernel(module="unique")
    def _unpack_solution_batched(
        src: wp.array(dtype=dtype, ndim=3),
        rhs: wp.array(dtype=dtype, ndim=3),
        dst: wp.array(dtype=dtype, ndim=2),
        scale: wp.array(dtype=dtype, ndim=2),
        usable: wp.array(dtype=int),
        active_size: int,
    ):
        env, i = wp.tid()
        if i >= active_size:
            return
        s = scale[env, i]
        if usable[env] != 0:
            # Undo the change of variables: dv = S y.
            dst[env, i] = src[env, i, 0] * s
        else:
            # Fail-safe. `wp.tile_cholesky` answers a non-positive pivot with a
            # NaN, and a NaN reaching `dv` is unrecoverable: it flows into v, the
            # state, and every later step, and because NaN fails every
            # comparison the convergence test never fires again — the Newton
            # loop runs to its iteration cap forever and the simulation is dead.
            # So when the factorization did not produce a usable solution, fall
            # back to a Jacobi-preconditioned steepest-descent direction
            # `dv = -D^-1 g` with `D = diag(H)`. In these scaled coordinates
            # that is exactly `rhs * S`, since `rhs = -S g` and `D^-1 = S^2`.
            # D is positive, so this is always a descent direction and the exact
            # line search still guarantees progress — the step is worse than a
            # Newton step, not invalid.
            if i == 0:  # only print on first DoF
                wp.printf(
                    "[WARNING] ICF: Hessian factorization failed in env %d; "
                    "falling back to steepest descent\n", env)
            dst[env, i] = rhs[env, i, 0] * s

    return (
        _init_padding_block,
        _hessian_scale_and_rhs,
        _unpack_solution_batched,
        _flag_usable_solution,
    )


@cache
def make_tiled_cholesky_kernel(n: int, block_threads: int, dtype=wp.float32):
    """The Jacobi-scaled dense Cholesky solve, one cooperative tile per env.

    Takes the assembled Hessian and the row scales the assembly wrote, forms
    `S H S` with `S = diag(scale)`, factors it and substitutes -- and, on the
    same block, scans the solution it just produced for the NaN a non-positive
    pivot leaves behind, so the verdict the unpack needs costs no launch of its
    own.

    Cached on the shapes, so each distinct model compiles one module.
    """
    @wp.kernel(module="unique")
    def scale_factor_solve_tiled(
        active: wp.array(dtype=int),
        hessian: wp.array(dtype=dtype, ndim=3),
        scale: wp.array(dtype=dtype, ndim=2),
        rhs: wp.array(dtype=dtype, ndim=2),
        rel_shift: dtype,
        L: wp.array(dtype=dtype, ndim=3),
        x: wp.array(dtype=dtype, ndim=2),
        usable: wp.array(dtype=int),
        dst: wp.array(dtype=dtype, ndim=2),
    ):
        env, lane = wp.tid()
        if active[env] == 0:
            return

        H = wp.tile_load(hessian[env], shape=(n, n))
        # S H S with S = diag(scale): broadcasting the row scales along one axis
        # and their transpose along the other applies both sides without ever
        # materializing S.
        cols = wp.tile_broadcast(wp.tile_load(scale[env], shape=n), shape=(n, n))
        A = wp.tile_map(wp.mul, wp.tile_map(wp.mul, H, cols), wp.tile_transpose(cols))
        # `rel_shift` is defined on the scaled matrix, whose diagonal is 1, so it
        # lifts every eigenvalue by exactly that much.
        A = wp.tile_diag_add(A, wp.tile_ones(shape=n, dtype=dtype) * rel_shift)

        Lt = wp.tile_cholesky(A)
        wp.tile_store(L[env], Lt)
        wp.tile_store(x[env], wp.tile_cholesky_solve(Lt, wp.tile_load(rhs[env], shape=n)))

        # Is the solution finite throughout? `wp.tile_cholesky` answers a
        # non-positive pivot with a NaN, and the unpack needs a *per
        # environment* verdict -- mixing good rows with fallback rows would give
        # a direction that is neither. The block that produced the solution
        # scans it, rather than a launch of its own; `tile_store` has already
        # synchronized it.
        bad = int(0)
        for i in range(lane, n, block_threads):
            v = x[env, i]
            if wp.isnan(v) or wp.abs(v) > dtype(1.0e30):
                bad = 1
        flags = wp.tile_zeros((block_threads,), dtype=int, storage="shared")
        flags[lane] = bad
        nbad = wp.tile_extract(wp.tile_sum(flags), 0)
        if nbad == 0:
            usable[env] = 1
        else:
            usable[env] = 0
            if lane == 0:
                wp.printf(
                    "[WARNING] ICF: Hessian factorization failed in env %d; "
                    "falling back to steepest descent\n", env)
        # The unpack, on the block that owns the verdict: the rescaled
        # solution, or the rescaled right-hand side when the factorization
        # failed, straight into the Newton direction.
        for i in range(lane, n, block_threads):
            s = scale[env, i]
            if nbad == 0:
                dst[env, i] = x[env, i] * s
            else:
                dst[env, i] = rhs[env, i] * s

    return scale_factor_solve_tiled


__all__ = ["make_padded_solve_kernels", "make_tiled_cholesky_kernel"]
