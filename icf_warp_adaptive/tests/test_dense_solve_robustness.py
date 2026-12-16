"""The dense Newton-direction solve must be exact, and must never emit NaN.

Three things need pinning:

1. The Hessian is symmetrically Jacobi-rescaled on the way into the
   factorization and unscaled on the way out — the row scales computed by
   `make_padded_solve_kernels`, the scaling itself applied by
   `hessian_from_products` as it assembles H. That is a change of variables, so
   the returned direction must equal the one an unscaled solve would give — to
   f32 round-off, not approximately.
2. The rescaling exists so an f32 Cholesky can survive a Hessian whose diagonal
   spans many orders of magnitude, which is what an articulated mass matrix
   plus a stiff contact produces.
3. If a factorization still comes back unusable, the unpack substitutes a
   preconditioned steepest-descent direction rather than letting a NaN through.
   A NaN in `dv` is unrecoverable: it reaches the velocity, then the state, and
   because NaN fails every comparison the convergence test never fires again,
   so the Newton loop runs to its iteration cap forever.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams
from icf_warp.blocked_cholesky import BlockCholeskySolverBatched
from icf_warp.kernels import _make_icf_kernel_table
from icf_warp.linalg import make_padded_solve_kernels

BLOCK = 16


def _flag_kernel():
    return make_padded_solve_kernels()[3]


def _solve(device, H_list, g_list, *, rel_shift=0.0, force_fallback=False):
    """Run scale -> assemble -> batched Cholesky -> unpack; dv per environment.

    The Jacobi scaling is applied by `hessian_from_products` as it assembles H,
    so this drives that kernel rather than a standalone pack. Handing it a dense
    H means passing it as the dynamics matrix `a_env` with no patches
    (`env_active_patch_count = 0` leaves the J_pack contraction empty) and a zero
    `dof_hdiag`: the matrix it assembles is then exactly H, which isolates the
    rescaling around it, and that is what these tests are about.
    """
    envs = len(H_list)
    n = H_list[0].shape[0]
    init_padding, scale_and_rhs, unpack, flag = make_padded_solve_kernels()
    k = _make_icf_kernel_table(IcfParams().limit_beta)
    solver = BlockCholeskySolverBatched(
        max_num_equations=n, batch_size=envs, block_size=BLOCK,
        device=device, dtype=wp.float32,
    )
    padded = solver.max_num_equations

    hess = wp.array(np.stack(H_list).astype(np.float32), dtype=wp.float32, device=device)
    grad = wp.array(np.stack(g_list).astype(np.float32), dtype=wp.float32, device=device)
    chol_a = wp.zeros((envs, padded, padded), dtype=wp.float32, device=device)
    rhs = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
    x = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
    scale = wp.zeros((envs, padded), dtype=wp.float32, device=device)
    usable = wp.zeros(envs, dtype=int, device=device)
    dv = wp.zeros((envs, n), dtype=wp.float32, device=device)
    active = wp.full(envs, 1, dtype=int, device=device)

    # An empty contraction: no patches and no per-dof gain/limit diagonal.
    no_patches = wp.zeros(envs, dtype=int, device=device)
    empty_pack = wp.zeros((envs, 6, n), dtype=wp.float32, device=device)
    zero_hdiag = wp.zeros((envs, n), dtype=wp.float32, device=device)
    hess_out = wp.zeros((envs, n, n), dtype=wp.float32, device=device)

    wp.launch(init_padding, dim=(envs, padded, padded),
              inputs=[chol_a, rhs, scale, n], device=device)
    wp.launch(scale_and_rhs, dim=(envs, n),
              inputs=[active, no_patches, n, hess, empty_pack, empty_pack,
                      zero_hdiag, grad, scale, rhs],
              device=device)
    wp.launch(k.hessian_from_products, dim=(envs, n, n),
              inputs=[active, no_patches, n, hess, empty_pack, empty_pack,
                      zero_hdiag, scale, wp.float32(rel_shift), hess_out, chol_a],
              device=device)
    solver.factorize_masked(chol_a, n, active)
    solver.solve_masked(rhs, x, active)
    wp.launch(flag, dim=envs, inputs=[x, n, usable], device=device)
    if force_fallback:
        usable.zero_()
    wp.launch(unpack, dim=(envs, padded),
              inputs=[x, rhs, dv, scale, usable, n], device=device)
    wp.synchronize_device(device)
    return dv.numpy(), usable.numpy()


def _spd(n, rng, cond_spread=1.0):
    """A random SPD matrix whose diagonal spans `cond_spread`."""
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.geomspace(1.0, cond_spread, n)
    A = Q @ np.diag(eig) @ Q.T
    return 0.5 * (A + A.T)


# --- exactness --------------------------------------------------------------


@pytest.mark.parametrize("n", [6, 12, 21])
def test_scaled_solve_matches_numpy(device, n):
    """The rescaling is a change of variables, so dv must solve H dv = -g."""
    rng = np.random.default_rng(4)
    H = _spd(n, rng, cond_spread=50.0)
    g = rng.standard_normal(n)
    dv, usable = _solve(device, [H], [g])
    assert usable[0] == 1, "well-conditioned system should factor cleanly"
    expected = np.linalg.solve(H, -g)
    np.testing.assert_allclose(dv[0], expected, rtol=2e-4, atol=2e-5)


def test_scaling_is_invariant_to_row_rescaling(device):
    """Rescaling a DOF's units must not change the physical direction.

    Replacing H by T H T and g by T g (T diagonal) is exactly what changing a
    joint's unit scale does; the recovered dv should transform as T^-1 dv. An
    unscaled solve would lose accuracy here, which is the whole point.
    """
    rng = np.random.default_rng(9)
    n = 12
    H = _spd(n, rng, cond_spread=10.0)
    g = rng.standard_normal(n)
    t = np.geomspace(1e-3, 1e3, n)
    T = np.diag(t)

    dv_a, _ = _solve(device, [H], [g])
    dv_b, _ = _solve(device, [T @ H @ T], [T @ g])
    np.testing.assert_allclose(dv_b[0] * t, dv_a[0], rtol=5e-3, atol=1e-6)


def test_multiple_environments_are_independent(device):
    """Each environment gets its own scaling; they must not cross-contaminate."""
    rng = np.random.default_rng(11)
    n = 8
    Hs = [_spd(n, rng, cond_spread=s) for s in (1.0, 1e3, 1e6)]
    gs = [rng.standard_normal(n) for _ in Hs]
    dv, usable = _solve(device, Hs, gs)
    assert (usable == 1).all()
    for i, (H, g) in enumerate(zip(Hs, gs)):
        np.testing.assert_allclose(
            dv[i], np.linalg.solve(H, -g), rtol=5e-3, atol=1e-4,
            err_msg=f"environment {i} wrong",
        )


# --- the case that motivated the change -------------------------------------


def test_wide_diagonal_spread_still_solves(device):
    """An articulated-mass-plus-stiff-contact Hessian must not produce NaN.

    Mirrors the structure seen on robot_panda_hydro: a few DOFs with ~1e-6
    effective inertia alongside contact terms reaching ~1e4, i.e. a diagonal
    spanning ten orders of magnitude.
    """
    rng = np.random.default_rng(5)
    n = 21
    scales = np.concatenate([
        np.full(6, 1e-6), np.full(6, 1e-2), np.full(9, 1e4),
    ])
    base = _spd(n, rng, cond_spread=20.0)
    H = base * np.sqrt(scales)[:, None] * np.sqrt(scales)[None, :]
    H = 0.5 * (H + H.T)
    g = rng.standard_normal(n) * np.sqrt(scales)

    dv, _usable = _solve(device, [H], [g], rel_shift=1e-5)
    assert np.all(np.isfinite(dv)), "solve produced non-finite direction"
    # Must be a genuine descent direction for the quadratic model.
    assert float(dv[0] @ g) < 0.0, "not a descent direction"


# --- the fused factor+solve --------------------------------------------------


@pytest.mark.parametrize("n", [12, 18, 40])
def test_fused_factor_solve_matches_separate_kernels(device, n):
    """One fused launch must equal factorize_masked followed by solve_masked.

    The fused kernel reads `L` tiles back that it stored earlier in the same
    kernel, so a missing block-level barrier between the factorization and the
    substitutions would show up here as a wrong or unstable answer — and
    nowhere else, since the separate kernels get their ordering from the launch
    boundary for free. n = 40 exercises more than one tile.
    """
    rng = np.random.default_rng(23)
    envs = 4
    Hs = [_spd(n, rng, cond_spread=100.0) for _ in range(envs)]
    gs = [rng.standard_normal(n) for _ in range(envs)]

    def run(fused):
        solver = BlockCholeskySolverBatched(
            max_num_equations=n, batch_size=envs, block_size=BLOCK,
            device=device, dtype=wp.float32,
        )
        padded = solver.max_num_equations
        a = np.zeros((envs, padded, padded), dtype=np.float32)
        for e, H in enumerate(Hs):
            a[e, :n, :n] = H
            for i in range(n, padded):
                a[e, i, i] = 1.0
        chol_a = wp.array(a, dtype=wp.float32, device=device)
        rhs_np = np.zeros((envs, padded, 1), dtype=np.float32)
        rhs_np[:, :n, 0] = -np.stack(gs)
        rhs = wp.array(rhs_np, dtype=wp.float32, device=device)
        x = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
        active = wp.full(envs, 1, dtype=int, device=device)
        if fused:
            solver.factorize_and_solve_masked(chol_a, rhs, x, n, active)
        else:
            solver.factorize_masked(chol_a, n, active)
            solver.solve_masked(rhs, x, active)
        wp.synchronize_device(device)
        return x.numpy()[:, :n, 0]

    fused, separate = run(True), run(False)
    np.testing.assert_array_equal(fused, separate)
    for e, (H, g) in enumerate(zip(Hs, gs)):
        np.testing.assert_allclose(
            fused[e], np.linalg.solve(H, -g), rtol=5e-3, atol=1e-5,
            err_msg=f"environment {e} wrong",
        )


@pytest.mark.parametrize("n", [8, 18, 25, 49, 64])
def test_single_tile_path_matches_the_blocked_walk(device, n):
    """block_size == n takes the single-tile kernel; it must agree with blocking.

    `_default_cholesky_block_size` routes every model up to 64 DOF here, so this
    is the path essentially all of them factor on. It shares no code with the
    blocked walk — a different Warp intrinsic does both substitutions at once —
    so the two need pinning against each other, at 64 especially, which is the
    widest tile the kernel builds at all.
    """
    rng = np.random.default_rng(31)
    envs = 3
    Hs = [_spd(n, rng, cond_spread=50.0) for _ in range(envs)]
    gs = [rng.standard_normal(n) for _ in range(envs)]

    def run(block_size):
        solver = BlockCholeskySolverBatched(
            max_num_equations=n, batch_size=envs, block_size=block_size,
            device=device, dtype=wp.float32,
        )
        padded = solver.max_num_equations
        a = np.zeros((envs, padded, padded), dtype=np.float32)
        for e, H in enumerate(Hs):
            a[e, :n, :n] = H
            for i in range(n, padded):
                a[e, i, i] = 1.0
        rhs_np = np.zeros((envs, padded, 1), dtype=np.float32)
        rhs_np[:, :n, 0] = -np.stack(gs)
        x = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
        solver.factorize_and_solve_masked(
            wp.array(a, dtype=wp.float32, device=device),
            wp.array(rhs_np, dtype=wp.float32, device=device),
            x, n, wp.full(envs, 1, dtype=int, device=device),
        )
        wp.synchronize_device(device)
        return solver.single_tile_factor_solve_masked is not None, x.numpy()[:, :n, 0]

    took_single, single = run(n)
    assert took_single, "block_size == n should select the single-tile kernel"
    # A tile width that divides n into >1 block forces the blocked walk.
    _, blocked = run(max(n // 2, 1) if n > 1 else 1)

    for e, (H, g) in enumerate(zip(Hs, gs)):
        expected = np.linalg.solve(H, -g)
        np.testing.assert_allclose(single[e], expected, rtol=5e-3, atol=1e-4,
                                   err_msg=f"single tile, environment {e}")
        np.testing.assert_allclose(blocked[e], expected, rtol=5e-3, atol=1e-4,
                                   err_msg=f"blocked walk, environment {e}")


def test_fused_factor_solve_respects_the_active_mask(device):
    """A masked-off environment must be left exactly as it was found."""
    rng = np.random.default_rng(29)
    n, envs = 12, 3
    solver = BlockCholeskySolverBatched(
        max_num_equations=n, batch_size=envs, block_size=BLOCK,
        device=device, dtype=wp.float32,
    )
    padded = solver.max_num_equations
    a = np.zeros((envs, padded, padded), dtype=np.float32)
    for e in range(envs):
        a[e, :n, :n] = _spd(n, rng)
        for i in range(n, padded):
            a[e, i, i] = 1.0
    chol_a = wp.array(a, dtype=wp.float32, device=device)
    rhs = wp.array(
        rng.standard_normal((envs, padded, 1)).astype(np.float32),
        dtype=wp.float32, device=device,
    )
    sentinel = rng.standard_normal((envs, padded, 1)).astype(np.float32)
    x = wp.array(sentinel, dtype=wp.float32, device=device)
    active = wp.array(np.array([1, 0, 1], dtype=np.int32), dtype=int, device=device)

    solver.factorize_and_solve_masked(chol_a, rhs, x, n, active)
    wp.synchronize_device(device)
    got = x.numpy()
    np.testing.assert_array_equal(got[1], sentinel[1])
    assert not np.array_equal(got[0], sentinel[0])
    assert not np.array_equal(got[2], sentinel[2])


# --- the fail-safe ----------------------------------------------------------


def test_fallback_is_preconditioned_steepest_descent(device):
    """With the factorization marked unusable, dv = -D^-1 g exactly."""
    rng = np.random.default_rng(7)
    n = 12
    H = _spd(n, rng, cond_spread=100.0)
    g = rng.standard_normal(n)
    dv, _ = _solve(device, [H], [g], force_fallback=True)
    expected = -g / np.diag(H)
    np.testing.assert_allclose(dv[0], expected, rtol=1e-5, atol=1e-8)


def test_fallback_is_always_a_descent_direction(device):
    """Whatever the Hessian, the fallback must decrease the objective."""
    rng = np.random.default_rng(13)
    for trial in range(8):
        n = 12
        H = _spd(n, rng, cond_spread=10.0 ** rng.integers(0, 9))
        g = rng.standard_normal(n)
        dv, _ = _solve(device, [H], [g], force_fallback=True)
        assert np.all(np.isfinite(dv)), f"trial {trial}: non-finite fallback"
        assert float(dv[0] @ g) < 0.0, f"trial {trial}: fallback not descent"


def test_flag_detects_nonfinite_solution(device):
    """The usable-flag kernel must reject a solution with any NaN or Inf."""
    flag = _flag_kernel()
    n, padded, envs = 5, 8, 3
    x_np = np.ones((envs, padded, 1), dtype=np.float32)
    x_np[1, 2, 0] = np.nan
    x_np[2, 4, 0] = np.inf
    x = wp.array(x_np, dtype=wp.float32, device=device)
    usable = wp.zeros(envs, dtype=int, device=device)
    wp.launch(flag, dim=envs, inputs=[x, n, usable], device=device)
    wp.synchronize_device(device)
    assert usable.numpy().tolist() == [1, 0, 0]


def test_flag_ignores_padding_rows(device):
    """Garbage past `active_size` is padding and must not condemn the solve."""
    flag = _flag_kernel()
    n, padded, envs = 4, 16, 1
    x_np = np.ones((envs, padded, 1), dtype=np.float32)
    x_np[0, n:, 0] = np.nan  # padding region
    x = wp.array(x_np, dtype=wp.float32, device=device)
    usable = wp.zeros(envs, dtype=int, device=device)
    wp.launch(flag, dim=envs, inputs=[x, n, usable], device=device)
    wp.synchronize_device(device)
    assert usable.numpy().tolist() == [1]
