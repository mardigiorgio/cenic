"""The ICF objective's derivatives, checked against finite differences.

Everything the Newton loop relies on is a derivative relationship, so it can be
verified without a second implementation of the math: evaluate the cost, the
gradient and the Hessian that the kernels themselves produce, and check

    grad == d/dv  cost,      H == d/dv  grad,      H symmetric positive definite.

The scene is `two_cubes` with a stacked contact set, so both a cube-on-ground
patch (one dynamic body) and a cube-on-cube patch (two dynamic bodies, which
exercises the A-side impulse shift) are active.

`H` is also cross-checked between the two ways the solver can build it: the
straightforward per-entry accumulation and the packed row contraction
`H_c = J_packᵀ · GJ_pack` that the Newton direction actually uses.
"""

from __future__ import annotations

from dataclasses import replace

import fixtures
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams
from icf_warp.model_types import resolve_joint_targets
from icf_warp.patches import IcfContactPatches
from icf_warp.solve import IcfContactSolve

NUM_ENVS = 2
MAX_CONTACT = 16
DT = 0.005
HALF = 0.02
CUBE1_Z = 0.019   # lower cube, penetrating the ground
CUBE2_Z = 0.058   # upper cube, penetrating the lower one
RNG = np.random.default_rng(0xABCD)


@pytest.fixture(scope="module")
def solve_at_rest(device):
    """A built solver with its patch data, ready for evaluation at any `v`."""
    loaded = fixtures.two_cubes(
        device=device, rigid_contact_max=MAX_CONTACT * NUM_ENVS, num_worlds=NUM_ENVS
    )
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control

    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        bq = env * 14
        joint_q[bq : bq + 7] = [0.0, 0.0, CUBE1_Z, 0.0, 0.0, 0.0, 1.0]
        joint_q[bq + 7 : bq + 14] = [0.0, 0.0, CUBE2_Z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 12 : env * 12 + 12] = 0.05 * RNG.standard_normal(12)
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)

    patches = IcfContactPatches(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))

    # Four corner contacts on each of the two patches, per env.
    ground, body_shape = fixtures.find_shapes(model)
    entries = []
    for env in range(NUM_ENVS):
        lower, upper = body_shape[env * 2], body_shape[env * 2 + 1]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                entries.append((ground, lower, (sx * HALF, sy * HALF, 0.0),
                                (sx * HALF, sy * HALF, -HALF), (0.0, 0.0, 1.0)))
                entries.append((lower, upper, (sx * HALF, sy * HALF, HALF),
                                (sx * HALF, sy * HALF, -HALF), (0.0, 0.0, 1.0)))
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)

    result = patches.compute(state, contacts, control=control, dt=fixtures.dt_world(model, DT))
    solve = IcfContactSolve(patches, params=IcfParams())
    # One full solve to populate the per-step data the evaluation reads (the
    # momentum r, the active-body mask, the DOF-constraint arrays). The tests
    # then re-evaluate at velocities of their own choosing.
    fm = patches.free_motion
    target_q, target_qd = resolve_joint_targets(control)
    solve.solve(
        result,
        fm.free_motion_joint_r,
        fixtures.dt_world(model, DT),
        state=state,
        joint_target_pos=target_q,
        joint_target_vel=target_qd,
    )
    wp.synchronize_device(device)
    return device, patches, result, solve


def _eval_at(device, result, solve, v):
    """Cost and gradient of the ICF objective at generalized velocity `v`."""
    solve.v_flat.assign(np.asarray(v, dtype=np.float32))
    solve._eval_state(result, fixtures.dt_world(solve.model, DT), solve._ones_envs)
    wp.synchronize_device(device)
    cost = solve.momentum_cost.numpy() + solve.cost_c.numpy()
    return cost.copy(), solve.grad.numpy().copy()


def _dense_hessian(device, patches, result, solve):
    """H = A + Σ_p J_pᵀ G_Bp J_p + diag(dof_hdiag), accumulated entry by entry."""
    E, N = patches.num_envs, patches.dof_per_env
    Hc = wp.zeros((E, N, N), dtype=wp.float32, device=device)
    wp.launch(
        solve.k.accumulate_patch_hessian_dense,
        dim=(E, N, N),
        inputs=[
            result.num_patches, N, patches.bodies_per_env,
            result.patch_pair_count_eff, result.patch_body_b_local,
            result.patch_body_a_local, result.patch_p_AB_W,
            result.body_jacobian, result.body_src_row_start,
            result.body_local_dof_start,
            result.body_cols, result.body_col_stride,
            solve.pool["G_ww"], solve.pool["G_wv"],
            solve.pool["G_vv"], Hc,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    H = result.dynamics_matrix_env.numpy() + Hc.numpy()
    dof_hdiag = solve.dof_hdiag.numpy()
    for e in range(E):
        H[e] += np.diag(dof_hdiag[e])
    return H


def test_gradient_is_the_derivative_of_the_cost(solve_at_rest):
    device, patches, result, solve = solve_at_rest
    E, N = patches.num_envs, patches.dof_per_env

    v0 = 0.05 * RNG.standard_normal(E * N)
    _, grad = _eval_at(device, result, solve, v0)

    # h is a compromise: below ~1e-4 f32 cancellation in the cost dominates,
    # above ~1e-3 the friction regularization's curvature does.
    h = 3.0e-4
    grad_fd = np.zeros((E, N))
    for i in range(E * N):
        step = np.zeros(E * N)
        step[i] = h
        cost_p, _ = _eval_at(device, result, solve, v0 + step)
        cost_m, _ = _eval_at(device, result, solve, v0 - step)
        grad_fd[i // N, i % N] = (cost_p[i // N] - cost_m[i // N]) / (2.0 * h)

    np.testing.assert_allclose(grad, grad_fd, rtol=1e-3, atol=1e-4 * np.abs(grad).max())


def test_hessian_is_the_derivative_of_the_gradient(solve_at_rest):
    device, patches, result, solve = solve_at_rest
    E, N = patches.num_envs, patches.dof_per_env

    v0 = 0.05 * RNG.standard_normal(E * N)
    _eval_at(device, result, solve, v0)
    H = _dense_hessian(device, patches, result, solve)

    h = 3.0e-4
    H_fd = np.zeros((E, N, N))
    for j in range(E * N):
        step = np.zeros(E * N)
        step[j] = h
        _, grad_p = _eval_at(device, result, solve, v0 + step)
        _, grad_m = _eval_at(device, result, solve, v0 - step)
        H_fd[j // N, :, j % N] = (grad_p[j // N] - grad_m[j // N]) / (2.0 * h)

    np.testing.assert_allclose(H, H_fd, rtol=1e-3, atol=1e-4 * np.abs(H).max())


def test_hessian_is_symmetric_positive_definite(solve_at_rest):
    device, patches, result, solve = solve_at_rest
    E, N = patches.num_envs, patches.dof_per_env
    _eval_at(device, result, solve, 0.02 * RNG.standard_normal(E * N))
    H = _dense_hessian(device, patches, result, solve)
    for e in range(E):
        np.testing.assert_allclose(H[e], H[e].T, rtol=1e-5, atol=1e-7)
        assert np.linalg.eigvalsh(H[e]).min() > 0.0


def test_packed_contraction_matches_dense_accumulation(solve_at_rest):
    """The Newton direction builds H_c as J_packᵀ·GJ_pack; that must be the same H."""
    device, patches, result, solve = solve_at_rest
    E, N = patches.num_envs, patches.dof_per_env
    _eval_at(device, result, solve, 0.05 * RNG.standard_normal(E * N))
    H_dense = _dense_hessian(device, patches, result, solve)

    solve.newton_active.fill_(1)
    solve._solve_newton_direction(result)
    wp.synchronize_device(device)
    H_packed = solve.hessian.numpy()

    scale = np.abs(H_dense).max()
    np.testing.assert_allclose(H_packed, H_dense, rtol=1e-4, atol=1e-5 * scale)
