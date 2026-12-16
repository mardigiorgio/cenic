"""The full GPU ICF Newton solve and `SolverICF.step()`.

On the `free_cube` scene, driven by Newton's own collision pipeline:
  - a constraint-free env short-circuits to A^-1 r without iterating,
  - the solve converges, and the line search honours `line_search_alpha_max`,
  - stepping settles a dropped cube to rest, with the settled normal impulse
    balancing gravity,
  - a CUDA-graph-captured step replays identically to eager stepping,
  - an external `State.body_f` accelerates a free body by F = m*a.

Everything runs through `SolverICF` over a Newton `Model`/`State`/`Contacts`,
the production entry point; the per-solve assertions read `last_patch_result` /
`last_solve_result` off the solver.
"""

from __future__ import annotations

from dataclasses import replace

import fixtures
import newton
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams, SolverICF

NUM_ENVS = 2
MAX_CONTACT = 32
DT = 0.005


def _load(device, *, cube_z=(0.0195, 0.0195), qd=None):
    """A two-env `free_cube` scene posed at `cube_z` with velocity `qd`."""
    loaded = fixtures.free_cube(
        device=device,
        rigid_contact_max=MAX_CONTACT * NUM_ENVS,
        num_worlds=NUM_ENVS,
    )
    state = loaded.newton_state
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        joint_q[env * 7 : env * 7 + 7] = [0.35, 0.0, cube_z[env], 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 6 : env * 6 + 6] = qd[env] if qd is not None else 0.0
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)
    newton.eval_fk(loaded.newton_model, state.joint_q, state.joint_qd, state)
    return loaded


def _solver(loaded, params=None):
    """A `SolverICF` over `loaded`, plus Newton's collision pipeline for it."""
    base = params if params is not None else IcfParams()
    solver = SolverICF(
        loaded.newton_model, params=replace(base, max_rigid_contact=MAX_CONTACT)
    )
    pipeline = loaded.collision_pipeline()
    return solver, pipeline, pipeline.contacts()


def _step_once(loaded, params=None):
    """Collide and step once. Returns the `SolverICF`, carrying both results."""
    solver, pipeline, contacts = _solver(loaded, params)
    state_in = loaded.newton_state
    state_out = loaded.newton_model.state()
    state_in.clear_forces()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, loaded.newton_control, contacts, DT)
    wp.synchronize_device(loaded.newton_model.device)
    return solver


def test_constraint_free_env_solves_in_one_newton_iteration(device):
    """No constraints => ℓ is quadratic, so one Newton step *is* the linear solve.

    There is no short-circuit path: the env goes through the ordinary Newton
    loop. Because the direction -H^-1 g = A^-1 r - v is the exact step to the
    minimizer, the line search takes alpha = 1 without root-finding and the
    stopping criterion fires on the next check, giving exactly one iteration.
    """
    # Env 1 high above the ground: no contacts.
    icf = _step_once(_load(device, cube_z=(0.0195, 1.0)))

    result = icf.last_patch_result
    totals = result.env_pair_total.numpy()
    assert totals[0] >= 1 and totals[1] == 0

    # The answer is the direct linear solve of A v = r.
    fm = icf.free_motion
    nv = icf.dof_per_env
    A = result.dynamics_matrix_env.numpy()[1]
    r = fm.free_motion_joint_r.numpy().reshape(NUM_ENVS, nv)[1]
    solve_result = icf.last_solve_result
    v = solve_result.v_env.numpy()[1]
    np.testing.assert_allclose(A @ v, r, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(v, np.linalg.solve(A.astype(np.float64), r), rtol=1e-5, atol=1e-6)

    assert solve_result.converged_env.numpy()[1] == 1
    assert solve_result.newton_iterations_env.numpy()[1] == 1
    # Full step, and the line search never entered its root-finding loop.
    np.testing.assert_allclose(solve_result.alpha.numpy()[1], 1.0, rtol=0, atol=1e-6)
    assert solve_result.line_search_iterations_env.numpy()[1] == 0


def _solve_once(device, params=None):
    """Build a contacting free_cube solve and run it once. Returns the result."""
    loaded = _load(device, qd=[[0.0, 0.0, 0.5, 0.0, 0.0, -0.3]] * NUM_ENVS)
    icf = _step_once(loaded, params)
    assert icf.last_patch_result.env_pair_total.numpy().min() > 0, "expected contact in every env"
    return icf.last_solve_result


def test_contacting_solve_converges(device):
    res = _solve_once(device)
    assert res.converged_env.numpy().tolist() == [1] * NUM_ENVS
    assert res.ls_status.numpy().tolist() == [0] * NUM_ENVS
    iters = res.newton_iterations_env.numpy()
    assert np.all(iters >= 1) and np.all(iters < IcfParams().newton_max_iterations)


@pytest.mark.parametrize("alpha_max", [0.25, 1.0])
def test_line_search_respects_alpha_max(alpha_max, device):
    res = _solve_once(device, replace(IcfParams(), line_search_alpha_max=alpha_max))
    alpha = res.alpha.numpy()
    assert np.all(alpha > 0.0)
    assert np.all(alpha <= alpha_max + 1e-6)


def _run_steps(solver, pipeline, contacts, device, state_0, state_1, control, frames, *, graph=None):
    if graph is not None:
        for _ in range(frames):
            wp.capture_launch(graph)
        wp.synchronize_device(device)
        return state_0
    for _ in range(frames):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)
    return state_0


def test_solver_icf_step_settles_cube(device):
    # Drop from 1 mm above the ground with a small kick.
    loaded = _load(
        device,
        cube_z=(0.022, 0.025),
        qd=[[0.0, 0.0, 0.5, 0.05, 0.0, -0.1], [0.2, 0.0, 0.0, 0.0, 0.0, -0.2]],
    )
    solver, pipeline, contacts = _solver(loaded)
    state_1 = loaded.newton_model.state()

    final = _run_steps(
        solver, pipeline, contacts, device,
        loaded.newton_state, state_1, loaded.newton_control, 250,
    )
    joint_q = final.joint_q.numpy()
    joint_qd = final.joint_qd.numpy()
    for env in range(NUM_ENVS):
        z = joint_q[env * 7 + 2]
        assert 0.015 < z < 0.025  # Resting near the surface, not sunk/flying.
        assert np.linalg.norm(joint_qd[env * 6 : env * 6 + 6]) < 1e-3

    # Settled normal impulse balances gravity. Gamma is [linear(3); angular(3)],
    # so index 2 is the world-z force component.
    icf = solver
    Gamma = icf.last_solve_result.patch_Gamma_Bcm_W.numpy()
    counts = icf.last_patch_result.patch_pair_count_eff.numpy()
    masses = icf.free_motion.model.body_mass.numpy()
    for e in range(NUM_ENVS):
        fz = sum(
            Gamma[e, p][2]
            for p in range(icf.last_patch_result.num_patches)
            if counts[e, p] > 0
        )
        assert fz == pytest.approx(masses[e] * 9.81 * DT, rel=1e-3)


def test_graph_capture_matches_eager(device):
    if not device.is_cuda:
        pytest.skip("CUDA graph test requires a CUDA device.")

    def build():
        loaded = _load(
            device,
            cube_z=(0.022, 0.025),
            qd=[[0.0, 0.0, 0.5, 0.05, 0.0, -0.1], [0.2, 0.0, 0.0, 0.0, 0.0, -0.2]],
        )
        return (loaded, *_solver(loaded))

    # Eager run.
    loaded, solver, pipeline, contacts = build()
    state_0, control = loaded.newton_state, loaded.newton_control
    state_1 = loaded.newton_model.state()
    final_eager = _run_steps(solver, pipeline, contacts, device, state_0, state_1, control, 60)
    q_eager = final_eager.joint_q.numpy().copy()
    qd_eager = final_eager.joint_qd.numpy().copy()

    # Graph-captured run on a fresh, identical setup.
    loaded, solver, pipeline, contacts = build()
    state_0, control = loaded.newton_state, loaded.newton_control
    state_1 = loaded.newton_model.state()
    icf = solver
    sim_time, frame_id = icf.sim_time, icf.frame_id
    with wp.ScopedCapture(device=device) as capture:
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0.assign(state_1)
    icf.sim_time, icf.frame_id = sim_time, frame_id

    _run_steps(
        solver, pipeline, contacts, device, state_0, state_1, control, 60, graph=capture.graph
    )
    q_graph = state_0.joint_q.numpy()
    qd_graph = state_0.joint_qd.numpy()

    np.testing.assert_allclose(q_graph, q_eager, rtol=0, atol=1e-6)
    np.testing.assert_allclose(qd_graph, qd_eager, rtol=0, atol=1e-6)


def test_external_body_force_obeys_f_equals_ma(device):
    """`State.body_f` is Newton's applied wrench: linear first, about the COM.

    Free motion carries the inverse-dynamics residual, which wants `-F_app` so
    that projecting it yields `+J^T F_app` — so the sign lives in the tau sweep
    (`f_s = f_b + f_t - f_ext`) rather than in a conversion kernel. A flipped
    sign there is invisible in every other test, because scenes leave `body_f`
    at zero; this one pins it.

    Gravity is zeroed so the applied wrench is the only forcing, and the force
    is applied at the COM of a body whose COM is well off its origin, so a
    reference-point mistake would show up as spurious angular velocity.
    """
    scene = fixtures.offset_com_body(device=device, num_worlds=1)
    model = scene.newton_model
    model.gravity.assign(np.zeros((1, 3), dtype=np.float32))

    state_0, state_1 = scene.newton_state, model.state()
    state_0.joint_qd.assign(np.zeros(6, dtype=np.float32))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    force = np.array([3.0, -2.0, 5.0], dtype=np.float32)
    body_f = np.zeros((model.body_count, 6), dtype=np.float32)
    body_f[0, :3] = force  # linear half; torque half left at zero
    state_0.body_f.assign(body_f)

    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=8))
    dt = 0.001
    solver.step(state_0, state_1, model.control(), None, dt)
    wp.synchronize_device(device)

    mass = float(model.body_mass.numpy()[0])
    qd = state_1.joint_qd.numpy()
    np.testing.assert_allclose(qd[:3], force / mass * dt, rtol=1e-4, atol=1e-6)
    # A force through the COM produces no spin, however far the COM is from the
    # body origin. Under a body-origin reference this would pick up m*[c]x.
    assert np.linalg.norm(model.body_com.numpy()[0]) > 0.05
    np.testing.assert_allclose(qd[3:], np.zeros(3), rtol=0, atol=1e-5)
