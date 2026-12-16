"""`SolverICF.reset()`: Newton's per-world reset hook.

ICF carries exactly one quantity between steps -- the solve's `v_flat`, which is
both the converged v_{n+1} and the next step's first Newton iterate. Everything
else (patches, Jacobians, the dynamics matrix, the per-dof constraints) is
rebuilt from the state every step. So the whole contract of `reset()` is:

  * the selected worlds' joint state goes back to the model defaults, under
    `newton.StateFlags`, as SolverMuJoCo does, and
  * the selected worlds' warm start is re-seeded from the post-reset joint
    velocity, whatever the flags say -- because a diverged world leaves NaN
    there and every later step would otherwise re-seed from it.

The NaN tests are the reason the hook exists: they mirror Isaac Lab's reset
path, which writes a clean joint state and then calls `SolverBase.reset`.
"""

import fixtures
import newton
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams, SolverICF

DT = 1.0 / 240.0


def _sim(device, num_worlds=2):
    """A two-cube-per-world scene with real contacts, stepped by SolverICF."""
    scene = fixtures.two_cubes(num_worlds=num_worlds, device=device)
    model = scene.newton_model
    solver = SolverICF(model, params=IcfParams(max_rigid_contact=64))
    state_0 = scene.newton_state
    state_1 = model.state()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    control = scene.newton_control

    def step(n=1):
        """Advance `n` steps and return the current input state (`n=0` reads it)."""
        nonlocal state_0, state_1
        for _ in range(n):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
            state_0, state_1 = state_1, state_0
        return state_0

    return model, solver, step


def _poison(solver, worlds=None):
    """Leave NaN in the warm start, the way a diverged world does."""
    v = solver.contact_solve.v_flat.numpy()
    n = solver.dof_per_env
    if worlds is None:
        v[:] = np.nan
    else:
        for w in worlds:
            v[w * n : (w + 1) * n] = np.nan
    solver.contact_solve.v_flat.assign(v)


def _per_world(arr, num_worlds):
    return np.asarray(arr).reshape(num_worlds, -1)


def _world_mask(device, num_worlds, selected):
    """Newton's canonical reset mask: one entry per world plus global world -1."""
    mask = np.zeros(num_worlds + 1, dtype=bool)
    mask[list(selected)] = True
    return wp.array(mask, dtype=wp.bool, device=device)


# ---------------------------------------------------------------------------
# The warm start: what `reset` exists to drop.
# ---------------------------------------------------------------------------


def test_warm_start_is_the_previous_step_solution(device):
    """There is no seeding kernel and no flag: `v_flat` *is* the warm start.

    It survives the step boundary untouched, so the next solve's first iterate
    is the velocity the last step converged to.
    """
    _model, solver, step = _sim(device)
    state = step(5)
    np.testing.assert_array_equal(
        solver.contact_solve.v_flat.numpy(), state.joint_qd.numpy()
    )


def test_fresh_solver_warm_starts_from_the_model_defaults(device):
    """A solver that has never stepped seeds from `model.joint_qd`.

    That is exactly what `Model.state()` clones into `state.joint_qd`, so the
    first step starts where a cold start would have.
    """
    scene = fixtures.free_cube(num_worlds=2, device=device)
    model = scene.newton_model
    model.joint_qd.assign(np.arange(model.joint_dof_count, dtype=np.float32))
    solver = SolverICF(model, params=IcfParams(max_rigid_contact=64))
    np.testing.assert_array_equal(
        solver.contact_solve.v_flat.numpy(), model.joint_qd.numpy()
    )


def test_reset_runtime_state_reseeds_every_world(device):
    """The whole-solver reset: back to construction, warm start included."""
    model, solver, step = _sim(device)
    step(4)
    assert solver.frame_id == 4
    assert not np.allclose(solver.contact_solve.v_flat.numpy(), model.joint_qd.numpy())

    solver.reset_runtime_state()

    assert solver.frame_id == 0
    assert solver.sim_time == 0.0
    assert solver.last_solve_result is None
    np.testing.assert_array_equal(
        solver.contact_solve.v_flat.numpy(), model.joint_qd.numpy()
    )


# ---------------------------------------------------------------------------
# What `reset` writes.
# ---------------------------------------------------------------------------


def test_reset_restores_the_model_defaults(device):
    model, solver, step = _sim(device)
    state = step(10)
    assert not np.allclose(state.joint_q.numpy(), model.joint_q.numpy())

    solver.reset(state)

    np.testing.assert_array_equal(state.joint_q.numpy(), model.joint_q.numpy())
    np.testing.assert_array_equal(state.joint_qd.numpy(), model.joint_qd.numpy())
    np.testing.assert_array_equal(
        solver.contact_solve.v_flat.numpy(), model.joint_qd.numpy()
    )


def test_reset_only_touches_the_selected_worlds(device):
    model, solver, step = _sim(device, num_worlds=3)
    state = step(10)
    q_before = state.joint_q.numpy().copy()
    qd_before = state.joint_qd.numpy().copy()
    v_before = solver.contact_solve.v_flat.numpy().copy()

    solver.reset(state, _world_mask(device, 3, [0, 2]))

    q = _per_world(state.joint_q.numpy(), 3)
    qd = _per_world(state.joint_qd.numpy(), 3)
    v = _per_world(solver.contact_solve.v_flat.numpy(), 3)
    q_default = _per_world(model.joint_q.numpy(), 3)
    qd_default = _per_world(model.joint_qd.numpy(), 3)
    for w in (0, 2):
        np.testing.assert_array_equal(q[w], q_default[w])
        np.testing.assert_array_equal(qd[w], qd_default[w])
        np.testing.assert_array_equal(v[w], qd_default[w])
    np.testing.assert_array_equal(q[1], _per_world(q_before, 3)[1])
    np.testing.assert_array_equal(qd[1], _per_world(qd_before, 3)[1])
    np.testing.assert_array_equal(v[1], _per_world(v_before, 3)[1])


def test_state_flags_select_the_joint_quantity_but_never_the_warm_start(device):
    """JOINT_Q alone leaves the velocity alone; the warm start still re-seeds.

    With the velocity untouched, the re-seed lands on the state's *own* qd --
    which is the whole point of `flags=StateFlags.NONE`: a host that authored a
    state itself uses it to say "drop what you were carrying, mine is correct".
    """
    model, solver, step = _sim(device)
    state = step(10)
    qd_before = state.joint_qd.numpy().copy()

    solver.reset(state, flags=newton.StateFlags.JOINT_Q)

    np.testing.assert_array_equal(state.joint_q.numpy(), model.joint_q.numpy())
    np.testing.assert_array_equal(state.joint_qd.numpy(), qd_before)
    np.testing.assert_array_equal(solver.contact_solve.v_flat.numpy(), qd_before)

    step(1)
    solver.reset(state, flags=newton.StateFlags.NONE)
    np.testing.assert_array_equal(
        solver.contact_solve.v_flat.numpy(), state.joint_qd.numpy()
    )


def test_reset_requires_a_state_and_a_canonical_mask(device):
    _model, solver, step = _sim(device)
    state = step(0)
    with pytest.raises(ValueError):
        solver.reset(None)
    with pytest.raises(ValueError):
        solver.reset(state, wp.zeros(7, dtype=wp.bool, device=device))
    with pytest.raises(TypeError):
        solver.reset(state, wp.zeros(3, dtype=wp.int32, device=device))


# ---------------------------------------------------------------------------
# Isaac Lab's path: a diverged world must not stay diverged.
# ---------------------------------------------------------------------------


def test_nan_warm_start_survives_a_state_rewrite(device):
    """The control case: the warm start, not the state, is what carries NaN.

    Writing a clean joint state (what Isaac Lab authors before it calls the
    reset hook) is *not* enough on its own -- which is why the hook has to
    clear the warm start.
    """
    model, solver, step = _sim(device)
    step(3)
    _poison(solver)
    state = step(1)
    assert not np.isfinite(state.joint_qd.numpy()).all()

    state.joint_q.assign(model.joint_q.numpy())
    state.joint_qd.assign(model.joint_qd.numpy())
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(3)

    assert not np.isfinite(state.joint_qd.numpy()).all()


def test_reset_recovers_a_nan_world(device):
    model, solver, step = _sim(device)
    step(3)
    _poison(solver)
    state = step(1)
    assert not np.isfinite(state.joint_qd.numpy()).all()

    solver.reset(state)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(5)

    assert np.isfinite(state.joint_q.numpy()).all()
    assert np.isfinite(state.joint_qd.numpy()).all()


def test_reset_recovers_only_the_masked_world(device):
    """A reset world recovers; an unflagged diverged world stays diverged.

    Both halves matter: worlds must not leak into one another through the
    solve, and the mask must actually restrict what is cleared.
    """
    model, solver, step = _sim(device)
    step(3)
    _poison(solver)
    state = step(1)
    assert not np.isfinite(state.joint_qd.numpy()).all()

    solver.reset(state, _world_mask(device, 2, [0]))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(5)

    qd = _per_world(state.joint_qd.numpy(), 2)
    q = _per_world(state.joint_q.numpy(), 2)
    assert np.isfinite(qd[0]).all() and np.isfinite(q[0]).all()
    assert not np.isfinite(qd[1]).all()


def test_reset_is_a_valid_start_for_a_settling_stack(device):
    """After a reset the physics is the physics: the cubes settle again.

    Guards the re-seed being *right*, not merely finite -- a warm start left at
    zero or at a stale velocity still converges, so a wrong seed hides until it
    changes where an already-resting stack goes.
    """
    model, solver, step = _sim(device, num_worlds=2)
    state = step(60)
    settled = state.joint_q.numpy().copy()

    solver.reset(state)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(60)

    np.testing.assert_allclose(state.joint_q.numpy(), settled, rtol=0, atol=2e-4)
