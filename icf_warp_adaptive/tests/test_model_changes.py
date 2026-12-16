"""What a host may change on a finalized `newton.Model` after the solver exists.

Domain randomization writes new mass, friction, gains or gravity *in place*
into the model's own `wp.array`s and then calls
`SolverICF.notify_model_changed`. Almost nothing here needs the notify: the
kernels are handed the model's arrays and re-read them every step, so the write
is live on its own. These tests pin that, because the failure mode is silent —
a snapshot taken at construction keeps stepping happily with the build-time
values, and randomization becomes a no-op nobody notices.

The one thing that is *not* device-live is the pair of host booleans deciding
whether the per-dof gain/limit kernel is launched at all; that is what
`notify_model_changed(JOINT_DOF_PROPERTIES)` refreshes.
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
MAX_CONTACT = 8
DT = 0.005

CUBE_HALF = 0.02
CUBE_Z = 0.019  # 1 mm penetration of the bottom face.
CUBE_XY = (0.35, 0.0)


def _scene(device):
    loaded = fixtures.free_cube(
        device=device, rigid_contact_max=MAX_CONTACT * NUM_ENVS, num_worlds=NUM_ENVS
    )
    state = loaded.newton_state
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        joint_q[env * 7 : env * 7 + 7] = [*CUBE_XY, CUBE_Z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 6 : env * 6 + 6] = [0.4, -0.2, 0.1, 0.0, 0.0, 0.0]
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)
    return loaded


def _corner_contacts(device, model):
    """4 bottom-face corner contacts per env, ground as shape0."""
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = []
    for env in range(NUM_ENVS):
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                local = (sx * CUBE_HALF, sy * CUBE_HALF, -CUBE_HALF)
                world = (CUBE_XY[0] + local[0], CUBE_XY[1] + local[1], 0.0)
                entries.append((ground_shape, cube_shapes[env], world, local, (0.0, 0.0, 1.0)))
    return fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)


def _pair_mu(solver, loaded, contacts, device):
    """The friction the constraint kernels actually saw this step."""
    result = solver.contact_patches.compute(
        loaded.newton_state, contacts, control=loaded.newton_control, dt=fixtures.dt_world(loaded.newton_model, DT)
    )
    wp.synchronize_device(device)
    mu = result.pair_mu.numpy()[:, :4]
    return np.unique(np.round(mu, 6))


# --- friction ---------------------------------------------------------------


def test_shape_friction_array_is_the_model_s_own(device):
    """No copy, so an in-place write to the model is what the kernels read.

    This is the whole mechanism behind friction randomization working: the
    patch builder holds `model.shape_material_mu` itself, not a snapshot of it.
    """
    loaded = _scene(device)
    solver = SolverICF(loaded.newton_model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    assert (
        solver.contact_patches.contact_shape_mu.ptr == loaded.newton_model.shape_material_mu.ptr
    )


def test_friction_written_into_the_model_reaches_the_kernels(device):
    """Randomize mu in place; the next step's `pair_mu` must follow it."""
    loaded = _scene(device)
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    contacts = _corner_contacts(device, model)

    before = _pair_mu(solver, loaded, contacts, device)
    assert before.size > 0 and np.all(before > 0.0)

    # What `randomize_rigid_body_material` does: write the model array in place.
    mu = model.shape_material_mu.numpy()
    mu[:] = 0.001
    model.shape_material_mu.assign(mu)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    after = _pair_mu(solver, loaded, contacts, device)
    # Both shapes at 0.001 combine (harmonic mean) back to 0.001.
    np.testing.assert_allclose(after, [0.001], atol=1e-6)


def test_friction_is_live_without_any_notify(device):
    """The array is shared, so the notify is a courtesy, not the mechanism."""
    loaded = _scene(device)
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    contacts = _corner_contacts(device, model)
    _pair_mu(solver, loaded, contacts, device)

    mu = model.shape_material_mu.numpy()
    mu[:] = 0.25
    model.shape_material_mu.assign(mu)
    # Deliberately no notify_model_changed here.
    np.testing.assert_allclose(_pair_mu(solver, loaded, contacts, device), [0.25], atol=1e-6)


def test_explicit_contact_friction_overrides_a_uniform_model_and_stops_tracking(device):
    """`contact_friction` is an override, and an override owns its values.

    A uniformly-authored model is the case `IcfParams.contact_friction`
    replaces outright, so that one array is the solver's own and a later model
    write must *not* move it — otherwise the override would silently lose to
    whatever wrote last.
    """
    loaded = _scene(device)
    model = loaded.newton_model
    mu = model.shape_material_mu.numpy()
    mu[:] = 0.9  # make the model uniform, so the override applies
    model.shape_material_mu.assign(mu)

    solver = SolverICF(
        model,
        params=replace(IcfParams(), contact_friction=0.42, max_rigid_contact=MAX_CONTACT),
    )
    contacts = _corner_contacts(device, model)
    assert solver.contact_patches.contact_shape_mu.ptr != model.shape_material_mu.ptr
    np.testing.assert_allclose(_pair_mu(solver, loaded, contacts, device), [0.42], atol=1e-6)

    mu[:] = 0.05
    model.shape_material_mu.assign(mu)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    np.testing.assert_allclose(_pair_mu(solver, loaded, contacts, device), [0.42], atol=1e-6)


def test_heterogeneous_model_friction_wins_over_the_override(device):
    """Documented on `IcfParams.contact_friction`; and it stays live."""
    loaded = _scene(device)
    model = loaded.newton_model
    solver = SolverICF(
        model,
        params=replace(IcfParams(), contact_friction=0.42, max_rigid_contact=MAX_CONTACT),
    )
    # `free_cube` authors different mu on cube and ground, so the model wins.
    assert solver.contact_patches.contact_shape_mu.ptr == model.shape_material_mu.ptr


# --- inertial and global properties -----------------------------------------


def _step(solver, loaded, contacts, device, n=3):
    model = loaded.newton_model
    state_in = loaded.newton_state
    state_out = model.state()
    for _ in range(n):
        state_in.clear_forces()
        solver.step(state_in, state_out, loaded.newton_control, contacts, DT)
        state_in, state_out = state_out, state_in
    wp.synchronize_device(device)
    loaded.newton_state = state_in
    return state_in.body_qd.numpy().copy()


@pytest.mark.parametrize(
    "field, scale",
    [("body_mass", 50.0), ("body_inertia", 50.0), ("gravity", 0.0)],
)
def test_inertial_and_global_properties_are_read_live(device, field, scale):
    """Mass, inertia and gravity are the model's arrays, re-read every step.

    Nothing caches them, so `notify_model_changed` has nothing to do for
    `BODY_INERTIAL_PROPERTIES` or `MODEL_PROPERTIES` — but a future snapshot
    would break randomization silently, which is what this catches.
    """
    loaded = _scene(device)
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    contacts = _corner_contacts(device, model)

    before = _step(solver, loaded, contacts, device)
    arr = getattr(model, field)
    arr.assign(arr.numpy() * scale)
    after = _step(solver, loaded, contacts, device)
    assert not np.allclose(before, after, atol=1e-6)


# --- per-dof constraint gates -----------------------------------------------


def test_joint_dof_notify_refreshes_the_pd_gate(device):
    """A gain lifted off zero must switch the per-dof kernel back on.

    The two gates are host booleans (the kernel launch is skipped entirely when
    neither a gain nor a limit can apply), so unlike everything else here they
    genuinely need the notify.
    """
    loaded = fixtures.pendulum_pd(device=device, num_worlds=NUM_ENVS)
    model = loaded.newton_model
    ke0 = model.joint_target_ke.numpy().copy()
    kd0 = model.joint_target_kd.numpy().copy()
    model.joint_target_ke.assign(np.zeros_like(ke0))
    model.joint_target_kd.assign(np.zeros_like(kd0))

    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    assert solver.contact_solve._model_can_have_pd_terms is False

    model.joint_target_ke.assign(ke0)
    model.joint_target_kd.assign(kd0)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    assert solver.contact_solve._model_can_have_pd_terms is True


def test_unrelated_flags_leave_the_gates_alone(device):
    """The refresh costs a synchronization, so only its own flag pays for it."""
    loaded = fixtures.pendulum_pd(device=device, num_worlds=NUM_ENVS)
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    assert solver.contact_solve._model_can_have_pd_terms is True

    model.joint_target_ke.assign(np.zeros_like(model.joint_target_ke.numpy()))
    model.joint_target_kd.assign(np.zeros_like(model.joint_target_kd.numpy()))
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    assert solver.contact_solve._model_can_have_pd_terms is True


def test_joint_dof_notify_refreshes_the_velocity_limit_gate(device):
    """A velocity limit written after construction needs the same notify.

    It is a third host boolean alongside the PD and position-limit gates, and
    it is the one that can be the *only* thing arming the per-dof kernel: the
    fixture is position-unlimited and ungained, so without this refresh the
    limit would be uploaded and never read.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=None, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    cs = solver.contact_solve
    assert cs._model_can_have_velocity_limit_terms is False

    model.joint_velocity_limit.assign(np.full_like(model.joint_velocity_limit.numpy(), 2.0))
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    assert cs._model_can_have_velocity_limit_terms is True

    # And the value itself is live off the model array, so the refreshed gate
    # is all it took: no re-upload, no second construction.
    solver.step(loaded.newton_state, model.state(), loaded.newton_control, None, 0.005)
    wp.synchronize_device(device)
    assert cs.limit_vhat_lower.numpy()[0, 0] == pytest.approx(-2.0)
    assert cs.limit_vhat_upper.numpy()[0, 0] == pytest.approx(-2.0)


def test_velocity_limit_value_is_read_live(device):
    """Randomizing `joint_velocity_limit` in place needs no notify at all.

    Only the all-off gate is a host boolean; the array itself is handed to the
    kernel and re-read every step, as `body_mass` and friends are.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=2.0, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=MAX_CONTACT))
    cs = solver.contact_solve

    model.joint_velocity_limit.assign(np.full_like(model.joint_velocity_limit.numpy(), 0.5))
    solver.step(loaded.newton_state, model.state(), loaded.newton_control, None, 0.005)
    wp.synchronize_device(device)
    assert cs.limit_vhat_lower.numpy()[0, 0] == pytest.approx(-0.5)
