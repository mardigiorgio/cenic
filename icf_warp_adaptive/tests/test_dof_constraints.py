"""Per-DOF constraints: PD actuation gains and joint limits.

`fixtures.pendulum_pd` is contact-free, so the solve runs purely on per-DOF
constraints: the gradient there is `A v - r - dof_impulse`, and the closed
loop settles at the analytic PD/gravity equilibrium. `fixtures.multi_joints`
adds a prismatic slider that gravity drives onto its lower limit.
"""

from __future__ import annotations

from dataclasses import replace

import fixtures
import newton
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams, SolverICF

DT = 0.005


@pytest.fixture(scope="module")
def pendulum(device):
    loaded = fixtures.pendulum_pd(device=device, rigid_contact_max=8, num_worlds=1)
    solver = SolverICF(loaded.newton_model, params=replace(IcfParams(), max_rigid_contact=8))
    return device, loaded, solver


def test_model_has_pd_and_limit_terms(pendulum):
    _device, _loaded, solver = pendulum
    icf = solver
    assert icf.contact_solve._model_can_have_pd_terms
    assert icf.contact_solve._model_can_have_limit_terms


def test_pd_pendulum_tracks_target(pendulum):
    """Closed loop: the pendulum settles at the PD/gravity equilibrium
    kp*(q_target - q) = tau_gravity(q)."""
    device, loaded, solver = pendulum
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control
    q_target = 0.6

    tp = loaded.newton_control.joint_target_q.numpy()
    tp[:] = q_target
    loaded.newton_control.joint_target_q.assign(tp)

    joint_q = state.joint_q.numpy()
    joint_q[:] = 0.0
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(np.zeros_like(state.joint_qd.numpy()))

    state_0, state_1 = state, model.state()
    for _ in range(800):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    q = float(state_0.joint_q.numpy()[0])
    qd = float(state_0.joint_qd.numpy()[0])
    assert abs(qd) < 1e-4  # Settled.

    # Steady state: kp (q_target - q) = m g l sin(q) for the arm about the
    # hinge (m = arm mass, l = 0.25 m to the arm COM).
    masses = solver.free_motion.model.body_mass.numpy()
    m_arm = masses[-1]
    kp = 60.0
    residual = kp * (q_target - q) - m_arm * 9.81 * 0.25 * np.sin(q)
    assert residual == pytest.approx(0.0, abs=1e-3 * kp)
    # And it actually moved toward the target.
    assert 0.3 < q < q_target


def test_pd_effort_limit_saturates(pendulum):
    """With a tiny effort limit, the applied impulse saturates at dt*e."""
    device, loaded, solver = pendulum
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control
    cs = solver.contact_solve

    # Force a far-away target so y >> e.
    tp = loaded.newton_control.joint_target_q.numpy()
    tp[:] = 50.0
    loaded.newton_control.joint_target_q.assign(tp)
    effort = loaded.newton_model.joint_effort_limit.numpy()
    effort_orig = effort.copy()
    effort[:] = 0.5
    loaded.newton_model.joint_effort_limit.assign(effort)
    try:
        joint_q = state.joint_q.numpy()
        joint_q[:] = 0.0
        state.joint_q.assign(joint_q)
        state.joint_qd.assign(np.zeros_like(state.joint_qd.numpy()))
        state_1 = model.state()
        solver.step(state, state_1, control, None, DT)
        wp.synchronize_device(device)
        impulse = cs.dof_impulse.numpy()[0, 0]
        assert impulse == pytest.approx(DT * 0.5, rel=1e-6)
    finally:
        loaded.newton_model.joint_effort_limit.assign(effort_orig)


# ---------------------------------------------------------------------------
# GPU: joint limits on the multi_joints prismatic slider.
# ---------------------------------------------------------------------------


def test_prismatic_lower_limit_holds(device):
    loaded = fixtures.multi_joints(device=device, rigid_contact_max=32, num_worlds=1)
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control
    pipeline = loaded.collision_pipeline()
    contacts = pipeline.contacts()
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=32))
    assert solver.contact_solve._model_can_have_limit_terms

    state_0, state_1 = state, model.state()
    for _ in range(400):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 0.01)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    # The prismatic dof (limits [-0.3, 0.3]) must respect its lower limit to
    # within the near-rigid regularization, and must actually be resting on
    # the limit (gravity pulls it down).
    joint_q = state_0.joint_q.numpy()
    joint_q_start = loaded.newton_model.joint_q_start.numpy()
    joint_type = loaded.newton_model.joint_type.numpy()

    pris = [j for j, t in enumerate(joint_type) if int(t) == int(newton.JointType.PRISMATIC)]
    assert pris
    q_pris = float(joint_q[int(joint_q_start[pris[0]])])
    assert q_pris > -0.305  # Not blasting through the limit.
    assert q_pris < -0.295  # Resting on it (slight penetration allowed).


# ---------------------------------------------------------------------------
# GPU: multi-axis joint limits on D6 joints.
#
# ICF marks a dof limit-carrying when the dof is the rate of its own scalar
# coordinate, which holds for every D6 axis — Newton's
# `transform_{2d,3d}_rotational_axes` return the axes for which
# `w = sum_i axis_i(q) * qd_i`. The old gate keyed on `axis_count == 1` instead,
# so a 2- or 3-axis D6 carried limits that were read, uploaded and dropped;
# `repro/multi_axis_joint_limits.py` is the humanoid that diverged to NaN
# because of it.
# ---------------------------------------------------------------------------


def test_d6_multi_axis_dofs_are_limit_supported(device):
    """Every axis of a 2- and a 3-axis D6 joint carries a limit term."""
    from icf_warp.model_maps import dof_index_maps

    loaded = fixtures.d6_pendulums(device=device)
    supported = dof_index_maps(loaded.newton_model, device).limit_supported.numpy()
    # dof 0 is the revolute pendulum, dofs 1-2 the D6 pendulum's two axes.
    assert list(supported[:3]) == [1, 1, 1]

    loaded = fixtures.d6_three_axis(device=device)
    supported = dof_index_maps(loaded.newton_model, device).limit_supported.numpy()
    # dofs 0-5 are the free root (no scalar coordinates), 6-8 the D6's axes.
    assert list(supported[:9]) == [0, 0, 0, 0, 0, 0, 1, 1, 1]


def _drive_d6_pendulums(device, torque, seconds, dt=DT):
    """Constant torque on the revolute dof and on the D6's first angular dof."""
    loaded = fixtures.d6_pendulums(device=device)
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control

    joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_f[0] = torque  # revolute
    joint_f[1] = torque  # D6, first angular axis
    control.joint_f.assign(joint_f)

    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=8))
    state_0, state_1 = state, model.state()
    for _ in range(int(round(seconds / dt))):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)
    return state_0.joint_q.numpy()


def test_d6_multi_axis_limit_holds(device):
    """A driven 2-axis D6 joint stops at its limit instead of sailing past it.

    Constant torque well past what the limit has to absorb; before multi-axis
    support this reached ~95 rad against a 0.5 rad stop.
    """
    q = _drive_d6_pendulums(device, torque=2.0, seconds=1.0)
    limit = 0.5
    # A near-rigid limit legitimately overshoots by a fraction of a mrad.
    assert q[1] == pytest.approx(limit, abs=1e-3)
    assert abs(q[1]) < limit + 5e-3


def test_d6_matches_revolute_under_the_same_limit(device):
    """Same inertia, same torque, same limit — so the same resting angle.

    The two pendulums differ only in how the joint is declared, which is what
    makes this an equivalence check rather than a tolerance check.
    """
    q = _drive_d6_pendulums(device, torque=2.0, seconds=1.0)
    assert q[1] == pytest.approx(q[0], abs=1e-5)


def test_d6_second_axis_limit_holds(device):
    """The limit acts on the *second* angular axis too, not just the first."""
    loaded = fixtures.d6_pendulums(device=device)
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control

    joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_f[2] = 2.0  # the D6's *second* angular axis
    control.joint_f.assign(joint_f)

    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=8))
    state_0, state_1 = state, model.state()
    for _ in range(200):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    assert float(state_0.joint_q.numpy()[2]) == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize("fixture,dofs", [("d6_pendulums", (1, 2)), ("d6_three_axis", (6, 7, 8))])
def test_d6_coordinate_rate_equals_dof_velocity(device, fixture, dofs):
    """`qd_i == d/dt q_i` on every D6 axis — the property the limit relies on.

    This is the reason a *diagonal* limit term is exact for a multi-axis D6, and
    the reason BALL and DISTANCE get refused instead. If Newton ever changes the
    angular parameterization this fails before the limit tests do, and says why.
    """
    from icf_warp.model_maps import dof_index_maps

    loaded = getattr(fixtures, fixture)(device=device)
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control

    # A dof and its coordinate share an index only when every joint is
    # one-coord-per-dof; `d6_three_axis`'s free root (7 coords, 6 dofs) shifts
    # them apart, so go through the map rather than assuming.
    dof_coord = dof_index_maps(model, device).dof_coord_index.numpy()
    coords = [int(dof_coord[dof]) for dof in dofs]
    assert all(coord >= 0 for coord in coords)

    # Seed a pose and a velocity well away from the identity, so the 2-/3-axis
    # coordinate maps are exercised somewhere non-degenerate. Stay inside the
    # +/-0.4 limits so no limit impulse fires and the rates stay smooth.
    rng = np.random.default_rng(0)
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for coord in coords:
        joint_q[coord] = 0.1
    joint_qd[list(dofs)] = rng.uniform(-0.3, 0.3, size=len(dofs))
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)

    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=8))
    state_1 = model.state()
    q_before = state.joint_q.numpy().copy()
    qd_before = state.joint_qd.numpy().copy()
    solver.step(state, state_1, control, None, DT)
    wp.synchronize_device(device)
    q_after = state_1.joint_q.numpy()
    qd_after = state_1.joint_qd.numpy()

    for dof, coord in zip(dofs, coords, strict=True):
        measured = (q_after[coord] - q_before[coord]) / DT
        # Semi-implicit integration advances q with the *post*-step velocity.
        assert measured == pytest.approx(qd_after[dof], rel=1e-4, abs=1e-5)
        # And the step actually moved, so this is not passing on zeros.
        assert abs(qd_before[dof]) > 1e-3


def test_unlimited_dof_is_inactive(device):
    """Newton spells "unlimited" as +/-MAXVAL = +/-1e10, not +/-inf.

    `isfinite` is true for 1e10, so testing it armed both sides of a limit on
    every unlimited dof. Inert numerically — `vhat` lands around -1e12 and never
    triggers — but it is the predicate the model-support refusals key on.
    """
    loaded = fixtures.multi_joints(device=device, rigid_contact_max=32, num_worlds=1)
    model = loaded.newton_model

    lower = model.joint_limit_lower.numpy()
    upper = model.joint_limit_upper.numpy()
    unlimited = np.flatnonzero((lower <= -0.5e10) & (upper >= 0.5e10))
    assert unlimited.size, "fixture no longer has an unlimited dof to check"

    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=32))
    solver.step(loaded.newton_state, model.state(), loaded.newton_control, None, 0.01)
    wp.synchronize_device(device)

    cs = solver.contact_solve
    dof_per_env = cs.dof_per_env
    lower_active = cs.limit_lower_active.numpy()
    upper_active = cs.limit_upper_active.numpy()
    for dof in unlimited:
        env, i = int(dof) // dof_per_env, int(dof) % dof_per_env
        assert lower_active[env, i] == 0
        assert upper_active[env, i] == 0


# ---------------------------------------------------------------------------
# GPU: joint velocity limits.
#
# A velocity limit is the *same* pair of half-spaces the position limit uses,
# with vhat_l = vhat_u = -vmax and no bias denominator, so it needs no new
# clique in `dof_constraint_terms` and no extra line-search work. What these
# pin is the two places that can go wrong: the "unlimited" sentinel (1e6 here,
# *not* the +/-MAXVAL the position limit uses) and the tightening rule where a
# dof carries both kinds of limit.
# ---------------------------------------------------------------------------


VELOCITY_LIMIT = 2.0


def _swing_peak_speed(device, *, velocity_limit, position_limit=None, steps=400, dt=0.002):
    """Peak |qd| of the velocity-limited pendulum over a free swing, and its solver."""
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=velocity_limit,
        position_limit=position_limit,
        device=device,
        rigid_contact_max=8,
    )
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=8))
    state_0, state_1 = loaded.newton_state, model.state()
    peak = 0.0
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, loaded.newton_control, None, dt)
        state_0, state_1 = state_1, state_0
        peak = max(peak, abs(float(state_0.joint_qd.numpy()[0])))
    wp.synchronize_device(device)
    return peak, solver, state_0


def test_velocity_limit_gate_is_independent_of_position_limits(device):
    """A velocity limit alone arms the per-dof kernel.

    The fixture is position-unlimited on purpose: `_model_can_have_limit_terms`
    is False, so if the two gates were one the constraint would never be built.
    """
    loaded = fixtures.velocity_limited_pendulum(device=device, rigid_contact_max=8)
    solver = SolverICF(loaded.newton_model, params=replace(IcfParams(), max_rigid_contact=8))
    cs = solver.contact_solve
    assert cs._model_can_have_limit_terms is False
    assert cs._model_can_have_velocity_limit_terms is True


def test_velocity_limit_caps_the_swing(device):
    """Gravity drives the arm through the bottom; |qd| must stay at the limit."""
    peak, _solver, _state = _swing_peak_speed(device, velocity_limit=VELOCITY_LIMIT)
    # Near-rigid, so a small overshoot is legitimate; 6 rad/s is not.
    assert peak == pytest.approx(VELOCITY_LIMIT, abs=1e-3)
    assert peak < VELOCITY_LIMIT + 1e-3


def test_unlimited_pendulum_blows_past_the_limit(device):
    """The control for the test above: without the limit the swing reaches ~6 rad/s.

    Newton spells "no velocity limit" as 1e6, not as +/-MAXVAL and not as inf,
    so `velocity_limit=None` here leaves that default in place — and it must arm
    nothing. If the position sentinel (0.5e10) were reused, 1e6 would read as a
    1e6 rad/s limit: still inert, but the gate would be on and this test would
    pass for the wrong reason, which is why the gate is asserted too.
    """
    peak, solver, _state = _swing_peak_speed(device, velocity_limit=None)
    assert solver.contact_solve._model_can_have_velocity_limit_terms is False
    assert peak > 3.0 * VELOCITY_LIMIT

    cs = solver.contact_solve
    assert cs.limit_lower_active.numpy()[0, 0] == 0
    assert cs.limit_upper_active.numpy()[0, 0] == 0


def test_velocity_limit_arms_both_sides(device):
    """|v| <= vmax is two half-spaces, so both sides carry vhat = -vmax."""
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=VELOCITY_LIMIT, device=device, rigid_contact_max=8
    )
    model = loaded.newton_model
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=8))
    solver.step(loaded.newton_state, model.state(), loaded.newton_control, None, DT)
    wp.synchronize_device(device)

    cs = solver.contact_solve
    assert cs.limit_lower_active.numpy()[0, 0] == 1
    assert cs.limit_upper_active.numpy()[0, 0] == 1
    assert cs.limit_vhat_lower.numpy()[0, 0] == pytest.approx(-VELOCITY_LIMIT)
    assert cs.limit_vhat_upper.numpy()[0, 0] == pytest.approx(-VELOCITY_LIMIT)
    assert cs.limit_Rinv.numpy()[0, 0] > 0.0


def test_velocity_limit_tightens_the_position_limit_vhat(device):
    """With both kinds of limit, each side takes the *larger* vhat.

    `vhat_l` and `-vmax` are both lower bounds on the same scalar `v`, so the
    binding one is their max — exactly the intersection of the two half-spaces,
    enforced by one near-rigid penalty rather than two stacked ones. Far from
    the stop the velocity bound wins, which is the case this pins: the position
    vhat there is a large negative number.
    """
    position_limit = 1.2
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=VELOCITY_LIMIT,
        position_limit=position_limit,
        device=device,
        rigid_contact_max=8,
    )
    model = loaded.newton_model
    params = replace(IcfParams(), max_rigid_contact=8)
    solver = SolverICF(model, params=params)
    q0 = float(loaded.newton_state.joint_q.numpy()[0])
    solver.step(loaded.newton_state, model.state(), loaded.newton_control, None, DT)
    wp.synchronize_device(device)

    denom = DT * (1.0 + params.limit_beta)
    vhat_l_pos = (-position_limit - q0) / denom
    vhat_u_pos = (q0 - position_limit) / denom
    # The pendulum starts well inside its stops, so the position vhats really
    # are the slack pair here and the test is not comparing two equal numbers.
    assert vhat_l_pos < -VELOCITY_LIMIT
    assert vhat_u_pos < -VELOCITY_LIMIT

    cs = solver.contact_solve
    assert cs.limit_vhat_lower.numpy()[0, 0] == pytest.approx(
        max(vhat_l_pos, -VELOCITY_LIMIT), rel=1e-5
    )
    assert cs.limit_vhat_upper.numpy()[0, 0] == pytest.approx(
        max(vhat_u_pos, -VELOCITY_LIMIT), rel=1e-5
    )


def test_position_limit_wins_when_it_is_the_tighter_bound(device):
    """At the stop the position vhat exceeds -vmax and takes the side back."""
    position_limit = 1.2
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=VELOCITY_LIMIT,
        position_limit=position_limit,
        device=device,
        rigid_contact_max=8,
    )
    model = loaded.newton_model
    params = replace(IcfParams(), max_rigid_contact=8)
    # Park the arm exactly on its lower stop: vhat_l_pos = 0 > -vmax.
    q = loaded.newton_state.joint_q.numpy()
    q[0] = -position_limit
    loaded.newton_state.joint_q.assign(q)
    solver = SolverICF(model, params=params)
    solver.step(loaded.newton_state, model.state(), loaded.newton_control, None, DT)
    wp.synchronize_device(device)

    cs = solver.contact_solve
    assert cs.limit_vhat_lower.numpy()[0, 0] == pytest.approx(0.0, abs=1e-4)
    # The upper side is still slack, so the velocity bound holds it.
    assert cs.limit_vhat_upper.numpy()[0, 0] == pytest.approx(-VELOCITY_LIMIT, rel=1e-5)


def test_zero_velocity_limit_locks_the_dof(device):
    """`vmax == 0` is authored and enforceable: it pins the dof at rest.

    Not folded in with "unlimited" precisely because it *is* enforceable —
    dropping it would be the silent-physics case the refusals exist to prevent.
    """
    peak, _solver, state = _swing_peak_speed(device, velocity_limit=0.0, steps=100)
    assert peak < 1e-2
    # And it stayed where it started rather than drifting.
    assert abs(float(state.joint_q.numpy()[0])) < 1e-3


@pytest.fixture(scope="module")
def floating_base(device):
    loaded = fixtures.floating_base_pd(device=device, rigid_contact_max=8, num_worlds=1)
    solver = SolverICF(loaded.newton_model, params=replace(IcfParams(), max_rigid_contact=8))
    return device, loaded, solver


def test_position_target_gathers_onto_the_hinge_dof(floating_base):
    """The target->DOF map, on the one scene where the two indexings differ.

    A FREE joint carries 7 target slots against 6 DOFs, so the hinge's position
    target sits at slot 7 and must drive DOF 6. `dof_target_source_index` builds
    that map off `joint_target_q_start` and `gather_dof_targets` applies it;
    read at the DOF index instead and the kernels would take slot 6 -- a
    component of the base's orientation quaternion -- as the hinge's target.
    """
    _device, loaded, solver = floating_base
    model, control = loaded.newton_model, loaded.newton_control
    assert model.joint_coord_count == 8
    assert model.joint_dof_count == 7

    hinge_coord = int(model.joint_target_q_start.numpy()[1])
    assert hinge_coord == 7
    assert solver._target_index.numpy()[6] == hinge_coord

    target_q = control.joint_target_q.numpy()
    target_q[:] = 0.0
    target_q[hinge_coord] = 0.6
    control.joint_target_q.assign(target_q)

    gathered = solver._dof_position_target(control.joint_target_q).numpy()
    assert gathered.shape == (7,)
    assert gathered[6] == pytest.approx(0.6)
    assert np.all(gathered[:6] == 0.0)


def test_floating_base_hinge_tracks_its_position_target(floating_base):
    """Closed loop through the gather: the hinge settles on its target.

    The scene has no gravity and the base is free, so there is no torque to
    balance -- the PD equilibrium is exactly `q_target`, and a target read at
    the wrong index shows up as the hinge parking somewhere else entirely.
    """
    device, loaded, solver = floating_base
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control
    q_target = 0.6

    target_q = control.joint_target_q.numpy()
    target_q[:] = 0.0
    target_q[int(model.joint_target_q_start.numpy()[1])] = q_target
    control.joint_target_q.assign(target_q)
    state.joint_qd.assign(np.zeros_like(state.joint_qd.numpy()))

    state_0, state_1 = state, model.state()
    for _ in range(1200):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    assert float(state_0.joint_qd.numpy()[6]) == pytest.approx(0.0, abs=1e-3)
    assert float(state_0.joint_q.numpy()[7]) == pytest.approx(q_target, abs=1e-4)
