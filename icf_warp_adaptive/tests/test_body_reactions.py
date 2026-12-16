"""`State.body_qdd` and `State.body_parent_f`, the reaction outputs sensors read.

Both are Newton *extended* state attributes, so they exist only when a host
asked for them; `icf_warp/reactions.py` writes them and `SolverICF.step()`
launches nothing for them otherwise.

The analytic cases here are newton's own `tests/test_parent_force.py` scenes and
tolerances, run against `SolverICF` instead of SolverMuJoCo — a static
pendulum's reaction is its weight, a spinning one's adds the centripetal term,
and a wrench applied to the tip of a two-link chain arrives whole at the base.
The rest pin what those cannot: that `body_qdd` is the derivative of `body_qd`
and not some near neighbour of it (finite differenced against the solver's own
output), that a contact unloads the joint that would otherwise carry the weight,
and that the A side of a two-dynamic-body patch is shifted and signed right.
"""

from __future__ import annotations

import fixtures
import newton
import numpy as np
import pytest
import warp as wp

from icf_warp import SolverICF

DT = 0.005
GRAVITY = 9.81


def _states(model, *attributes):
    """Two states carrying `attributes`, with body_q/body_qd from joint_q/qd."""
    model.request_state_attributes(*attributes)
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    return state_in, state_out


def _settle(solver, model, state_in, state_out, *, steps, dt):
    """Step `steps` times through Newton's collision pipeline; returns the
    state holding the last result."""
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    for _ in range(steps):
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, dt)
        state_in, state_out = state_out, state_in
    return state_in


@pytest.mark.parametrize(
    "parent_xform",
    [
        None,
        wp.transform(wp.vec3(5.0, 3.0, -2.0), wp.quat_identity()),
        wp.transform(
            wp.vec3(1.0, 2.0, 3.0),
            wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi * 0.5),
        ),
    ],
    ids=["origin", "translated", "rotated"],
)
def test_static_pendulum_reaction_is_the_weight(device, parent_xform):
    """A pendulum hanging at rest: the joint holds up `m*g`, and no moment.

    Repeated over three anchor transforms because `body_parent_f` is referenced
    to the *child's COM* in world axes — a reaction accidentally left at the
    joint anchor or in a joint frame agrees with the answer only at the origin.
    """
    model = fixtures.parent_force_pendulum(parent_xform=parent_xform, device=device)
    state_in, state_out = _states(model, "body_parent_f")

    solver = SolverICF(model)
    solver.step(state_in, state_out, None, None, DT)

    parent_f = state_out.body_parent_f.numpy()[0]
    weight = float(model.body_mass.numpy()[0]) * GRAVITY
    np.testing.assert_allclose(parent_f[:3], [0.0, 0.0, weight], rtol=1e-4)
    np.testing.assert_allclose(parent_f[3:6], [0.0, 0.0, 0.0], atol=1e-2)


def test_spinning_pendulum_reaction_adds_the_centripetal_term(device):
    """A pendulum swept about +Z at 5 rad/s pulls the joint inward by m*w^2*r.

    The velocity-product term is the whole point: it enters `body_parent_f`
    through `w x (I w)` and through the bias acceleration inside `a`, neither of
    which the static case exercises.
    """
    radius, omega = 1.0, 5.0
    model = fixtures.parent_force_pendulum(
        joint_axis=(0.0, 0.0, 1.0), child_offset=(-radius, 0.0, 0.0), device=device
    )
    model.request_state_attributes("body_parent_f")
    state_in, state_out = model.state(), model.state()
    state_in.joint_qd.assign([omega])
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    solver = SolverICF(model)
    # The warm start is seeded from the model's default velocities and then
    # carried across steps, so a state velocity authored behind the solver's
    # back needs `reset()` to be seen. StateFlags.NONE keeps the authored
    # state and re-seeds the warm start from it; without it the first solve
    # starts from v = 0 and lands a rounding step off the exact reaction.
    solver.reset(state_in, flags=newton.StateFlags.NONE)
    solver.step(state_in, state_out, None, None, DT)

    parent_f = state_out.body_parent_f.numpy()[0]
    mass = float(model.body_mass.numpy()[0])
    np.testing.assert_allclose(
        parent_f[:3],
        [-mass * omega**2 * radius, 0.0, mass * GRAVITY],
        rtol=1e-4,
    )
    np.testing.assert_allclose(parent_f[3:6], [0.0, 0.0, 0.0], atol=1e-2)


@pytest.mark.parametrize(
    ("dof", "magnitude", "expected_lin", "expected_ang"),
    [
        # A +Y force on the tip: the base joint cancels it and picks up the
        # moment of a force applied two metres below its own COM.
        (1, 10.0, (0.0, -10.0, None), (-20.0, 0.0, 0.0)),
        # A +X torque on the tip: neither revolute (about +Y) can rotate away
        # from it, so the base carries all of it and no extra force.
        (3, 5.0, (0.0, 0.0, None), (-5.0, 0.0, 0.0)),
    ],
    ids=["linear_force", "torque"],
)
def test_tip_wrench_arrives_whole_at_the_base(
    device, dof, magnitude, expected_lin, expected_ang
):
    """`State.body_f` on the far link shows up in the base joint's reaction.

    This is the test that pins the subtree gather: link 1's own wrench has to
    reach link 0 shifted by the two metres between their COMs, so a missing
    shift shows up in the moment and a missing gather in the force.
    """
    model = fixtures.parent_force_two_link(device=device)
    state_in, state_out = _states(model, "body_parent_f")

    body_f = np.zeros((2, 6), dtype=np.float32)
    body_f[1, dof] = magnitude
    state_in.body_f.assign(body_f.flatten())

    solver = SolverICF(model)
    solver.step(state_in, state_out, None, None, DT)

    parent_f = state_out.body_parent_f.numpy()[0]
    total_weight = float(model.body_mass.numpy().sum()) * GRAVITY
    expected = list(expected_lin)
    expected[2] = total_weight
    np.testing.assert_allclose(parent_f[:3], expected, rtol=1e-4)
    np.testing.assert_allclose(parent_f[3:6], expected_ang, atol=1e-2)


def test_free_fall_body_qdd_is_gravity(device):
    """A released body reports `+g`, so `SensorIMU` reads zero specific force.

    The sensor computes `spatial_top(body_qdd) - gravity`, so reporting the
    *proper* acceleration (zero, what an accelerometer measures) instead of the
    coordinate one would leave a free-falling IMU reading `+g` upward.
    """
    scene = fixtures.free_cube(device=device, num_worlds=1)
    model = scene.newton_model
    state_in, state_out = _states(model, "body_qdd", "body_parent_f")

    solver = SolverICF(model)
    solver.step(state_in, state_out, None, None, 1.0e-3)

    body_qdd = state_out.body_qdd.numpy()[0]
    gravity = model.gravity.numpy()[0]
    np.testing.assert_allclose(body_qdd[:3], gravity, rtol=1e-5)
    np.testing.assert_allclose(body_qdd[3:6], [0.0, 0.0, 0.0], atol=1e-4)
    # Nothing is transmitted through a free joint in free fall, so the
    # backward-pass residual this reports for a root is zero.
    np.testing.assert_allclose(state_out.body_parent_f.numpy()[0], np.zeros(6), atol=1e-3)


@pytest.mark.parametrize("scene_name", ["free_cube", "multi_joints", "branching_tree"])
def test_body_qdd_is_the_derivative_of_body_qd(device, scene_name):
    """Finite-difference `body_qd` across a step and compare.

    `body_qdd` is built as `a_bias + J qdd` rather than by differencing, so the
    two are independent constructions and agreeing to f32 round-off means the
    Jacobian contraction and the bias term are both right — including on a
    branching tree, where a body's acceleration depends on every ancestor's dof.

    Run without contacts and after a warm-up, so the only thing that could
    separate them is the algebra.
    """
    scene = getattr(fixtures, scene_name)(device=device, num_worlds=1)
    model = scene.newton_model
    model.request_state_attributes("body_qdd")
    state_in, state_out = model.state(), model.state()
    state_in.joint_q.assign(scene.newton_state.joint_q)
    state_in.joint_qd.assign(scene.newton_state.joint_qd)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    solver = SolverICF(model)
    dt = 1.0e-4
    for _ in range(20):
        solver.step(state_in, state_out, None, None, dt)
        state_in, state_out = state_out, state_in

    body_qd_before = state_in.body_qd.numpy().copy()
    solver.step(state_in, state_out, None, None, dt)
    finite_difference = (state_out.body_qd.numpy() - body_qd_before) / dt

    np.testing.assert_allclose(state_out.body_qdd.numpy(), finite_difference, atol=1e-5)


def test_ground_contact_unloads_the_supporting_joint(device):
    """A box resting on the ground leaves its prismatic joint carrying nothing.

    Without the contact term this joint would report the full `m*g` — the same
    number the static pendulum above reports — so the assertion is against the
    weight, not against zero in isolation.
    """
    model = fixtures.sliding_box_on_ground(device=device)
    state_in, state_out = _states(model, "body_parent_f", "body_qdd")

    solver = SolverICF(model)
    settled = _settle(solver, model, state_in, state_out, steps=1500, dt=1.0 / 500.0)

    weight = float(model.body_mass.numpy()[0]) * GRAVITY
    parent_f = settled.body_parent_f.numpy()[0]
    assert abs(parent_f[2]) < 1.0e-3 * weight, (parent_f, weight)
    np.testing.assert_allclose(settled.body_qdd.numpy()[0], np.zeros(6), atol=1e-2)


def test_two_dynamic_body_patch_reports_zero_net_reaction(device):
    """Stacked free cubes at rest: both roots report a zero backward-pass sum.

    Every body here is its own free root, so `body_parent_f` is the residual
    balancing gravity against contacts. The lower cube is the *A* body of the
    cube-on-cube patch, whose wrench is the one shifted from B's COM to A's and
    negated — get either wrong and this cube reports the upper cube's weight
    rather than zero.

    Three worlds, because the contact wrench is the one term indexed
    per-environment (`env * bodies_per_env + patch_body_*_local`); at one world
    that arithmetic is the identity and cannot be wrong.
    """
    scene = fixtures.two_cubes(device=device, num_worlds=3)
    model = scene.newton_model
    state_in, state_out = _states(model, "body_parent_f")

    solver = SolverICF(model)
    settled = _settle(solver, model, state_in, state_out, steps=2000, dt=1.0 / 500.0)

    upper_weight = float(model.body_mass.numpy()[1]) * GRAVITY
    assert settled.body_parent_f.numpy().shape[0] == 6
    parent_f = settled.body_parent_f.numpy()
    assert np.abs(parent_f).max() < 1.0e-3 * upper_weight, (parent_f, upper_weight)


def test_a_state_without_the_attributes_still_steps(device):
    """The default state carries neither attribute, and stepping it is a no-op
    for this path — nothing here may assume the arrays exist."""
    model = fixtures.parent_force_two_link(device=device)
    state_in, state_out = model.state(), model.state()
    assert state_out.body_parent_f is None and state_out.body_qdd is None
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    solver = SolverICF(model)
    solver.step(state_in, state_out, None, None, DT)

    assert np.isfinite(state_out.joint_q.numpy()).all()


def test_graph_capture_matches_eager(device):
    """The reaction pass records into a CUDA graph and replays identically.

    It is inside the graph every example captures, so a launch that only worked
    eagerly would be silently wrong under every runner.
    """
    if not device.is_cuda:
        pytest.skip("CUDA graph test requires a CUDA device.")

    def run(graph_capture: bool):
        model = fixtures.parent_force_two_link(device=device)
        state_in, state_out = _states(model, "body_parent_f", "body_qdd")
        state_in.body_f.assign(np.array([[0.0] * 6, [0.0, 7.0, 0.0, 0.0, 0.0, 0.0]],
                                        dtype=np.float32).flatten())
        solver = SolverICF(model)
        if not graph_capture:
            for _ in range(8):
                solver.step(state_in, state_out, None, None, DT)
                state_in.assign(state_out)
        else:
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state_in, state_out, None, None, DT)
                state_in.assign(state_out)
            solver.reset_runtime_state()
            for _ in range(8):
                wp.capture_launch(capture.graph)
        return (
            state_out.body_parent_f.numpy().copy(),
            state_out.body_qdd.numpy().copy(),
        )

    parent_f_eager, body_qdd_eager = run(False)
    parent_f_graph, body_qdd_graph = run(True)

    np.testing.assert_allclose(parent_f_graph, parent_f_eager, rtol=0, atol=1e-4)
    np.testing.assert_allclose(body_qdd_graph, body_qdd_eager, rtol=0, atol=1e-4)
