"""Per-body gravity scale in the free-motion dynamics.

The scale multiplies the body's weight before it enters the inverse dynamics, so a free body's
coordinate acceleration must be `scale * g`: zero when the body is fully compensated, `g` at
the default, and linear in between. A released pendulum is the articulated check: fully
compensated it must not swing.
"""

from __future__ import annotations

import fixtures
import newton
import numpy as np
import pytest

from icf_warp import SolverICF


def _states(model, *attributes):
    model.request_state_attributes(*attributes)
    return model.state(), model.state()


@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0])
def test_free_body_acceleration_is_the_scaled_gravity(device, scale):
    scene = fixtures.free_cube(device=device, num_worlds=1)
    model = scene.newton_model
    state_in, state_out = _states(model, "body_qdd")
    solver = SolverICF(model)
    solver.free_motion.set_body_gravity_scale(np.full(int(model.body_count), scale, dtype=np.float32))
    solver.step(state_in, state_out, None, None, 1.0e-3)
    body_qdd = state_out.body_qdd.numpy()[0]
    gravity = model.gravity.numpy()[0]
    np.testing.assert_allclose(body_qdd[:3], scale * gravity, atol=1e-4 * float(np.linalg.norm(gravity)))
    np.testing.assert_allclose(body_qdd[3:6], np.zeros(3), atol=1e-4)


def test_default_scale_is_full_gravity(device):
    scene = fixtures.free_cube(device=device, num_worlds=1)
    model = scene.newton_model
    solver = SolverICF(model)
    np.testing.assert_array_equal(solver.free_motion.body_gravity_scale.numpy(), np.ones(int(model.body_count)))


def test_scale_rejects_the_wrong_length(device):
    scene = fixtures.free_cube(device=device, num_worlds=1)
    solver = SolverICF(scene.newton_model)
    with pytest.raises(ValueError):
        solver.free_motion.set_body_gravity_scale(np.ones(int(scene.newton_model.body_count) + 1))


def test_compensated_pendulum_does_not_swing(device):
    """A pendulum held by its PD at the released angle feels no drive torque at the release
    instant, so its joint acceleration is the gravity term alone: nonzero at full gravity, zero
    when fully compensated, and linear in the scale in between."""
    scene = fixtures.pendulum_pd(device=device, num_worlds=1)
    model = scene.newton_model
    joint_q = scene.newton_state.joint_q.numpy().copy()
    joint_q[0] += 0.7
    control = scene.newton_control
    target = control.joint_target_q.numpy().copy()
    target[:] = joint_q[: target.shape[0]]
    control.joint_target_q.assign(target)
    accel = {}
    for scale in (1.0, 0.5, 0.0):
        state_in, state_out = model.state(), model.state()
        state_in.joint_q.assign(joint_q)
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        solver = SolverICF(model)
        solver.free_motion.set_body_gravity_scale(np.full(int(model.body_count), scale, dtype=np.float32))
        dt = 1.0e-3
        solver.step(state_in, state_out, control, None, dt)
        accel[scale] = float(state_out.joint_qd.numpy()[0]) / dt
    assert abs(accel[1.0]) > 1.0, f"the uncompensated pendulum did not accelerate: {accel[1.0]}"
    assert abs(accel[0.0]) < 1e-2 * abs(accel[1.0]), f"the compensated pendulum accelerated: {accel}"
    np.testing.assert_allclose(accel[0.5], 0.5 * accel[1.0], rtol=1e-2)
