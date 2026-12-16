"""Adaptive march work reuse and mixed completion."""

import fixtures
import numpy as np
import pytest

from icf_warp import IcfAdaptiveParams, SolverICFAdaptive


@pytest.mark.parametrize("compact", ["0", "1"])
def test_mixed_boundary_gate(device, monkeypatch, compact):
    monkeypatch.setenv("ICF_MARCH_COMPACT", compact)
    monkeypatch.setenv("ICF_MARCH_COMPACT_WIDTH", "2")
    scene = fixtures.pendulum_pd(num_worlds=8, device=device)
    dt = 1.0 / 128
    solver = SolverICFAdaptive(
        scene.newton_model, adaptive=IcfAdaptiveParams(dt_inner_init=dt, tol=1.0, max_substeps=2)
    )
    # At rest six worlds finish immediately, one in two steps. The last
    # cannot reach the boundary even at the controller's max growth rate.
    solver._ideal_dt.assign(np.array([dt] * 6 + [dt / 2, dt / 16], dtype=np.float32))
    solver._fail.fill_(1)
    state = scene.newton_state
    solver.step(state, state, scene.newton_control, None, dt)
    summary = solver.status_summary()
    assert summary["boundaries"] == 1
    assert summary["march_iterations"] == 2
    assert summary["solve_failures"] == 0
    assert summary["rejected_total"] == 0
    np.testing.assert_array_equal(solver.accepted_count.numpy(), [1] * 6 + [2, 2])
    np.testing.assert_array_equal(solver.diverged.numpy(), [False] * 7 + [True])
    np.testing.assert_array_equal(solver._sim_time.numpy(), solver._next_time.numpy())
    if compact == "1":
        assert solver._wide_iters.numpy()[0] == solver._narrow_iters.numpy()[0] == 1


def test_march_reuses_kinematics(device, monkeypatch):
    """A moving, driven joint must give the same readout as fresh FK at every solve."""
    scene = fixtures.pendulum_pd(num_worlds=2, device=device)
    model = scene.newton_model
    dt = 1.0 / 128
    params = IcfAdaptiveParams(dt_inner_init=dt / 2, dt_inner_max=dt / 2, tol=1.0)
    reference = SolverICFAdaptive(model, adaptive=params)
    reference._reuse_march_fk = False
    reference._st_cur, reference._st_half = model.state(), model.state()
    solver = SolverICFAdaptive(model, adaptive=params)

    def redundant_fk():
        pytest.fail("Free motion repeated the FK already run for the geometry query")

    monkeypatch.setattr(solver.free_motion, "_launch_rigid_id", redundant_fk)
    scene.newton_control.joint_f.fill_(0.25)
    states = [model.state(), model.state()]
    for engine, state in zip((reference, solver), states, strict=True):
        state.joint_q.assign(np.array([0.5, -0.8], dtype=np.float32))
        state.joint_qd.fill_(0.3)
        engine.step(state, state, scene.newton_control, None, dt)
    assert solver.status_summary()["march_iterations"] >= 2
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        np.testing.assert_array_equal(getattr(states[0], name).numpy(), getattr(states[1], name).numpy())
    for name in ("body_q", "body_v_s", "joint_tau", "free_motion_joint_r"):
        np.testing.assert_array_equal(
            getattr(reference.free_motion, name).numpy(), getattr(solver.free_motion, name).numpy()
        )
