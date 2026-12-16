"""Mixed completion across the active-mask, exhaustion and compact paths."""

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
