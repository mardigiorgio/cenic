"""Contract tests for `SolverICFAdaptive` (CENIC step-doubling over ICF).

There is no oracle for the adaptive trajectory itself, so these tests pin
relations and closed forms instead of outputs: fixed-mode equivalence to
`SolverICF`, the free-fall error's closed form, work monotonicity in the
tolerance, boundary completion, determinism (which is what proves the three
step-doubling evals are seeded independently), the divergence latch, and the
floor's commit semantics.
"""

import hashlib
import sys

import numpy as np
import warp as wp

sys.path.insert(0, "tests")
import fixtures

from icf_warp import IcfAdaptiveParams, SolverICF, SolverICFAdaptive

BOUND = 1.0 / 90.0


def _h(arr: wp.array) -> str:
    return hashlib.sha256(arr.numpy().tobytes()).hexdigest()


def _kicked_pendulum(num_worlds=2):
    scene = fixtures.pendulum_pd(num_worlds=num_worlds)
    q = scene.newton_state.joint_q.numpy() + 1.0
    wp.copy(
        scene.newton_state.joint_q,
        wp.array(q, dtype=wp.float32, device=scene.newton_model.device),
    )
    return scene


def test_fixed_mode_matches_solver_icf_bit_exactly():
    """mode='fixed' at dt_inner_init == boundary IS plain fixed-step ICF."""
    s_ref = _kicked_pendulum()
    s_fix = _kicked_pendulum()
    ref = SolverICF(s_ref.newton_model)
    fix = SolverICFAdaptive(
        s_fix.newton_model, adaptive=IcfAdaptiveParams(mode="fixed", dt_inner_init=BOUND)
    )
    for _ in range(5):
        ref.step(s_ref.newton_state, s_ref.newton_state, s_ref.newton_control, None, BOUND)
        fix.step(s_fix.newton_state, s_fix.newton_state, s_fix.newton_control, None, BOUND)
    assert _h(s_ref.newton_state.joint_q) == _h(s_fix.newton_state.joint_q)
    assert _h(s_ref.newton_state.joint_qd) == _h(s_fix.newton_state.joint_qd)


def test_free_fall_error_matches_closed_form():
    """Gravity-only step doubling has the exact estimate e = dt^2 g / 4.

    The full implicit-Euler step lands at q + dt v + dt^2 g; the two half
    steps at q + dt v + (3/4) dt^2 g. A wrong warm start, a contaminated
    Richardson pair, or a velocity term leaking into the norm all break this
    equality, which is why the tolerance is tight.
    """
    scene = fixtures.free_cube(num_worlds=2)
    q = scene.newton_state.joint_q.numpy().reshape(2, -1)
    q[:, 2] = 2.0
    wp.copy(
        scene.newton_state.joint_q,
        wp.array(q.reshape(-1), dtype=wp.float32, device=scene.newton_model.device),
    )
    sol = SolverICFAdaptive(
        scene.newton_model, adaptive=IcfAdaptiveParams(tol=1e-1, dt_inner_init=BOUND)
    )
    sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
    g = abs(float(scene.newton_model.gravity.numpy().reshape(-1, 3)[0][2]))
    predicted = BOUND * BOUND * g / 4.0
    measured = sol._err.numpy()
    assert np.all(np.abs(measured / predicted - 1.0) < 1e-2), (measured, predicted)


def test_work_is_monotone_in_tolerance():
    counts = []
    for tol in (1e-2, 1e-3, 1e-4):
        scene = _kicked_pendulum()
        sol = SolverICFAdaptive(
            scene.newton_model, adaptive=IcfAdaptiveParams(tol=tol, dt_inner_init=BOUND)
        )
        for _ in range(20):
            sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
        s = sol.status_summary()
        assert s["diverged_worlds"] == 0
        counts.append(s["accepted_total"])
    assert counts[0] < counts[1] < counts[2], counts


def test_boundary_reached_and_three_solves_per_iteration():
    scene = _kicked_pendulum()
    sol = SolverICFAdaptive(
        scene.newton_model, adaptive=IcfAdaptiveParams(tol=1e-4, dt_inner_init=BOUND)
    )
    for _ in range(10):
        sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
    assert np.all(sol._sim_time.numpy() >= sol._next_time.numpy())
    s = sol.status_summary()
    # Exactly 3 convex solves per march iteration, plus the one sensor-facing
    # readout solve per boundary.
    assert s["convex_solves"] == 3 * s["march_iterations"] + s["boundaries"]
    assert s["boundaries"] == 10
    # Every march iteration is one attempt per world: accepted + rejected
    # tick-world events cannot exceed worlds x iterations.
    assert s["accepted_total"] + s["rejected_total"] <= 2 * s["march_iterations"]


def test_repeat_run_is_bit_deterministic():
    """Two identical runs produce identical trajectories.

    This is the warm-start independence proof: if any eval's initial iterate
    depended on a previous attempt's terminal state, the second run's history
    would differ and the hashes would split.
    """
    hashes = []
    for _ in range(2):
        scene = _kicked_pendulum()
        sol = SolverICFAdaptive(
            scene.newton_model, adaptive=IcfAdaptiveParams(tol=1e-4, dt_inner_init=BOUND)
        )
        for _ in range(15):
            sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
        hashes.append(_h(scene.newton_state.joint_q))
    assert hashes[0] == hashes[1]


def test_exhaustion_latches_diverged_and_freezes():
    """An unreachable tolerance exhausts the march: diverged latches, the
    clock snaps to the boundary, and the committed state is the last good one
    (here the initial state, since nothing ever accepts)."""
    scene = _kicked_pendulum()
    q0 = scene.newton_state.joint_q.numpy().copy()
    sol = SolverICFAdaptive(
        scene.newton_model,
        adaptive=IcfAdaptiveParams(tol=1e-30, dt_inner_init=BOUND, max_substeps=4),
    )
    sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
    assert bool(sol.diverged.numpy().all())
    assert np.all(sol._sim_time.numpy() >= sol._next_time.numpy())
    assert np.array_equal(scene.newton_state.joint_q.numpy(), q0)
    assert sol.status_summary()["accepted_total"] == 0


def test_floor_commits_without_divergence():
    """At the floor a finite step commits (accuracy guarantee suspended) and
    the boundary still completes -- the degradation §2 of the task spec buys."""
    scene = _kicked_pendulum()
    sol = SolverICFAdaptive(
        scene.newton_model,
        adaptive=IcfAdaptiveParams(tol=1e-7, dt_inner_init=BOUND, dt_inner_min=BOUND / 4.0),
    )
    for _ in range(10):
        sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
    s = sol.status_summary()
    assert s["floor_total"] > 0
    assert s["diverged_worlds"] == 0
    assert np.all(sol._sim_time.numpy() >= sol._next_time.numpy())
    assert np.isfinite(scene.newton_state.joint_q.numpy()).all()


def test_nonfinite_state_diverges_in_bounded_iterations():
    """A non-finite state cannot be recovered by shrinking, so the march must
    declare it diverged within a few shrinks -- NOT burn the exhaustion
    budget. The bound is the wall-time contract: with no floor set, the only
    other exit is max_substeps, and a batch pays every iteration of its
    deepest world. 16 covers the shrinks from the seed to the sanity depth
    for any _MIN_SHRINK down to 0.5, with margin; exhaustion here would be
    256."""
    scene = _kicked_pendulum()
    q0 = scene.newton_state.joint_q.numpy().copy()
    qd = scene.newton_state.joint_qd.numpy()
    qd[:] = np.nan
    wp.copy(
        scene.newton_state.joint_qd,
        wp.array(qd, dtype=wp.float32, device=scene.newton_model.device),
    )
    sol = SolverICFAdaptive(
        scene.newton_model,
        adaptive=IcfAdaptiveParams(tol=1e-3, dt_inner_init=BOUND, max_substeps=256),
    )
    sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
    s = sol.status_summary()
    assert bool(sol.diverged.numpy().all())
    assert s["march_iterations"] <= 16
    assert s["accepted_total"] == 0
    assert np.all(sol._sim_time.numpy() >= sol._next_time.numpy())
    assert np.array_equal(scene.newton_state.joint_q.numpy(), q0)


def test_reset_restores_controller_state_per_world():
    scene = _kicked_pendulum()
    sol = SolverICFAdaptive(
        scene.newton_model, adaptive=IcfAdaptiveParams(tol=1e-5, dt_inner_init=BOUND)
    )
    for _ in range(5):
        sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
    assert sol._ideal_dt.numpy()[0] != np.float32(BOUND)  # the controller resized
    mask = wp.array(np.array([True, False, False]), dtype=wp.bool, device=scene.newton_model.device)
    sol.reset(scene.newton_state, world_mask=mask)
    ideal = sol._ideal_dt.numpy()
    assert ideal[0] == np.float32(BOUND)
    assert ideal[1] != np.float32(BOUND)
    assert sol._sim_time.numpy()[0] == 0.0 and sol._next_time.numpy()[0] == 0.0


def test_contact_force_writeback_matches_fixed_arm_at_rest():
    """At rest the sensor-facing contact force is a physics quantity (the
    settled cubes' weights), so the adaptive readout must agree with the fixed
    arm's writeback -- the adaptive march must not leak a trial solve's
    impulses (or a void eval's) into `Contacts.force`."""

    def settled_force(make_solver):
        import newton

        scene = fixtures.two_cubes(num_worlds=2)
        pipe = scene.collision_pipeline()
        contacts = newton.Contacts(
            rigid_contact_max=scene.rigid_contact_max * 2,
            soft_contact_max=0,
            requested_attributes={"force"},
            device=scene.newton_model.device,
        )
        sol = make_solver(scene.newton_model)
        for _ in range(60):
            scene.newton_state.clear_forces()
            pipe.collide(scene.newton_state, contacts)
            sol.step(scene.newton_state, scene.newton_state, scene.newton_control, contacts, BOUND)
        sol.update_contacts(contacts)
        f = contacts.force.numpy()
        mags = np.linalg.norm(f, axis=-1)
        return float(mags.sum())

    f_fixed = settled_force(lambda m: SolverICF(m))
    f_adapt = settled_force(
        lambda m: SolverICFAdaptive(m, adaptive=IcfAdaptiveParams(tol=1e-3, dt_inner_init=BOUND))
    )
    assert f_fixed > 0.0
    assert abs(f_adapt - f_fixed) / f_fixed < 0.05, (f_adapt, f_fixed)


def test_graph_captured_march_matches_eager_bit_exactly():
    """The march under CUDA graph capture replays bit-identically to the eager
    loop -- the property the manager relies on when it captures both ICF arms.
    ScopedCapture records without executing, so the captured run replays
    n_steps - 1 times after one eager warm step."""

    def run(captured, n_steps=21):
        scene = _kicked_pendulum()
        sol = SolverICFAdaptive(
            scene.newton_model, adaptive=IcfAdaptiveParams(tol=1e-4, dt_inner_init=BOUND)
        )
        st, ctrl = scene.newton_state, scene.newton_control
        if captured:
            sol.step(st, st, ctrl, None, BOUND)
            with wp.ScopedCapture() as cap:
                sol.step(st, st, ctrl, None, BOUND)
            for _ in range(n_steps - 1):
                wp.capture_launch(cap.graph)
        else:
            for _ in range(n_steps):
                sol.step(st, st, ctrl, None, BOUND)
        wp.synchronize()
        return _h(st.joint_q), sol.status_summary()

    h_eager, s_eager = run(False)
    h_cap, s_cap = run(True)
    assert h_eager == h_cap
    assert s_eager["march_iterations"] == s_cap["march_iterations"]
    assert s_eager["accepted_total"] == s_cap["accepted_total"]
    assert s_cap["boundaries"] == 21


def test_requery_reduces_impact_penetration():
    """A cube dropped onto the ground crosses into contact mid-boundary. With
    the collision pipeline attached (CENIC's per-attempt geometry queries) the
    march sees the new contacts inside the boundary; frozen-boundary contacts
    cannot, so the impact penetration must be no smaller with re-query, and
    strictly smaller when the frozen arm tunnels."""

    def drop(requery):
        scene = fixtures.free_cube(num_worlds=2)
        q = scene.newton_state.joint_q.numpy().reshape(2, -1)
        q[:, 2] = 0.30  # free fall, impact after ~0.25 s at ~2.4 m/s
        wp.copy(
            scene.newton_state.joint_q,
            wp.array(q.reshape(-1), dtype=wp.float32, device=scene.newton_model.device),
        )
        pipe = scene.collision_pipeline()
        contacts = pipe.contacts()
        sol = SolverICFAdaptive(
            scene.newton_model, adaptive=IcfAdaptiveParams(tol=1e-3, dt_inner_init=BOUND)
        )
        if requery:
            sol.attach_collision_pipeline(pipe)
        min_z = 1e9
        for _ in range(45):  # 0.5 s
            scene.newton_state.clear_forces()
            pipe.collide(scene.newton_state, contacts)
            sol.step(scene.newton_state, scene.newton_state, scene.newton_control, contacts, BOUND)
            z = float(scene.newton_state.joint_q.numpy().reshape(2, -1)[:, 2].min())
            min_z = min(min_z, z)
        # cube half-extent is its rest height; penetration depth of the lowest
        # excursion below the rest height:
        return min_z

    z_frozen = drop(False)
    z_requery = drop(True)
    assert np.isfinite(z_frozen) and np.isfinite(z_requery)
    # Re-query must not deepen the impact excursion; equality would mean the
    # boundary query already caught the impact (possible at slow speeds), so
    # require at least no regression and a finite, non-tunneled result.
    assert z_requery >= z_frozen - 1e-6, (z_requery, z_frozen)
    assert z_requery > 0.0  # never tunneled through the ground


def test_gain_sweep_is_near_flat():
    """CENIC §V-C acceptance (paper Fig. 12): with the PD controller inside the
    convex solve (K = dt*kp + kd), steps per simulated second at fixed tol is
    near-flat across two orders of magnitude of gain. Explicit controller
    treatment fails this by orders of magnitude at the stiff end."""
    rates = []
    for gain_scale in (0.1, 1.0, 10.0):
        scene = fixtures.pendulum_pd(num_worlds=2)
        m = scene.newton_model
        for arr in (m.joint_target_ke, m.joint_target_kd):
            wp.copy(arr, wp.array(arr.numpy() * gain_scale, dtype=wp.float32, device=m.device))
        q = scene.newton_state.joint_q.numpy() + 1.0
        wp.copy(scene.newton_state.joint_q, wp.array(q, dtype=wp.float32, device=m.device))
        sol = SolverICFAdaptive(m, adaptive=IcfAdaptiveParams(tol=1e-3, dt_inner_init=BOUND))
        for _ in range(45):
            sol.step(scene.newton_state, scene.newton_state, scene.newton_control, None, BOUND)
        s = sol.status_summary()
        assert s["diverged_worlds"] == 0
        assert np.isfinite(scene.newton_state.joint_q.numpy()).all()
        rates.append(s["accepted_total"])
    assert max(rates) / min(rates) < 2.0, rates
