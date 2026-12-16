"""Patch construction: grouping contacts into patches and filling their data.

Uses the `free_cube` scene (one floating cube + ground plane per env, replicated
across 2 envs) with synthetic contact buffers, so every expected value is known
in closed form.

The second half covers the candidate-pair table. That table decides the patch
slot count P, which sizes `J_pack`/`GJ_pack`, the patch pools, the Hessian
contraction and every patch kernel's launch dimension, so it must reflect
Newton's collision filtering. It reads `shape_collision_group` and the
filter pairs straight off the `newton.Model`, so these tests drive it with a
finalized Newton model.
"""

from __future__ import annotations

from dataclasses import replace

import fixtures
import newton
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams, SolverICF
from icf_warp.model_types import shape_collision_filter_pairs
from icf_warp.patches import IcfContactPatches, _normalize_filter_pairs

NUM_ENVS = 2
MAX_CONTACT = 8
DT = 0.005

CUBE_HALF = 0.02
CUBE_Z = 0.019  # 1 mm penetration of the bottom face.
CUBE_XY = (0.35, 0.0)


@pytest.fixture(scope="module")
def scene(device):
    loaded = fixtures.free_cube(
        device=device,
        rigid_contact_max=MAX_CONTACT * NUM_ENVS,
        num_worlds=NUM_ENVS,
    )
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control

    # Each cube 1 mm penetrated with a known velocity (Newton's order for a free
    # joint: [v_com(3); w(3)], both in the joint parent-anchor basis).
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        joint_q[env * 7 : env * 7 + 7] = [*CUBE_XY, CUBE_Z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 6 : env * 6 + 6] = [0.4, -0.2, 0.1, 0.05, -0.03, -0.2]
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)

    return loaded, model, state, control, device


def _corner_entries(ground_shape, cube_shape, envs):
    """4 bottom-face corner contacts per env, ground as shape0."""
    entries = []
    for env in envs:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                local = (sx * CUBE_HALF, sy * CUBE_HALF, -CUBE_HALF)
                world_xy = (CUBE_XY[0] + local[0], CUBE_XY[1] + local[1], 0.0)
                entries.append(
                    (ground_shape, cube_shape[env], world_xy, local, (0.0, 0.0, 1.0))
                )
    return entries


def _build(model, max_rigid_contact=MAX_CONTACT):
    return IcfContactPatches(
        model, params=replace(IcfParams(), max_rigid_contact=max_rigid_contact)
    )


@pytest.fixture(scope="module")
def patches_and_result(scene):
    _loaded, model, state, control, device = scene
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, range(NUM_ENVS))
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result = patches.compute(state, contacts, control=control, dt=fixtures.dt_world(model, DT))
    wp.synchronize_device(device)
    return patches, result


# --- grouping ---------------------------------------------------------------


def test_patch_table_topology(scene):
    _, model, *_ = scene
    patches = _build(model)
    # One body per env, one ground: exactly one candidate patch (cube, world).
    assert patches.num_patches == 1
    assert patches.patch_body_b_local.numpy()[0] == 0
    assert patches.patch_body_a_local.numpy()[0] == -1
    assert patches.body_is_floating.numpy().tolist() == [1] * NUM_ENVS


def test_contacts_group_into_one_patch_per_env(patches_and_result):
    patches, result = patches_and_result
    # All four corner contacts of an env land in that env's single patch.
    assert result.env_pair_total.numpy().tolist() == [4, 4]
    assert result.patch_pair_count_eff.numpy().reshape(-1).tolist() == [4, 4]
    assert result.patch_pair_start.numpy().reshape(-1).tolist() == [0, 0]
    assert result.pair_patch.numpy()[:, :4].tolist() == [[0] * 4, [0] * 4]
    # A floating body's COM-referenced Jacobian is the identity by
    # construction: Newton's free-joint dofs *are* the COM twist.
    # J is read in place out of free motion's packed array: body b's 6 rows
    # start at body_src_row_start[b] and its columns are body_col_stride[b]
    # apart, the articulation block being column major.
    J = result.body_jacobian.numpy()
    start = result.body_src_row_start.numpy()
    cols = result.body_cols.numpy()
    stride = result.body_col_stride.numpy()
    for body in range(patches.body_count):
        s, c, st = start[body], cols[body], stride[body]
        block = np.stack([J[s + k * st : s + k * st + 6] for k in range(c)], axis=1)
        np.testing.assert_allclose(block, np.eye(6), atol=1e-14)


def test_env_isolation(scene):
    """Contacts reported for one env must not leak into another."""
    _loaded, model, state, control, device = scene
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, [1])  # env 1 only
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result = patches.compute(state, contacts, control=control, dt=fixtures.dt_world(model, DT))
    wp.synchronize_device(device)
    assert result.env_pair_total.numpy().tolist() == [0, 4]


def test_truncation_clamps_counts(scene):
    """Contacts past the per-env capacity are dropped, consistently everywhere."""
    _loaded, model, state, control, device = scene
    small_cap = 3
    patches = _build(model, max_rigid_contact=small_cap)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, [0])  # 4 contacts, env 0
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result = patches.compute(state, contacts, control=control, dt=fixtures.dt_world(model, DT))
    wp.synchronize_device(device)
    assert result.env_pair_total.numpy().tolist() == [small_cap, 0]
    assert result.patch_pair_count_eff.numpy().reshape(-1).tolist() == [small_cap, 0]


# --- pair data --------------------------------------------------------------


def test_pair_geometry_and_materials(scene, patches_and_result):
    _, model, *_ = scene
    patches, result = patches_and_result
    ground_shape, cube_shapes = fixtures.find_shapes(model)

    k = patches.params.contact_stiffness
    mu_arr = patches.contact_shape_mu.numpy()
    mu0, mu1 = mu_arr[ground_shape], mu_arr[cube_shapes[0]]

    # Signed distance phi0 = -1 mm, and elastic force fe0 = -k*phi0.
    phi0 = result.pair_phi0.numpy()[:, :4]
    np.testing.assert_allclose(phi0, -0.001, atol=1e-8)
    np.testing.assert_allclose(result.pair_fe0.numpy()[:, :4], -k * phi0, rtol=1e-12)

    # Stiffness and dissipation are global solver parameters, not per-shape
    # materials; friction is per-shape and combined between the two shapes.
    np.testing.assert_allclose(result.pair_stiffness.numpy()[:, :4], k, rtol=1e-12)
    np.testing.assert_allclose(
        result.pair_dissipation.numpy()[:, :4],
        patches.params.contact_hc_dissipation,
        rtol=1e-12,
    )
    mu = result.pair_mu.numpy()[:, :4]
    assert np.all(mu >= min(mu0, mu1) - 1e-12)
    assert np.all(mu <= max(mu0, mu1) + 1e-12)

    # Normal points from A (ground) into B (cube): +z.
    np.testing.assert_allclose(
        result.pair_nhat_AB_W.numpy()[:, :4], [[[0.0, 0.0, 1.0]] * 4] * 2, atol=1e-12
    )

    # p_BcmC_W: contact point relative to the cube's COM, in W. The contact
    # point is the midpoint of the two witnesses (z = 0 and z = -0.001).
    # Slot order within a patch is atomic-nondeterministic, so compare sorted.
    expected = np.array(
        sorted(
            (sx * CUBE_HALF, sy * CUBE_HALF, 0.5 * (-0.001) - CUBE_Z)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        )
    )
    p_BC = result.pair_p_BcmC_W.numpy()
    for env in range(NUM_ENVS):
        np.testing.assert_allclose(
            np.array(sorted(map(tuple, p_BC[env, :4]))), expected, atol=2e-7
        )

    # Rt = sigma * w with w the patch's RMS Delassus; for a single free cube
    # that is 2.65/m (1 translational + 2 rotational directions, unit cube).
    masses = patches.free_motion.model.body_mass.numpy()
    for env in range(NUM_ENVS):
        assert result.patch_Rt.numpy()[env, 0] == pytest.approx(
            patches.params.contact_sigma * 2.65 / masses[env], rel=1e-6
        )


def _mu_net_at_slip(device, model, state, control, vt, ratio):
    """`pair_mu_net` for a cube sliding at `vt` m/s, at a dynamic/static ratio."""
    patches = IcfContactPatches(
        model,
        params=replace(
            IcfParams(), max_rigid_contact=MAX_CONTACT, contact_mu_dynamic_ratio=ratio
        ),
    )
    qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        qd[env * 6 : env * 6 + 6] = [vt, 0.0, 0.0, 0.0, 0.0, 0.0]
    state.joint_qd.assign(qd)

    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, range(NUM_ENVS))
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result = patches.compute(state, contacts, control=control, dt=fixtures.dt_world(model, DT))
    wp.synchronize_device(device)
    return result.pair_mu.numpy()[:, :4], result.pair_mu_net.numpy()[:, :4]


def test_stribeck_interpolates_static_to_dynamic(device):
    """Newton authors one `mu`; it is the static one, and `contact_mu_dynamic_ratio`
    scales it into the dynamic one.

    The interpolation runs on the *lagged* tangential speed, so `mu_net` is a
    per-step constant and the step objective stays convex. It is exact at both
    ends: `mu_net = mu` at zero slip, and `ratio*mu` well past the transition,
    which sits at 10x the stiction tolerance.
    """
    loaded = fixtures.free_cube(
        device=device, rigid_contact_max=MAX_CONTACT * NUM_ENVS, num_worlds=NUM_ENVS
    )
    model, state, control = loaded.newton_model, loaded.newton_state, loaded.newton_control
    joint_q = state.joint_q.numpy()
    for env in range(NUM_ENVS):
        joint_q[env * 7 : env * 7 + 7] = [*CUBE_XY, CUBE_Z, 0.0, 0.0, 0.0, 1.0]
    state.joint_q.assign(joint_q)

    vs = IcfParams().contact_stiction_tolerance
    ratio = 1.0 / 3.0

    mu, stuck = _mu_net_at_slip(device, model, state, control, 0.0, ratio)
    np.testing.assert_allclose(stuck, mu, rtol=1e-6)

    _, knee = _mu_net_at_slip(device, model, state, control, 10.0 * vs, ratio)
    np.testing.assert_allclose(knee, 0.5 * (1.0 + ratio) * mu, rtol=1e-6)

    _, sliding = _mu_net_at_slip(device, model, state, control, 1000.0 * vs, ratio)
    np.testing.assert_allclose(sliding, ratio * mu, rtol=1e-2)
    assert np.all(stuck > knee) and np.all(knee > sliding)

    # A ratio of 1 is a single Coulomb coefficient: the interpolation vanishes.
    for vt in (0.0, 10.0 * vs, 1000.0 * vs):
        mu, mu_net = _mu_net_at_slip(device, model, state, control, vt, 1.0)
        np.testing.assert_allclose(mu_net, mu, rtol=1e-12)

    # Dynamic friction above static is not a Stribeck curve, and a silently
    # inverted slope is exactly the mistake worth catching at construction.
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="contact_mu_dynamic_ratio"):
            replace(IcfParams(), contact_mu_dynamic_ratio=bad)


def test_hydroelastic_uses_tangent_stiffness(scene):
    """Newton writes a secant stiffness; ICF's compliant model needs the tangent.

    For the linear pressure law p = g*depth over an area Ae, Newton's SDF
    pipeline reports s = Ae*p/(2*depth) = Ae*g/2. ICF needs k = Ae*g = 2*s, and
    then fe0 = k*depth = Ae*p is the full standing force. Halving either makes
    hydroelastic bodies gain energy and hop instead of settling.
    """
    _loaded, model, state, control, device = scene
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, range(NUM_ENVS))

    area, pressure, depth = 0.01, 1000.0, 0.001  # consistent with CUBE_Z
    g = pressure / depth
    secant = area * pressure / (2.0 * depth)
    contacts = fixtures.make_contacts(
        device, MAX_CONTACT * NUM_ENVS, entries, stiffness=secant
    )
    result = patches.compute(state, contacts, control=control, dt=fixtures.dt_world(model, DT))
    wp.synchronize_device(device)

    np.testing.assert_allclose(result.pair_phi0.numpy()[:, :4], -depth, atol=1e-8)
    np.testing.assert_allclose(result.pair_stiffness.numpy()[:, :4], area * g, rtol=1e-6)
    np.testing.assert_allclose(result.pair_fe0.numpy()[:, :4], area * pressure, rtol=1e-5)


def test_fe0_is_signed_for_separated_contacts(scene):
    """fe0 = -k*phi0 keeps its sign when the surfaces are apart.

    Newton reports contacts inside a margin band whose surfaces are still
    separated (phi0 > 0). ICF's normal law clamps the elastic *impulse* as
    `(fe0 - dt*k*vn)_+`, so a contact whose gap is closing this step still acts;
    clamping fe0 itself would instead apply spurious repulsion. The friction
    normal force is separately clamped, and must be zero there.
    """
    _loaded, model, state, control, device = scene
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    cube_shape = cube_shapes[0]  # env 0 (one body per env)

    # Ground witness at world z = 0, cube witness in the cube's local frame
    # (identity rotation at rest), so phi0 = CUBE_Z + local_z with a +z normal.
    pen_local_z = -CUBE_HALF          # phi0 = -0.001 (penetrating)
    sep_local_z = -CUBE_HALF + 0.003  # phi0 = +0.002 (separated)
    entries = [
        (ground_shape, cube_shape,
         (CUBE_XY[0] - CUBE_HALF, CUBE_XY[1] - CUBE_HALF, 0.0),
         (-CUBE_HALF, -CUBE_HALF, pen_local_z), (0.0, 0.0, 1.0)),
        (ground_shape, cube_shape,
         (CUBE_XY[0] + CUBE_HALF, CUBE_XY[1] + CUBE_HALF, 0.0),
         (CUBE_HALF, CUBE_HALF, sep_local_z), (0.0, 0.0, 1.0)),
    ]
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result = patches.compute(state, contacts, control=control, dt=fixtures.dt_world(model, DT))
    wp.synchronize_device(device)

    assert int(result.env_pair_total.numpy()[0]) == 2
    phi0 = result.pair_phi0.numpy()[0, :2]
    fe0 = result.pair_fe0.numpy()[0, :2]
    fn0 = result.pair_fn0.numpy()[0, :2]

    np.testing.assert_allclose(np.sort(phi0), [-0.001, 0.002], atol=1e-6)
    np.testing.assert_allclose(fe0, -patches.params.contact_stiffness * phi0, rtol=1e-9)

    sep = phi0 > 0.0
    assert int(sep.sum()) == 1
    assert fe0[sep][0] < 0.0    # separated: signed (negative) elastic force
    assert fn0[sep][0] == 0.0   # separated: friction normal force clamped to 0
    assert fe0[~sep][0] > 0.0   # penetrating: positive elastic force


# --- collision filtering ----------------------------------------------------


def test_normalize_filter_pairs():
    """Every form Newton hands filter pairs over in maps to one symmetric set."""
    expected = {(1, 2), (2, 1), (3, 4), (4, 3)}
    assert _normalize_filter_pairs(np.array([[1, 2], [3, 4]], dtype=np.int32)) == expected
    assert _normalize_filter_pairs([(1, 2), (3, 4)]) == expected
    assert _normalize_filter_pairs({(1, 2), (3, 4)}) == expected
    assert _normalize_filter_pairs(None) == set()
    assert _normalize_filter_pairs(np.empty((0, 2), dtype=np.int32)) == set()
    # Newton stores one ordering only; membership must work both ways.
    both = _normalize_filter_pairs(np.array([[7, 3]], dtype=np.int32))
    assert (7, 3) in both and (3, 7) in both


def test_filter_pair_accessor_matches_newton(device):
    """`shape_collision_filter_pairs` must find the pairs the patch table needs.

    Newton exposes them through `shape_collision_filter_pairs_array()` and
    through a deprecated set-like attribute; the helper has to prefer the
    accessor, because reading the wrong one (or neither) silently falls back to
    "every shape pair is a candidate" and inflates the patch-slot count.
    """
    scene = fixtures.two_cubes(device=device, num_worlds=1, rigid_contact_max=16)
    model = scene.newton_model

    assert model.shape_collision_group is not None, "fixture carries no collision groups"
    assert _normalize_filter_pairs(
        shape_collision_filter_pairs(model)
    ) == _normalize_filter_pairs(model.shape_collision_filter_pairs_array())


def test_filtering_shrinks_the_patch_table(device):
    """Filtered pairs get no slot, and the saving reaches the solve buffers."""
    from icf_warp.solve import IcfContactSolve

    n = 5
    filtered = _build(fixtures.revolute_chain(n, filter_self=True, device=device), 64)
    unfiltered = _build(fixtures.revolute_chain(n, filter_self=False, device=device), 64)

    # Newton already filters joint-adjacent link pairs, so the unfiltered chain
    # starts with (n-1) of the C(n,2) self-pairs gone; the explicit filters
    # remove the rest. Ground contributes one candidate pair per link in both.
    self_pairs = n * (n - 1) // 2 - (n - 1)
    assert filtered.num_pairs == n, "only link-vs-ground pairs should survive"
    assert unfiltered.num_pairs == n + self_pairs

    # The per-patch pools are [E, P]: P must follow, and so must the memory the
    # solve reports for them.
    params = replace(IcfParams(), max_rigid_contact=64)
    small = IcfContactSolve(filtered, params=params)
    big = IcfContactSolve(unfiltered, params=params)
    assert small.pool["G_ww"].shape[1] == filtered.num_patches
    assert big.pool["G_ww"].shape[1] == unfiltered.num_patches
    assert filtered.num_patches < unfiltered.num_patches
    assert (
        small.report_buffer_bytes()["patch_pools"]
        < big.report_buffer_bytes()["patch_pools"]
    )


def test_no_reported_contact_is_dropped(device):
    """Every contact the pipeline reports must land in a patch slot.

    A body pair excluded from the table gets no slot, so a contact on it would
    be silently discarded and its constraint would vanish. Run a filtered scene
    through the real collision pipeline and account for every contact.
    """
    max_contact = 64
    model = fixtures.revolute_chain(5, filter_self=True, device=device)
    state = model.state()
    control = model.control()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=max_contact)
    contacts = pipeline.contacts()
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=max_contact))

    s0, s1 = state, model.state()
    saw_contact = False
    for _ in range(120):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 0.005)
        s0, s1 = s1, s0
        wp.synchronize_device(device)
        reported = int(contacts.rigid_contact_count.numpy()[0])
        placed = int(solver.last_patch_result.env_pair_total.numpy().sum())
        assert placed == reported, f"{reported - placed} contact(s) fell outside the patch table"
        saw_contact = saw_contact or reported > 0
    assert saw_contact, "scene never produced contact; the test proved nothing"


def test_contact_scan_is_bounded_by_newtons_arrays(device):
    """The contact scan is bounded by Newton's arrays, not by `max_rigid_contact`.

    Newton's `CollisionPipeline(rigid_contact_max=N)` allocates N contact slots
    *in total*, while `IcfParams.max_rigid_contact` is a *per-world* budget, so
    `max_rigid_contact * num_worlds` routinely exceeds the length of the arrays
    Newton hands over. Newton also leaves `rigid_contact_count` counting past its
    own capacity on purpose, so the count alone does not bound the scan either.

    Scanning our budget instead of the real array length reads off the end of
    every `rigid_contact_*` array; the garbage shape index that comes back is
    then used to index `shape_body`, which is what actually faults the step with
    a CUDA illegal memory access. That fault is memory-dependent and so cannot
    be provoked reliably -- this pins the bound itself, which is deterministic.
    """
    num_worlds = 2
    pipeline_capacity = 32
    per_world_budget = 64  # * num_worlds = 128, four times the pipeline's arrays

    scene = fixtures.branching_tree(
        depth=3, branch=4, num_worlds=num_worlds, device=device,
        rigid_contact_max=pipeline_capacity,
    )
    model = scene.newton_model
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=pipeline_capacity)
    contacts = pipeline.contacts()
    assert len(contacts.rigid_contact_shape0) == pipeline_capacity
    assert per_world_budget * num_worlds > pipeline_capacity, "budget must exceed the arrays"

    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=per_world_budget))
    s0, s1 = scene.newton_state, model.state()
    s0.clear_forces()
    pipeline.collide(s0, contacts)
    wp.synchronize_device(device)

    reported = int(contacts.rigid_contact_count.numpy()[0])
    assert reported > pipeline_capacity, (
        "scene did not overflow the pipeline; the test proved nothing"
    )

    solver.step(s0, s1, scene.newton_control, contacts, DT)
    wp.synchronize_device(device)

    scanned = solver.contact_patches._last_scatter_dim
    assert scanned <= pipeline_capacity, (
        f"scanned {scanned} slots of a {pipeline_capacity}-element contact array"
    )
    # Truncated, not corrupted.
    placed = int(solver.last_patch_result.env_pair_total.numpy().sum())
    assert 0 < placed <= pipeline_capacity
    assert np.all(np.isfinite(s1.body_qd.numpy()))


def test_contact_scan_uses_the_full_icf_budget_when_arrays_allow(device):
    """The array-length bound must not shrink the scan when Newton's arrays are
    large enough; `max_rigid_contact * num_worlds` still governs there."""
    num_worlds = 2
    per_world_budget = 16
    pipeline_capacity = 512  # far above the ICF budget

    scene = fixtures.branching_tree(
        depth=2, branch=2, num_worlds=num_worlds, device=device,
        rigid_contact_max=pipeline_capacity,
    )
    model = scene.newton_model
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=pipeline_capacity)
    contacts = pipeline.contacts()
    solver = SolverICF(model, params=replace(IcfParams(), max_rigid_contact=per_world_budget))

    s0, s1 = scene.newton_state, model.state()
    s0.clear_forces()
    pipeline.collide(s0, contacts)
    solver.step(s0, s1, scene.newton_control, contacts, DT)
    wp.synchronize_device(device)

    assert solver.contact_patches._last_scatter_dim == per_world_budget * num_worlds
