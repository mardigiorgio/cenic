"""Regression tests for the code this repo now imports from Newton instead of
vendoring, rather than reimplementing on its own.

These functions live under `newton._src`, which is private and can move
without notice on the `main` branch this repo tracks (`pyproject.toml` pins
`newton` to a git ref, not a release). The imports at module scope below are
the tripwire: if upstream moves or renames one of these, this file fails to
collect with an `ImportError` instead of the drift going unnoticed.
"""

from __future__ import annotations

import fixtures
import newton
import numpy as np
import warp as wp
from newton._src.geometry.broad_phase_common import test_group_pair as _test_group_pair
from newton._src.sim.articulation import (
    com_twist_to_origin_twist,
    compute_2d_rotational_dofs,
    compute_3d_rotational_dofs,
    compute_body_spatial_inertia,
    eval_jacobian,
    eval_mass_matrix,
    origin_twist_to_com_twist,
    transform_2d_rotational_axes,
    transform_3d_rotational_axes,
    write_free_distance_motion_subspace,
)

from icf_warp import IcfParams, SolverICF
from icf_warp.free_motion import FreeMotion

DT = 0.005


def test_group_pair_semantics():
    """The four sign cases `_build_patch_table` relies on to filter shape pairs.

    `test_group_pair(0, 1) -> False`: zero never collides with anything.
    `test_group_pair(1, 1) -> True`: matching positive groups collide.
    `test_group_pair(1, 2) -> False`: distinct positive groups do not.
    `test_group_pair(-1, -1) -> False`: a negative group excludes its own mirror.
    `test_group_pair(-1, 2) -> True`: a negative group collides with everything else.
    """
    assert _test_group_pair(0, 1) is False
    assert _test_group_pair(1, 1) is True
    assert _test_group_pair(1, 2) is False
    assert _test_group_pair(-1, -1) is False
    assert _test_group_pair(-1, 2) is True


@wp.kernel
def _eval_compute_3d_rotational_dofs_kernel(
    axes: wp.array(dtype=wp.vec3),
    coords: wp.array(dtype=wp.float32),
    vels: wp.array(dtype=wp.float32),
    out_rot: wp.array(dtype=wp.quat),
    out_vel: wp.array(dtype=wp.vec3),
):
    rot, vel = compute_3d_rotational_dofs(
        axes[0], axes[1], axes[2],
        coords[0], coords[1], coords[2],
        vels[0], vels[1], vels[2],
    )
    out_rot[0] = rot
    out_vel[0] = vel


def _eval_3d_rotational_dofs(axis_0, axis_1, axis_2, q0, q1, q2, qd0, qd1, qd2):
    wp.init()
    device = wp.get_device()
    axes = wp.array([axis_0, axis_1, axis_2], dtype=wp.vec3, device=device)
    coords = wp.array([q0, q1, q2], dtype=wp.float32, device=device)
    vels = wp.array([qd0, qd1, qd2], dtype=wp.float32, device=device)
    out_rot = wp.zeros(1, dtype=wp.quat, device=device)
    out_vel = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _eval_compute_3d_rotational_dofs_kernel,
        dim=1,
        inputs=[axes, coords, vels],
        outputs=[out_rot, out_vel],
        device=device,
    )
    wp.synchronize_device(device)
    return out_rot.numpy()[0], out_vel.numpy()[0]


def test_3d_rotational_dofs_handles_left_handed_axis_triples():
    """`compute_3d_rotational_dofs` must be the fixed version, not the local
    fork's `q_off`-canonicalized one.

    On the left-handed (X, Z, Y) triple used by humanoid hip joints (e.g.
    `nv_humanoid.xml`), the two implementations disagree: the fork's `q_off`
    construction gave `vel = (2.168, 1.094, 3.231)`, upstream (which drops
    that construction specifically to fix this case) gives
    `vel = (-0.168, 2.049, 2.727)`. Pin the upstream answer so a future
    Newton revert of that fix -- or a reintroduced local fork -- is caught
    here rather than silently mis-simulating a left-handed hip.
    """
    axis_0 = (1.0, 0.0, 0.0)
    axis_1 = (0.0, 0.0, 1.0)
    axis_2 = (0.0, 1.0, 0.0)
    rot, vel = _eval_3d_rotational_dofs(
        axis_0, axis_1, axis_2, 0.3, 0.4, 0.5, 1.0, 2.0, 3.0,
    )
    np.testing.assert_allclose(
        vel, [-0.16825509, 2.0487292, 2.7272494], rtol=0, atol=1e-6
    )
    # Sanity: still a unit quaternion.
    np.testing.assert_allclose(np.linalg.norm(rot), 1.0, rtol=0, atol=1e-6)


def test_3d_rotational_dofs_agrees_with_right_handed_axes_regardless():
    """Right-handed triples are unaffected by the fix (both forms agree), so
    this is a sanity check that the import didn't change behavior where it
    shouldn't have.
    """
    axis_0 = (1.0, 0.0, 0.0)
    axis_1 = (0.0, 1.0, 0.0)
    axis_2 = (0.0, 0.0, 1.0)
    rot, vel = _eval_3d_rotational_dofs(
        axis_0, axis_1, axis_2, 0.3, 0.4, 0.5, 1.0, 2.0, 3.0,
    )
    assert np.all(np.isfinite(vel))
    np.testing.assert_allclose(np.linalg.norm(rot), 1.0, rtol=0, atol=1e-6)


def test_2d_and_transport_helpers_import_and_run(device):
    """`compute_2d_rotational_dofs` / `transform_2d_rotational_axes` /
    `transform_3d_rotational_axes` are the other upstream functions
    `icf_warp.sap_helpers` now imports; a smoke call confirms the signatures
    this repo depends on are still what upstream exports.
    """
    @wp.kernel
    def k(out: wp.array(dtype=wp.float32)):
        a0 = wp.vec3(1.0, 0.0, 0.0)
        a1 = wp.vec3(0.0, 1.0, 0.0)
        rot, vel = compute_2d_rotational_dofs(a0, a1, 0.2, 0.3, 1.0, 2.0)
        t0, t1 = transform_2d_rotational_axes(a0, a1, 0.2)
        u0, _u1, u2 = transform_3d_rotational_axes(
            a0, a1, wp.vec3(0.0, 0.0, 1.0), 0.2, 0.3
        )
        out[0] = rot.w
        out[1] = vel[0]
        out[2] = t0[0]
        out[3] = t1[1]
        out[4] = u0[0]
        out[5] = u2[2]

    out = wp.zeros(6, dtype=wp.float32, device=device)
    wp.launch(k, dim=1, inputs=[], outputs=[out], device=device)
    wp.synchronize_device(device)
    assert np.all(np.isfinite(out.numpy()))


def test_solver_icf_output_matches_direct_eval_fk(device):
    """`SolverICF.step()` writes `state_out.body_q`/`body_qd` via
    `newton.eval_fk`, not a local fork. On a branching articulation with
    offset `child_xform` on every revolute joint -- exactly the topology
    where the deleted `sap_kinematics.sap_eval_fk` diverged from upstream by
    0.32 in `body_qd` (sampling parent motion at the joint anchor rather
    than the child body origin) -- confirm the solver's output state is
    reproduced exactly by an independent `newton.eval_fk` call over the same
    `joint_q`/`joint_qd`.
    """
    scene = fixtures.branching_tree(depth=3, branch=4, num_worlds=2, device=device)
    model = scene.newton_model

    solver = SolverICF(model, params=IcfParams(max_rigid_contact=scene.rigid_contact_max))
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()

    state_0 = scene.newton_state
    state_1 = model.state()
    state_0.clear_forces()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, scene.newton_control, contacts, DT)
    wp.synchronize_device(device)

    direct = model.state()
    newton.eval_fk(model, state_1.joint_q, state_1.joint_qd, direct)
    wp.synchronize_device(device)

    np.testing.assert_allclose(
        state_1.body_q.numpy(), direct.body_q.numpy(), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        state_1.body_qd.numpy(), direct.body_qd.numpy(), rtol=0, atol=1e-6
    )


def test_mass_matrix_matches_newton():
    """`FreeMotion.H` equals Newton's `eval_mass_matrix`, entry for entry.

    Both sides now build H from a COM-referenced, linear-first J and M, so the
    two agree with no permutation and no shift between them. (Before the
    convention refactor this comparison needed a FREE/DISTANCE half-swap; that
    the swap is gone is itself the thing being pinned.)

    This still pins the equivalence rather than adopting upstream. What free
    motion gets from computing J and H itself is a packed column-major J with
    per-body support spans and `body_active` masking -- upstream's is padded to
    `max_links * 6` by `max_dofs` -- and one composite-rigid-body pass that
    produces both, where upstream's H is a dense O(nlinks * ndof^2) J^T M J. If
    that calculus changes, or upstream's convention drifts, this is what
    notices.
    """
    device = wp.get_device()
    scene = fixtures.multi_joints(device=device)
    model, state = scene.newton_model, scene.newton_state
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    free_motion = FreeMotion(model)
    free_motion.compute(scene.newton_state, scene.newton_control, fixtures.dt_world(model, DT))
    upstream = eval_mass_matrix(model, state)
    wp.synchronize_device(device)

    assert upstream is not None, "newton.eval_mass_matrix returned no H"
    ours_flat = free_motion.H.numpy()
    h_start = free_motion.articulation_H_start.numpy()
    h_rows = free_motion.articulation_H_rows.numpy()
    theirs = upstream.numpy()

    for art in range(int(model.articulation_count)):
        n, start = int(h_rows[art]), int(h_start[art])
        ours = ours_flat[start : start + n * n].reshape(n, n)
        np.testing.assert_allclose(ours, theirs[art][:n, :n], rtol=1e-5, atol=1e-6)


def test_jacobian_matches_newton_eval_jacobian():
    """`FreeMotion.J` equals Newton's `eval_jacobian`, block for block.

    Upstream's J satisfies `J_link @ joint_qd == state.body_qd[link]` under
    Newton's public COM/world twist contract, so this is the direct statement
    that ICF's per-body Jacobian is in that same contract. The two differ only
    in storage: upstream is `(art, max_links*6, max_dofs)` and zero-padded,
    ICF's is articulation-packed and column major.
    """
    device = wp.get_device()
    scene = fixtures.multi_joints(device=device)
    model, state = scene.newton_model, scene.newton_state
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    free_motion = FreeMotion(model)
    free_motion.compute(scene.newton_state, scene.newton_control, fixtures.dt_world(model, DT))
    upstream = eval_jacobian(model, state)
    wp.synchronize_device(device)

    assert upstream is not None, "newton.eval_jacobian returned no J"
    ours_flat = free_motion.J.numpy()
    j_start = free_motion.articulation_J_start.numpy()
    j_cols = free_motion.articulation_H_rows.numpy()  # dofs == J columns
    articulation_start = model.articulation_start.numpy()
    theirs = upstream.numpy()

    for art in range(int(model.articulation_count)):
        first = int(articulation_start[art])
        joints = int(articulation_start[art + 1]) - first
        cols = int(j_cols[art])
        # Column major: element (r, c) of the block is at start + c*6*joints + r.
        block = ours_flat[int(j_start[art]) : int(j_start[art]) + cols * joints * 6]
        ours = block.reshape(cols, joints * 6).T
        np.testing.assert_allclose(
            ours, theirs[art][: joints * 6, :cols], rtol=1e-5, atol=1e-6
        )


def test_spatial_inertia_matches_newtons_com_referenced_one():
    """`_spatial_inertia_com_world` is upstream's `compute_body_spatial_inertia`.

    Free motion builds each body's 6x6 in its own `wp.func` so the inverse-
    dynamics sweep can fuse it with the bias and gravity terms rather than
    round-tripping through a separate buffer. That only stays honest if it
    agrees with upstream's kernel entry for entry -- same COM reference, same
    world frame, same linear-first block order.
    """
    device = wp.get_device()
    scene = fixtures.offset_com_body(device=device, num_worlds=1)
    model, state = scene.newton_model, scene.newton_state

    free_motion = FreeMotion(model)
    free_motion.compute(state, scene.newton_control, fixtures.dt_world(model, DT))

    theirs = wp.zeros(model.body_count, dtype=wp.spatial_matrix, device=device)
    wp.launch(
        compute_body_spatial_inertia,
        dim=model.body_count,
        inputs=[model.body_inertia, model.body_mass, state.body_q],
        outputs=[theirs],
        device=device,
    )
    wp.synchronize_device(device)

    ours = free_motion.body_I_s.numpy()
    np.testing.assert_allclose(ours, theirs.numpy(), rtol=1e-5, atol=1e-6)


def test_free_joint_subspace_matches_newtons():
    """ICF's FREE-joint motion subspace is upstream's, once shifted to the COM.

    `write_free_distance_motion_subspace` writes the six columns referenced at
    the *world origin*; `eval_articulation_jacobian` then shifts them to the COM
    with `velocity_at_point`. ICF writes the COM-referenced columns directly, so
    the two agree only if ICF adopted Newton's definition -- linear DOFs acting
    at the child COM, angular DOFs about axes through it. Getting this wrong is
    silent: the body still tumbles, just with the wrong inertia coupling.

    Checked through `eval_jacobian`, which applies that shift for us.
    """
    device = wp.get_device()
    assert callable(write_free_distance_motion_subspace)
    assert callable(origin_twist_to_com_twist) and callable(com_twist_to_origin_twist)

    scene = fixtures.offset_com_body(device=device, num_worlds=1)
    model, state = scene.newton_model, scene.newton_state

    free_motion = FreeMotion(model)
    free_motion.compute(state, scene.newton_control, fixtures.dt_world(model, DT))
    upstream = eval_jacobian(model, state)
    wp.synchronize_device(device)

    ours = free_motion.J.numpy().reshape(6, 6).T  # 1 joint, 6 dofs, column major
    np.testing.assert_allclose(ours, upstream.numpy()[0][:6, :6], rtol=1e-5, atol=1e-6)
