"""The per-articulation dynamics matrix H = Jᵀ M J.

Two distinct matrices here, and conflating them is the trap:

* `M` is the spatial inertia in **maximal** coordinates, [6*nbodies, 6*nbodies].
  Block b is body b's own 6x6 spatial inertia and every off-diagonal block is
  zero, so M is block diagonal at any configuration — it is never materialized,
  and the M·J product reads `body_I_s` directly.
* `H` is the joint-space mass matrix in **minimal** coordinates, [ndof, ndof].
  It is dense and configuration dependent. All of that dependence comes from J.

These tests pin that identity from two directions, so a future change to the
product cannot quietly drop the block structure or misindex a body:

  * against a numpy `Jᵀ · blockdiag(I_b) · J` rebuilt from the solver's own J
    and body_I_s, which is the definition the kernel implements;
  * against closed-form mechanics for a single free body, where H is exactly
    the body's spatial inertia.
"""

from __future__ import annotations

from dataclasses import replace

import fixtures
import newton
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams
from icf_warp.patches import IcfContactPatches


def _compute(scene, *, max_rigid_contact=64):
    """Run one free-motion pass and return the solver plus its patch result."""
    patches = IcfContactPatches(
        scene.newton_model, params=replace(IcfParams(), max_rigid_contact=max_rigid_contact)
    )
    patches.compute(
        scene.newton_state, None, control=scene.newton_control,
        dt=fixtures.dt_world(scene.newton_model, 0.005),
    )
    _assemble_full_jacobian(patches)
    wp.synchronize_device(scene.newton_model.device)
    return patches


def _assemble_full_jacobian(patches):
    """Fill `free_motion.J` for *every* body, not just the contacting ones.

    `IcfContactPatches.compute` assembles the Jacobian only for bodies in an
    active contact patch, since that is all the contact constraints read. These
    tests are about the free-motion Jacobian itself, so they ask for the whole
    thing explicitly.
    """
    patches.free_motion.assemble_jacobian()


def _articulation_blocks(fm, model):
    """Per articulation: (J, blockdiag(I_b), H) as numpy, from device arrays."""
    J = fm.J.numpy()
    H = fm.H.numpy()
    I_s = fm.body_I_s.numpy()
    art_start = model.articulation_start.numpy()
    J_start = fm.articulation_J_start.numpy()
    H_start = fm.articulation_H_start.numpy()
    J_rows = fm.articulation_J_rows.numpy()
    J_cols = fm.articulation_J_cols.numpy()
    joint_child = model.joint_child.numpy()

    out = []
    for art in range(int(model.articulation_count)):
        rows, cols = int(J_rows[art]), int(J_cols[art])
        j0, h0 = int(J_start[art]), int(H_start[art])
        # J's articulation block is column major, so the flat run reshapes as
        # (cols, rows) and transposes back.
        J_art = J[j0 : j0 + rows * cols].reshape(cols, rows).T.astype(np.float64)
        H_art = H[h0 : h0 + cols * cols].reshape(cols, cols).astype(np.float64)
        n_joints = int(art_start[art + 1] - art_start[art])
        M_art = np.zeros((rows, rows), dtype=np.float64)
        for slot in range(n_joints):
            body = int(joint_child[int(art_start[art]) + slot])
            if body < 0:
                continue
            blk = np.asarray(I_s[body], dtype=np.float64).reshape(6, 6)
            M_art[slot * 6 : slot * 6 + 6, slot * 6 : slot * 6 + 6] = blk
        out.append((J_art, M_art, H_art))
    return out


@pytest.mark.parametrize(
    "scene_name", ["free_cube", "pendulum_pd", "multi_joints", "two_cubes"]
)
def test_H_equals_Jt_blockdiag_J(scene_name, device):
    """H must equal Jᵀ·blockdiag(I_b)·J for every articulation."""
    scene = getattr(fixtures, scene_name)(device=device, num_worlds=1)
    patches = _compute(scene)
    fm = patches.free_motion

    blocks = _articulation_blocks(fm, scene.newton_model)
    assert blocks, "model has no articulations"
    for art, (J_art, M_art, H_art) in enumerate(blocks):
        expected = J_art.T @ M_art @ J_art
        # f32 accumulation over `rows` terms; scale the bound by the magnitude.
        scale = max(np.abs(expected).max(), 1.0)
        np.testing.assert_allclose(
            H_art, expected, rtol=2e-5, atol=2e-5 * scale,
            err_msg=f"articulation {art} of {scene_name}",
        )


def test_mass_matrix_is_block_diagonal(device):
    """The off-diagonal blocks of M are structurally zero.

    If they were not, reading `body_I_s` in place of a dense M would be wrong.
    Rebuild M from body_I_s and confirm Jᵀ M J reproduces H — already covered
    above — then confirm the structural claim itself holds for the model: each
    joint slot maps to exactly one body, so no two slots share a block.
    """
    scene = fixtures.multi_joints(device=device, num_worlds=1)
    model = scene.newton_model
    art_start = model.articulation_start.numpy()
    joint_child = model.joint_child.numpy()
    for art in range(int(model.articulation_count)):
        bodies = [
            int(joint_child[j])
            for j in range(int(art_start[art]), int(art_start[art + 1]))
        ]
        assert len(bodies) == len(set(bodies)), (
            "two joint slots share a body: M would not be block diagonal"
        )


def test_free_body_H_is_its_spatial_inertia(device):
    """A single free body: H is exactly the body's spatial inertia.

    A free joint's DOFs are Newton's `[v_com_world; w_world]`, which are the
    COM-referenced spatial-velocity rows, so J is the 6x6 identity and H = I_s.
    This is the closed-form check on the whole path.
    """
    scene = fixtures.free_cube(device=device, num_worlds=1)
    patches = _compute(scene)
    fm = patches.free_motion

    (J_art, _, H_art) = _articulation_blocks(fm, scene.newton_model)[0]
    assert J_art.shape == (6, 6)
    np.testing.assert_allclose(J_art, np.eye(6), rtol=0, atol=1e-6)

    I_s = np.asarray(fm.body_I_s.numpy()[0], dtype=np.float64).reshape(6, 6)
    np.testing.assert_allclose(H_art, I_s, rtol=1e-5, atol=1e-5 * max(np.abs(I_s).max(), 1.0))
    # Sanity on the physics: linear-first, so the *upper-left* block is
    # mass * identity.
    mass = float(fm.model.body_mass.numpy()[0])
    np.testing.assert_allclose(H_art[:3, :3], mass * np.eye(3), rtol=1e-5, atol=1e-6)
    # Referenced at the COM the first moment m*c vanishes, so the coupling
    # blocks are exactly zero. Under a body-origin reference they were m*[c]x,
    # which makes this the sharpest check that the reference point really moved.
    np.testing.assert_allclose(H_art[:3, 3:], np.zeros((3, 3)), rtol=0, atol=1e-6)
    np.testing.assert_allclose(H_art[3:, :3], np.zeros((3, 3)), rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# The joint-space mass matrix is dense and configuration dependent.
#
# `M` in this pipeline is the *spatial* inertia in maximal coordinates — one
# 6x6 block per body, hence block diagonal, hence never materialized. It is not
# the joint-space mass matrix. That one is `H = Jt M J`, it is dense, and every
# bit of its configuration dependence lives in J. These tests exist so nobody
# reads "M is block diagonal" and concludes the solver treats coupled
# articulations as decoupled.
# ---------------------------------------------------------------------------


def _double_pendulum(device, l1=0.5, l2=0.4):
    """Planar double pendulum: two revolute joints about y, links along -z."""
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5)
    a = w.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    w.add_shape_capsule(a, radius=0.02, half_height=l1 / 2, cfg=cfg)
    j1 = w.add_joint_revolute(
        parent=-1, child=a, axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0 + l1 / 2), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, l1 / 2), wp.quat_identity()),
    )
    b = w.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0 - l1), wp.quat_identity()))
    w.add_shape_capsule(b, radius=0.02, half_height=l2 / 2, cfg=cfg)
    j2 = w.add_joint_revolute(
        parent=a, child=b, axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -l1 / 2), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, l2 / 2), wp.quat_identity()),
    )
    w.add_articulation([j1, j2], label="double_pendulum")
    scene = newton.ModelBuilder()
    scene.replicate(w, 1)
    return scene.finalize(device=device)


def _H_at(patches, scene_state, control, q):
    scene_state.joint_q.assign(np.asarray(q, dtype=np.float32))
    patches.compute(scene_state, None, control=control, dt=fixtures.dt_world(patches.model, 0.005))
    wp.synchronize_device(patches.device)
    return patches.free_motion.H.numpy()[:4].reshape(2, 2).astype(np.float64)


def test_double_pendulum_mass_matrix_is_coupled(device):
    """H is dense, symmetric, PD, and its coupling varies as cos(q2).

    The closed form for two uniform links is
        H01(q2) = I2 + m2*(l2/2)^2 + m2*l1*(l2/2)*cos(q2)
                = H11 + C*cos(q2)
    with H11 constant in q2. Fit C at one configuration and require the rest to
    follow — that pins both the coupling's existence and its exact q dependence
    without hard-coding Newton's inertia conventions.
    """
    model = _double_pendulum(device)
    assert int(model.joint_dof_count) == 2, "expected minimal coordinates"

    state = model.state()
    control = model.control()
    patches = IcfContactPatches(model, params=replace(IcfParams(), max_rigid_contact=8))

    angles = [0.0, 0.5, 1.2, 2.0, -0.9]
    Hs = {q2: _H_at(patches, state, control, [0.3, q2]) for q2 in angles}

    for q2, H in Hs.items():
        assert H[0, 1] == pytest.approx(H[1, 0], rel=1e-6), f"H not symmetric at q2={q2}"
        assert np.linalg.eigvalsh(H).min() > 0.0, f"H not positive definite at q2={q2}"

    # The distal inertia does not depend on the joint between the links.
    h11 = [H[1, 1] for H in Hs.values()]
    assert np.allclose(h11, h11[0], rtol=1e-5), "H11 should be constant in q2"

    # Coupling is real, not incidentally zero.
    assert abs(Hs[0.0][0, 1]) > 0.5 * Hs[0.0][1, 1], "coupling term suspiciously small"

    # And it follows cos(q2) with one fitted constant.
    C = (Hs[0.0][0, 1] - h11[0]) / np.cos(0.0)
    for q2, H in Hs.items():
        np.testing.assert_allclose(
            H[0, 1], h11[0] + C * np.cos(q2), rtol=2e-4,
            err_msg=f"off-diagonal does not follow cos(q2) at q2={q2}",
        )

    # H must genuinely change with configuration.
    assert not np.allclose(Hs[0.0], Hs[2.0], rtol=1e-3), "H is configuration independent"


def test_kinetic_energy_matches_joint_space_mass_matrix(device):
    """0.5*qd' H qd equals the summed spatial kinetic energy of the bodies.

    Convention-free cross-check of the whole H = Jt M J path: the body spatial
    velocities come from the kinematics, the inertias from body_I_s, and the two
    energies must agree for arbitrary qd.
    """
    model = _double_pendulum(device)
    state = model.state()
    control = model.control()
    patches = IcfContactPatches(model, params=replace(IcfParams(), max_rigid_contact=8))
    fm = patches.free_motion

    rng = np.random.default_rng(3)
    for _ in range(5):
        q = rng.uniform(-2.0, 2.0, size=2).astype(np.float32)
        qd = rng.uniform(-1.5, 1.5, size=2).astype(np.float32)
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        patches.compute(state, None, control=control, dt=fixtures.dt_world(patches.model, 0.005))
        _assemble_full_jacobian(patches)
        wp.synchronize_device(device)

        H = fm.H.numpy()[:4].reshape(2, 2).astype(np.float64)
        qd64 = qd.astype(np.float64)
        t_joint = 0.5 * qd64 @ H @ qd64

        # Same energy from J: V = J qd, then 0.5 * V' M V with M block diagonal.
        # The 12 x 2 block is stored column major.
        J = fm.J.numpy()[: 12 * 2].reshape(2, 12).T.astype(np.float64)
        V = J @ qd64
        I_s = fm.body_I_s.numpy()
        t_spatial = 0.0
        for b in range(2):
            blk = np.asarray(I_s[b], dtype=np.float64).reshape(6, 6)
            v = V[6 * b : 6 * b + 6]
            t_spatial += 0.5 * v @ blk @ v

        assert t_joint == pytest.approx(t_spatial, rel=1e-4), (
            f"kinetic energy mismatch at q={q}, qd={qd}"
        )


def test_offset_com_free_body_jacobian_is_the_identity(device):
    """A free body with a COM far from its origin still has J == I.

    This is the sharp test that the reference point is the COM everywhere and
    not just in name. Newton defines a FREE joint's linear DOFs to act *at the
    child COM* (`write_free_distance_motion_subspace` in newton's
    articulation.py), so `V_WB` about that COM is exactly `joint_qd` and J is
    the identity no matter how far the COM sits from the body origin. Under a
    body-origin reference the linear block would instead pick up `-[c]x` and
    this would fail; `free_cube` cannot catch that because its COM is zero.

    The companion `J @ joint_qd == state.body_qd` check states the same thing in
    Newton's own public contract.
    """
    scene = fixtures.offset_com_body(device=device, num_worlds=1)
    model = scene.newton_model

    com = model.body_com.numpy()[0]
    assert np.linalg.norm(com) > 0.05, "fixture must have a genuinely offset COM"

    patches = _compute(scene)
    (J_art, _, H_art) = _articulation_blocks(patches.free_motion, model)[0]
    assert J_art.shape == (6, 6)
    np.testing.assert_allclose(J_art, np.eye(6), rtol=0, atol=1e-6)

    # Newton's public contract: J @ joint_qd is the COM-referenced body twist.
    qd = scene.newton_state.joint_qd.numpy()
    np.testing.assert_allclose(
        J_art @ qd, scene.newton_state.body_qd.numpy()[0], rtol=1e-5, atol=1e-6
    )

    # And H is the COM spatial inertia: block diagonal, mass block first.
    mass = float(model.body_mass.numpy()[0])
    np.testing.assert_allclose(H_art[:3, :3], mass * np.eye(3), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(H_art[:3, 3:], np.zeros((3, 3)), rtol=0, atol=1e-6)
    np.testing.assert_allclose(H_art[3:, :3], np.zeros((3, 3)), rtol=0, atol=1e-6)
    # A two-box body has a genuinely non-diagonal inertia, so this is not
    # trivially satisfied by symmetry.
    assert np.abs(H_art[3:, 3:] - np.diag(np.diag(H_art[3:, 3:]))).max() > 1e-6
