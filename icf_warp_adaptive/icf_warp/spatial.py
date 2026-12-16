"""Spatial-vector algebra in Newton's `[linear(3); angular(3)]` order, at the COM.

This is Newton's convention throughout (`newton/_src/sim/state.py`): `body_qd`,
`body_f` and a free joint's `joint_qd` are all linear-first and referenced at
the body's centre of mass, with world-frame axes. `wp.spatial_top` is therefore
the *linear* half and `wp.spatial_bottom` the *angular* one -- the opposite of
Warp's own naming, which is why every access goes through `_lin`/`_ang` here
rather than the raw Warp accessors.

Because the reference point is the COM, the parallel-axis terms that a
body-origin convention needs are all identically zero: the spatial inertia is
block diagonal, the gravity wrench has no moment, and the dynamic bias force has
no linear part. See `docs/icf.md`.

Quantities are expressed in the world frame W about a body's COM `Bcm`.
"""
from __future__ import annotations

import warp as wp

wp.config.enable_backward = False


@wp.func
def _lin(V: wp.spatial_vector) -> wp.vec3:
    # Newton's spatial coefficient order is [linear, angular]. Warp's
    # `spatial_top` is only storage here; semantically it is linear.
    return wp.spatial_top(V)


@wp.func
def _ang(V: wp.spatial_vector) -> wp.vec3:
    return wp.spatial_bottom(V)


@wp.func
def _spatial(w: wp.vec3, v: wp.vec3) -> wp.spatial_vector:
    """Pack an angular and a linear 3-vector into Newton's `[v; w]` layout.

    The argument order stays (angular, linear) so the call sites read in the
    order the algebra derives them; only the storage order is Newton's.
    """
    return wp.spatial_vector(v.x, v.y, v.z, w.x, w.y, w.z)


@wp.func
def _shift_velocity(V_Bp: wp.spatial_vector, p_BpBq: wp.vec3) -> wp.spatial_vector:
    w = _ang(V_Bp)
    v = _lin(V_Bp)
    return _spatial(w, v + wp.cross(w, p_BpBq))


@wp.func
def _shift_acceleration(A_Bp: wp.spatial_vector, p_BpBq: wp.vec3, w_Bp: wp.vec3) -> wp.spatial_vector:
    alpha = _ang(A_Bp)
    a = _lin(A_Bp) + wp.cross(alpha, p_BpBq) + wp.cross(w_Bp, wp.cross(w_Bp, p_BpBq))
    return _spatial(alpha, a)


@wp.func
def _compose_velocity(
    V_WP: wp.spatial_vector,
    p_PB_W: wp.vec3,
    V_PB_W: wp.spatial_vector,
) -> wp.spatial_vector:
    w_WP = _ang(V_WP)
    v_WPo = _lin(V_WP)
    w_PB = _ang(V_PB_W)
    v_PBo = _lin(V_PB_W)
    return _spatial(w_WP + w_PB, v_WPo + wp.cross(w_WP, p_PB_W) + v_PBo)


@wp.func
def _compose_acceleration(
    A_WP: wp.spatial_vector,
    V_WP: wp.spatial_vector,
    p_PB_W: wp.vec3,
    V_PB_W: wp.spatial_vector,
    A_PB_W: wp.spatial_vector,
) -> wp.spatial_vector:
    w_WP = _ang(V_WP)
    A_shifted = _shift_acceleration(A_WP, p_PB_W, w_WP)
    alpha = _ang(A_shifted) + _ang(A_PB_W) + wp.cross(w_WP, _ang(V_PB_W))
    a = _lin(A_shifted) + _lin(A_PB_W) + wp.float32(2.0) * wp.cross(w_WP, _lin(V_PB_W))
    return _spatial(alpha, a)


@wp.func
def _shift_force(F_Bp: wp.spatial_vector, p_BpBq: wp.vec3) -> wp.spatial_vector:
    tau = _ang(F_Bp)
    force = _lin(F_Bp)
    return _spatial(tau - wp.cross(p_BpBq, force), force)


@wp.func
def _transform_mobilizer_velocity_to_body(
    X_WF: wp.transform,
    p_MoBcm_F: wp.vec3,
    V_FM_F: wp.spatial_vector,
) -> wp.spatial_vector:
    """Transform `V_FM_F` to `V_PB_W` at the child body's COM `Bcm`."""
    R_WF = wp.transform_get_rotation(X_WF)
    w_F = _ang(V_FM_F)
    v_Mo_F = _lin(V_FM_F)
    w_W = wp.quat_rotate(R_WF, w_F)
    v_Bcm_W = wp.quat_rotate(R_WF, v_Mo_F + wp.cross(w_F, p_MoBcm_F))
    return _spatial(w_W, v_Bcm_W)


@wp.func
def _transform_mobilizer_accel_bias_to_body(
    X_WF: wp.transform,
    p_MoBcm_F: wp.vec3,
    V_FM_F: wp.spatial_vector,
    A_FM_F: wp.spatial_vector,
) -> wp.spatial_vector:
    R_WF = wp.transform_get_rotation(X_WF)
    shifted = _shift_acceleration(A_FM_F, p_MoBcm_F, _ang(V_FM_F))
    return _spatial(
        wp.quat_rotate(R_WF, _ang(shifted)),
        wp.quat_rotate(R_WF, _lin(shifted)),
    )


@wp.func
def _rotation_matrix(body_q: wp.transform) -> wp.mat33:
    R_WB_q = wp.transform_get_rotation(body_q)
    r0 = wp.quat_rotate(R_WB_q, wp.vec3(wp.float32(1.0), wp.float32(0.0), wp.float32(0.0)))
    r1 = wp.quat_rotate(R_WB_q, wp.vec3(wp.float32(0.0), wp.float32(1.0), wp.float32(0.0)))
    r2 = wp.quat_rotate(R_WB_q, wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(1.0)))
    return wp.matrix_from_cols(r0, r1, r2)


@wp.func
def _inertia_com_world(body_q: wp.transform, body_inertia_com: wp.mat33) -> wp.mat33:
    """`model.body_inertia` (about the COM, body axes) rotated into W."""
    R_WB = _rotation_matrix(body_q)
    return R_WB @ body_inertia_com @ wp.transpose(R_WB)


@wp.func
def _spatial_inertia_com_world(
    body_q: wp.transform,
    body_inertia_com: wp.mat33,
    body_mass: wp.float32,
) -> wp.spatial_matrix:
    """The 6x6 spatial inertia about the COM, in W.

    About the COM the first moment `m*c` vanishes, so this is block diagonal --
    `diag(m*I3, I_com_W)` in Newton's `[linear; angular]` order. It maps
    `[a_Bcm; alpha]` to `[f; tau_Bcm]`. Identical to upstream's
    `newton._src.sim.articulation.compute_body_spatial_inertia`, which
    `tests/test_upstream_reuse.py` pins.
    """
    I_com_W = _inertia_com_world(body_q, body_inertia_com)
    m = body_mass
    zero = wp.float32(0.0)
    return wp.spatial_matrix(
        m,    zero, zero, zero,          zero,          zero,
        zero, m,    zero, zero,          zero,          zero,
        zero, zero, m,    zero,          zero,          zero,
        zero, zero, zero, I_com_W[0, 0], I_com_W[0, 1], I_com_W[0, 2],
        zero, zero, zero, I_com_W[1, 0], I_com_W[1, 1], I_com_W[1, 2],
        zero, zero, zero, I_com_W[2, 0], I_com_W[2, 1], I_com_W[2, 2],
    )


@wp.func
def _dynamic_bias_force_com_world(
    body_q: wp.transform,
    body_inertia_com: wp.mat33,
    V_WB: wp.spatial_vector,
) -> wp.spatial_vector:
    """The velocity-dependent bias wrench about the COM, in W.

    About the COM this is pure gyroscopic torque `w x (I_com_W w)`; the
    `m * w x (w x c)` linear term a body-origin reference would carry is zero.
    """
    w = _ang(V_WB)
    I_com_W = _inertia_com_world(body_q, body_inertia_com)
    return _spatial(wp.cross(w, I_com_W @ w), wp.vec3())


@wp.func
def _gravity_force_com_world(body_mass: wp.float32, gravity: wp.vec3) -> wp.spatial_vector:
    """Gravity as a wrench about the COM, in W: a pure force, no moment."""
    return _spatial(wp.vec3(), body_mass * gravity)
