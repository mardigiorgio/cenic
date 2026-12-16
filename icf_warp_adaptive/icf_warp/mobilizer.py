"""Joint-type (mobilizer) kinematics: across-joint transform, motion subspace,
velocity and acceleration bias, referenced at the child body's COM.

One `@wp.func` per concern, each dispatching on `newton.JointType`. These feed
the free-motion inverse-dynamics sweep; the spatial algebra they are written in
lives in `icf_warp/spatial.py`.
"""
from __future__ import annotations

import newton
import warp as wp
from newton._src.sim.articulation import (
    compute_2d_rotational_dofs,
    compute_3d_rotational_dofs,
    transform_2d_rotational_axes,
    transform_3d_rotational_axes,
)

from icf_warp.spatial import (
    _spatial,
    _transform_mobilizer_accel_bias_to_body,
    _transform_mobilizer_velocity_to_body,
)

wp.config.enable_backward = False


@wp.func
def _compose_child_body_transform(
    X_WF: wp.transform,
    X_FM: wp.transform,
    X_BM: wp.transform,
    child_frame_identity: int,
) -> wp.transform:
    X_WM = X_WF * X_FM
    if child_frame_identity != 0:
        return X_WM
    return X_WM * wp.transform_inverse(X_BM)


@wp.func
def _revolute_identity_child_kinematics(
    joint_axis: wp.array(dtype=wp.vec3),
    X_WF: wp.transform,
    body_com_child: wp.vec3,
    joint_q: wp.array(dtype=wp.float32),
    q_start: int,
    joint_qd: wp.array(dtype=wp.float32),
    qd_start: int,
    joint_S_s: wp.array(dtype=wp.spatial_vector),
):
    """Revolute with an identity child anchor: `Bo` coincides with `Mo`.

    Still skips composing the across-joint transform, but the subspace is now
    referenced at the child COM: rotating about an axis through `Mo` sweeps the
    COM, so `S` picks up `axis x r` and the bias the centripetal
    `w x (w x r)`, with `r = p_MoBcm_W`.
    """
    axis = joint_axis[qd_start]
    q_FM = wp.quat_from_axis_angle(axis, wp.float32(joint_q[q_start]))
    R_WF = wp.transform_get_rotation(X_WF)
    R_WB = R_WF * q_FM
    X_WB = wp.transform(wp.transform_get_translation(X_WF), R_WB)
    axis_W = wp.quat_rotate(R_WF, axis)
    p_MoBcm_W = wp.quat_rotate(R_WB, body_com_child)
    S_s = _spatial(axis_W, wp.cross(axis_W, p_MoBcm_W))
    joint_S_s[qd_start] = S_s
    w_W = axis_W * joint_qd[qd_start]
    A_PB_W = _spatial(wp.vec3(), wp.cross(w_W, wp.cross(w_W, p_MoBcm_W)))
    return X_WB, S_s * joint_qd[qd_start], A_PB_W


@wp.func
def _calc_across_mobilizer_transform(
    joint_type: int,
    joint_axis: wp.array(dtype=wp.vec3),
    axis_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    joint_q: wp.array(dtype=wp.float32),
    q_start: int,
) -> wp.transform:
    if joint_type == newton.JointType.PRISMATIC:
        q = wp.float32(joint_q[q_start])
        axis = joint_axis[axis_start]
        return wp.transform(axis * q, wp.quat_identity())

    if joint_type == newton.JointType.REVOLUTE:
        q = wp.float32(joint_q[q_start])
        axis = joint_axis[axis_start]
        return wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, q))

    if joint_type == newton.JointType.BALL:
        qx = wp.float32(joint_q[q_start + 0])
        qy = wp.float32(joint_q[q_start + 1])
        qz = wp.float32(joint_q[q_start + 2])
        qw = wp.float32(joint_q[q_start + 3])
        return wp.transform(wp.vec3(), wp.quat(qx, qy, qz, qw))

    if joint_type == newton.JointType.FIXED:
        return wp.transform_identity()

    if joint_type == newton.JointType.FREE or joint_type == newton.JointType.DISTANCE:
        px = wp.float32(joint_q[q_start + 0])
        py = wp.float32(joint_q[q_start + 1])
        pz = wp.float32(joint_q[q_start + 2])
        qx = wp.float32(joint_q[q_start + 3])
        qy = wp.float32(joint_q[q_start + 4])
        qz = wp.float32(joint_q[q_start + 5])
        qw = wp.float32(joint_q[q_start + 6])
        return wp.transform(wp.vec3(px, py, pz), wp.quat(qx, qy, qz, qw))

    if joint_type == newton.JointType.D6:
        pos = wp.vec3()
        rot = wp.quat_identity()

        if lin_axis_count > 0:
            pos = pos + joint_axis[axis_start + 0] * wp.float32(joint_q[q_start + 0])
        if lin_axis_count > 1:
            pos = pos + joint_axis[axis_start + 1] * wp.float32(joint_q[q_start + 1])
        if lin_axis_count > 2:
            pos = pos + joint_axis[axis_start + 2] * wp.float32(joint_q[q_start + 2])

        ia = axis_start + lin_axis_count
        iq = q_start + lin_axis_count
        if ang_axis_count == 1:
            rot = wp.quat_from_axis_angle(joint_axis[ia], wp.float32(joint_q[iq]))
        if ang_axis_count == 2:
            rot, _ = compute_2d_rotational_dofs(
                joint_axis[ia + 0],
                joint_axis[ia + 1],
                wp.float32(joint_q[iq + 0]),
                wp.float32(joint_q[iq + 1]),
                wp.float32(0.0),
                wp.float32(0.0),
            )
        if ang_axis_count == 3:
            rot, _ = compute_3d_rotational_dofs(
                joint_axis[ia + 0],
                joint_axis[ia + 1],
                joint_axis[ia + 2],
                wp.float32(joint_q[iq + 0]),
                wp.float32(joint_q[iq + 1]),
                wp.float32(joint_q[iq + 2]),
                wp.float32(0.0),
                wp.float32(0.0),
                wp.float32(0.0),
            )

        return wp.transform(pos, rot)

    return wp.transform_identity()


@wp.func
def _d6_angular_axis(
    joint_axis: wp.array(dtype=wp.vec3),
    axis_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    joint_q: wp.array(dtype=wp.float32),
    q_start: int,
    axis: int,
) -> wp.vec3:
    ia = axis_start + lin_axis_count
    iq = q_start + lin_axis_count
    if ang_axis_count == 1:
        return joint_axis[ia]

    if ang_axis_count == 2:
        axis_0, axis_1 = transform_2d_rotational_axes(
            joint_axis[ia + 0], joint_axis[ia + 1], wp.float32(joint_q[iq + 0])
        )
        if axis == 0:
            return axis_0
        return axis_1

    if ang_axis_count == 3:
        axis_0, axis_1, axis_2 = transform_3d_rotational_axes(
            joint_axis[ia + 0],
            joint_axis[ia + 1],
            joint_axis[ia + 2],
            wp.float32(joint_q[iq + 0]),
            wp.float32(joint_q[iq + 1]),
        )
        if axis == 0:
            return axis_0
        if axis == 1:
            return axis_1
        return axis_2

    return wp.vec3()


@wp.func
def _calc_mobilizer_velocity_and_bias_body_world(
    joint_type: int,
    joint_axis: wp.array(dtype=wp.vec3),
    lin_axis_count: int,
    ang_axis_count: int,
    X_WF: wp.transform,
    X_FM: wp.transform,
    X_BM: wp.transform,
    child_frame_identity: int,
    body_com_child: wp.vec3,
    joint_q: wp.array(dtype=wp.float32),
    q_start: int,
    joint_qd: wp.array(dtype=wp.float32),
    qd_start: int,
    joint_S_s: wp.array(dtype=wp.spatial_vector),
):
    R_FM = wp.transform_get_rotation(X_FM)

    if joint_type == newton.JointType.REVOLUTE and child_frame_identity != 0:
        # X_BM identity => Mo == Bo, so the COM offset in M is body_com itself.
        p_MoBcm_F = wp.quat_rotate(R_FM, body_com_child)
        axis = joint_axis[qd_start]
        R_WF = wp.transform_get_rotation(X_WF)
        S_s = _spatial(
            wp.quat_rotate(R_WF, axis),
            wp.quat_rotate(R_WF, wp.cross(axis, p_MoBcm_F)),
        )
        joint_S_s[qd_start] = S_s
        qd = joint_qd[qd_start]
        w_FM_F = axis * qd
        A_PB_W = _spatial(
            wp.vec3(),
            wp.quat_rotate(R_WF, wp.cross(w_FM_F, wp.cross(w_FM_F, p_MoBcm_F))),
        )
        return S_s * qd, A_PB_W

    # Offset from the mobilized-frame origin Mo to the child body's COM, in F.
    # `X_MB` carries body-frame points into M, so the COM lands at
    # `X_MB * body_com`; R_FM rotates that into F.
    X_MB = wp.transform_inverse(X_BM)
    p_MoBcm_F = wp.quat_rotate(R_FM, wp.transform_point(X_MB, body_com_child))

    if joint_type == newton.JointType.PRISMATIC:
        axis = joint_axis[qd_start]
        S_s = _transform_mobilizer_velocity_to_body(
            X_WF,
            p_MoBcm_F,
            _spatial(wp.vec3(), axis),
        )
        joint_S_s[qd_start] = S_s
        V_FM_F = _spatial(wp.vec3(), axis * joint_qd[qd_start])
        A_PB_W = _transform_mobilizer_accel_bias_to_body(X_WF, p_MoBcm_F, V_FM_F, _spatial(wp.vec3(), wp.vec3()))
        return S_s * joint_qd[qd_start], A_PB_W

    if joint_type == newton.JointType.REVOLUTE:
        axis = joint_axis[qd_start]
        R_WF = wp.transform_get_rotation(X_WF)
        S_s = _spatial(
            wp.quat_rotate(R_WF, axis),
            wp.quat_rotate(R_WF, wp.cross(axis, p_MoBcm_F)),
        )
        joint_S_s[qd_start] = S_s
        qd = joint_qd[qd_start]
        w_FM_F = axis * qd
        A_PB_W = _spatial(
            wp.vec3(),
            wp.quat_rotate(R_WF, wp.cross(w_FM_F, wp.cross(w_FM_F, p_MoBcm_F))),
        )
        return S_s * qd, A_PB_W

    if joint_type == newton.JointType.BALL:
        one = wp.float32(1.0)
        zero = wp.float32(0.0)
        S_0 = _transform_mobilizer_velocity_to_body(
            X_WF, p_MoBcm_F, _spatial(wp.vec3(one, zero, zero), wp.vec3())
        )
        S_1 = _transform_mobilizer_velocity_to_body(
            X_WF, p_MoBcm_F, _spatial(wp.vec3(zero, one, zero), wp.vec3())
        )
        S_2 = _transform_mobilizer_velocity_to_body(
            X_WF, p_MoBcm_F, _spatial(wp.vec3(zero, zero, one), wp.vec3())
        )
        joint_S_s[qd_start + 0] = S_0
        joint_S_s[qd_start + 1] = S_1
        joint_S_s[qd_start + 2] = S_2
        w_FM_F = wp.vec3(
            joint_qd[qd_start + 0],
            joint_qd[qd_start + 1],
            joint_qd[qd_start + 2],
        )
        V_FM_F = _spatial(w_FM_F, wp.vec3())
        A_PB_W = _transform_mobilizer_accel_bias_to_body(X_WF, p_MoBcm_F, V_FM_F, _spatial(wp.vec3(), wp.vec3()))
        return S_0 * joint_qd[qd_start + 0] + S_1 * joint_qd[qd_start + 1] + S_2 * joint_qd[qd_start + 2], A_PB_W

    if joint_type == newton.JointType.FIXED:
        return _spatial(wp.vec3(), wp.vec3()), _spatial(wp.vec3(), wp.vec3())

    if joint_type == newton.JointType.FREE or joint_type == newton.JointType.DISTANCE:
        # Newton's FREE/DISTANCE coordinates are `[v_com(3); w(3)]` in the
        # parent-anchor basis F: the linear DOFs move the child's COM directly
        # and the angular ones rotate about axes through it (state.py, and
        # `write_free_distance_motion_subspace` in newton's articulation.py).
        # Referenced at that same COM the six columns are therefore just the F
        # basis twists rotated into W -- no shift, and no bias, because a
        # subspace that is constant in F contributes no `S_dot * qd`.
        R_WF = wp.transform_get_rotation(X_WF)
        ex = wp.quat_rotate(R_WF, wp.vec3(wp.float32(1.0), wp.float32(0.0), wp.float32(0.0)))
        ey = wp.quat_rotate(R_WF, wp.vec3(wp.float32(0.0), wp.float32(1.0), wp.float32(0.0)))
        ez = wp.quat_rotate(R_WF, wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(1.0)))
        joint_S_s[qd_start + 0] = _spatial(wp.vec3(), ex)
        joint_S_s[qd_start + 1] = _spatial(wp.vec3(), ey)
        joint_S_s[qd_start + 2] = _spatial(wp.vec3(), ez)
        joint_S_s[qd_start + 3] = _spatial(ex, wp.vec3())
        joint_S_s[qd_start + 4] = _spatial(ey, wp.vec3())
        joint_S_s[qd_start + 5] = _spatial(ez, wp.vec3())
        v_W = (
            ex * joint_qd[qd_start + 0]
            + ey * joint_qd[qd_start + 1]
            + ez * joint_qd[qd_start + 2]
        )
        w_W = (
            ex * joint_qd[qd_start + 3]
            + ey * joint_qd[qd_start + 4]
            + ez * joint_qd[qd_start + 5]
        )
        return _spatial(w_W, v_W), _spatial(wp.vec3(), wp.vec3())

    if joint_type == newton.JointType.D6:
        v_j_s = _spatial(wp.vec3(), wp.vec3())
        V_FM_F = _spatial(wp.vec3(), wp.vec3())
        if lin_axis_count > 0:
            axis = joint_axis[qd_start + 0]
            S_s = _transform_mobilizer_velocity_to_body(X_WF, p_MoBcm_F, _spatial(wp.vec3(), axis))
            v_j_s = v_j_s + S_s * joint_qd[qd_start + 0]
            V_FM_F = V_FM_F + _spatial(wp.vec3(), axis * joint_qd[qd_start + 0])
            joint_S_s[qd_start + 0] = S_s
        if lin_axis_count > 1:
            axis = joint_axis[qd_start + 1]
            S_s = _transform_mobilizer_velocity_to_body(X_WF, p_MoBcm_F, _spatial(wp.vec3(), axis))
            v_j_s = v_j_s + S_s * joint_qd[qd_start + 1]
            V_FM_F = V_FM_F + _spatial(wp.vec3(), axis * joint_qd[qd_start + 1])
            joint_S_s[qd_start + 1] = S_s
        if lin_axis_count > 2:
            axis = joint_axis[qd_start + 2]
            S_s = _transform_mobilizer_velocity_to_body(X_WF, p_MoBcm_F, _spatial(wp.vec3(), axis))
            v_j_s = v_j_s + S_s * joint_qd[qd_start + 2]
            V_FM_F = V_FM_F + _spatial(wp.vec3(), axis * joint_qd[qd_start + 2])
            joint_S_s[qd_start + 2] = S_s
        if ang_axis_count > 0:
            axis = _d6_angular_axis(joint_axis, qd_start, lin_axis_count, ang_axis_count, joint_q, q_start, 0)
            dof = qd_start + lin_axis_count + 0
            S_s = _transform_mobilizer_velocity_to_body(X_WF, p_MoBcm_F, _spatial(axis, wp.vec3()))
            v_j_s = v_j_s + S_s * joint_qd[dof]
            V_FM_F = V_FM_F + _spatial(axis * joint_qd[dof], wp.vec3())
            joint_S_s[dof] = S_s
        if ang_axis_count > 1:
            axis = _d6_angular_axis(joint_axis, qd_start, lin_axis_count, ang_axis_count, joint_q, q_start, 1)
            dof = qd_start + lin_axis_count + 1
            S_s = _transform_mobilizer_velocity_to_body(X_WF, p_MoBcm_F, _spatial(axis, wp.vec3()))
            v_j_s = v_j_s + S_s * joint_qd[dof]
            V_FM_F = V_FM_F + _spatial(axis * joint_qd[dof], wp.vec3())
            joint_S_s[dof] = S_s
        if ang_axis_count > 2:
            axis = _d6_angular_axis(joint_axis, qd_start, lin_axis_count, ang_axis_count, joint_q, q_start, 2)
            dof = qd_start + lin_axis_count + 2
            S_s = _transform_mobilizer_velocity_to_body(X_WF, p_MoBcm_F, _spatial(axis, wp.vec3()))
            v_j_s = v_j_s + S_s * joint_qd[dof]
            V_FM_F = V_FM_F + _spatial(axis * joint_qd[dof], wp.vec3())
            joint_S_s[dof] = S_s
        A_PB_W = _transform_mobilizer_accel_bias_to_body(X_WF, p_MoBcm_F, V_FM_F, _spatial(wp.vec3(), wp.vec3()))
        return v_j_s, A_PB_W

    wp.printf("FreeMotion motion subspace not implemented for joint type %d\n", joint_type)
    return _spatial(wp.vec3(), wp.vec3()), _spatial(wp.vec3(), wp.vec3())


@wp.func
def _project_tau_no_drives(
    joint_type: int,
    joint_S_s: wp.array(dtype=wp.spatial_vector),
    joint_f: wp.array(dtype=wp.float32),
    dof_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    body_f_s: wp.spatial_vector,
    tau: wp.array(dtype=wp.float32),
):
    if joint_type == newton.JointType.BALL:
        for i in range(3):
            S_s = joint_S_s[dof_start + i]
            tau[dof_start + i] = -wp.dot(S_s, body_f_s) + joint_f[dof_start + i]
        return

    if joint_type == newton.JointType.FREE or joint_type == newton.JointType.DISTANCE:
        for i in range(6):
            S_s = joint_S_s[dof_start + i]
            tau[dof_start + i] = -wp.dot(S_s, body_f_s) + joint_f[dof_start + i]
        return

    if (
        joint_type == newton.JointType.PRISMATIC
        or joint_type == newton.JointType.REVOLUTE
        or joint_type == newton.JointType.D6
    ):
        axis_count = lin_axis_count + ang_axis_count
        for i in range(axis_count):
            j = dof_start + i
            S_s = joint_S_s[j]
            tau[j] = -wp.dot(S_s, body_f_s) + joint_f[j]


