"""Free motion: the unconstrained dynamics of one step.

Runs forward kinematics and rigid inverse dynamics per articulation, assembles
the COM-referenced Jacobians J and the joint-space mass matrix H = Jᵀ M J, and
emits the inverse-dynamics residual

    r = A v0 + dt * tau,     A = H + diag(armature)

directly, with no linear solve: A vdot = tau gives dt * tau = dt * A vdot, so
`r` is one matvec against the assembled H plus the applied generalized force.
`r` is the whole momentum input to the ICF objective ½vᵀA v - rᵀv + ℓc(v), and
the only thing this module hands the solve. No velocity is ever solved for
here.

Frames, units and the [angular(3); linear(3)] spatial ordering follow
`docs/icf.md`.
"""

from __future__ import annotations

from functools import cache

import newton
import numpy as np
import warp as wp

from icf_warp.copy_kernels import _copy_f32, copy_many, zero_many
from icf_warp.mobilizer import (
    _calc_across_mobilizer_transform,
    _calc_mobilizer_velocity_and_bias_body_world,
    _compose_child_body_transform,
    _project_tau_no_drives,
    _revolute_identity_child_kinematics,
)
from icf_warp.model_support import check_supported_topology
from icf_warp.spatial import (
    _ang,
    _compose_acceleration,
    _compose_velocity,
    _dynamic_bias_force_com_world,
    _gravity_force_com_world,
    _inertia_com_world,
    _lin,
    _shift_force,
    _shift_velocity,
    _spatial,
    _spatial_inertia_com_world,
)

wp.config.enable_backward = False


@wp.kernel
def _assemble_free_motion_momentum_kernel(
    articulation_H_start: wp.array(dtype=int),
    articulation_H_rows: wp.array(dtype=int),
    articulation_dof_start: wp.array(dtype=int),
    articulation_env: wp.array(dtype=int),
    H: wp.array(dtype=wp.float32),
    armature: wp.array(dtype=wp.float32),
    icf_v0: wp.array(dtype=wp.float32),
    icf_tau: wp.array(dtype=wp.float32),
    dt_world: wp.array(dtype=wp.float32),
    icf_r: wp.array(dtype=wp.float32),
):
    # Inverse-dynamics residual r = A v0 + dt tau, with A = H + diag(armature)
    # the same matrix the ICF cost uses. Unconstrained dynamics is A vdot = tau,
    # so the dt tau term is exactly dt (A vdot) -- no solve, no factorization.
    # One thread per (articulation, local dof). dt is per world, read through
    # the articulation's world index.
    art, i = wp.tid()
    rows = articulation_H_rows[art]
    if i >= rows:
        return
    dt = dt_world[articulation_env[art]]
    base = articulation_H_start[art]
    ds = articulation_dof_start[art]
    gi = ds + i
    acc = wp.float32(0.0)
    for j in range(rows):
        acc += H[base + i * rows + j] * icf_v0[ds + j]
    acc += armature[gi] * icf_v0[gi]
    icf_r[gi] = acc + dt * icf_tau[gi]


@cache
def _make_eval_rigid_tau_no_drives_tiled(tile_size: int):
    @wp.kernel(enable_backward=False)
    def _eval_rigid_tau_no_drives_tiled(
        articulation_level_joint_index: wp.array(dtype=wp.int32),
        max_articulation_level_count: int,
        max_articulation_level_width: int,
        joint_type: wp.array(dtype=int),
        joint_parent: wp.array(dtype=int),
        joint_child: wp.array(dtype=int),
        joint_qd_start: wp.array(dtype=int),
        joint_dof_dim: wp.array(dtype=int, ndim=2),
        joint_f: wp.array(dtype=wp.float32),
        joint_S_s: wp.array(dtype=wp.spatial_vector),
        body_q: wp.array(dtype=wp.transform),
        body_com: wp.array(dtype=wp.vec3),
        body_fb_s: wp.array(dtype=wp.spatial_vector),
        body_f_ext: wp.array(dtype=wp.spatial_vector),
        body_ft_s: wp.array(dtype=wp.spatial_vector),
        tau: wp.array(dtype=wp.float32),
    ):
        art, tid = wp.tid()
        for reverse_level in range(max_articulation_level_count):
            level_index = max_articulation_level_count - reverse_level - 1
            stride = wp.block_dim()
            slot = tid
            while slot < max_articulation_level_width:
                flat_index = (
                    (art * max_articulation_level_count + level_index) * max_articulation_level_width + slot
                )
                joint = articulation_level_joint_index[flat_index]
                if joint >= 0:
                    jtype = joint_type[joint]
                    parent = joint_parent[joint]
                    child = joint_child[joint]
                    dof_start = joint_qd_start[joint]
                    lin_axis_count = joint_dof_dim[joint, 0]
                    ang_axis_count = joint_dof_dim[joint, 1]

                    f_b_s = body_fb_s[child]
                    f_t_s = body_ft_s[child]
                    # `body_f_ext` is Newton's `State.body_f` verbatim -- an
                    # applied wrench about the COM, in W. The inverse-dynamics
                    # residual carries -Fapp so that projecting it yields
                    # +J^T Fapp in generalized free motion, hence the minus.
                    f_ext = body_f_ext[child]
                    f_s = f_b_s + f_t_s - f_ext

                    _project_tau_no_drives(
                        jtype,
                        joint_S_s,
                        joint_f,
                        dof_start,
                        lin_axis_count,
                        ang_axis_count,
                        f_s,
                        tau,
                    )

                    if parent >= 0:
                        p_child = wp.transform_point(body_q[child], body_com[child])
                        p_parent = wp.transform_point(body_q[parent], body_com[parent])
                        wp.atomic_add(body_ft_s, parent, _shift_force(f_s, p_parent - p_child))

                slot = slot + stride

            if tile_size > 1:
                sync_values = wp.tile_zeros((tile_size,), dtype=wp.int32, storage="shared")
                sync_values[tid] = wp.int32(0)
                _ = wp.tile_sum(sync_values)

    return _eval_rigid_tau_no_drives_tiled


@cache
def _make_eval_rigid_id_tiled_articulations(tile_size: int):
    @wp.kernel(enable_backward=False)
    def _eval_rigid_id_tiled_articulations(
        articulation_level_joint_index: wp.array(dtype=wp.int32),
        max_articulation_level_count: int,
        max_articulation_level_width: int,
        joint_type: wp.array(dtype=int),
        joint_parent: wp.array(dtype=int),
        joint_child: wp.array(dtype=int),
        joint_q_start: wp.array(dtype=int),
        joint_qd_start: wp.array(dtype=int),
        joint_q: wp.array(dtype=wp.float32),
        joint_qd: wp.array(dtype=wp.float32),
        joint_axis: wp.array(dtype=wp.vec3),
        joint_dof_dim: wp.array(dtype=int, ndim=2),
        body_q: wp.array(dtype=wp.transform),
        body_com: wp.array(dtype=wp.vec3),
        joint_X_p: wp.array(dtype=wp.transform),
        joint_X_c: wp.array(dtype=wp.transform),
        joint_X_c_identity: wp.array(dtype=wp.int32),
        joint_S_s: wp.array(dtype=wp.spatial_vector),
        body_v_s: wp.array(dtype=wp.spatial_vector),
        body_a_s: wp.array(dtype=wp.spatial_vector),
    ):
        art, tid = wp.tid()
        for level_index in range(max_articulation_level_count):
            stride = wp.block_dim()
            slot = tid
            while slot < max_articulation_level_width:
                flat_index = (
                    (art * max_articulation_level_count + level_index) * max_articulation_level_width + slot
                )
                joint = articulation_level_joint_index[flat_index]
                if joint >= 0:
                    parent = joint_parent[joint]
                    child = joint_child[joint]
                    q_start = joint_q_start[joint]
                    qd_start = joint_qd_start[joint]
                    jtype = joint_type[joint]
                    lin_axis_count = joint_dof_dim[joint, 0]
                    ang_axis_count = joint_dof_dim[joint, 1]

                    X_wpj = joint_X_p[joint]
                    if parent >= 0:
                        X_wpj = body_q[parent] * joint_X_p[joint]
                    X_wc = wp.transform_identity()
                    v_PB_W = _spatial(wp.vec3(), wp.vec3())
                    A_PB_W = _spatial(wp.vec3(), wp.vec3())
                    if jtype == newton.JointType.REVOLUTE and joint_X_c_identity[joint] != 0:
                        X_wc, v_PB_W, A_PB_W = _revolute_identity_child_kinematics(
                            joint_axis,
                            X_wpj,
                            body_com[child],
                            joint_q,
                            q_start,
                            joint_qd,
                            qd_start,
                            joint_S_s,
                        )
                    else:
                        X_j = _calc_across_mobilizer_transform(
                            jtype,
                            joint_axis,
                            qd_start,
                            lin_axis_count,
                            ang_axis_count,
                            joint_q,
                            q_start,
                        )
                        X_wc = _compose_child_body_transform(
                            X_wpj,
                            X_j,
                            joint_X_c[joint],
                            joint_X_c_identity[joint],
                        )
                        v_PB_W, A_PB_W = _calc_mobilizer_velocity_and_bias_body_world(
                            jtype,
                            joint_axis,
                            lin_axis_count,
                            ang_axis_count,
                            X_wpj,
                            X_j,
                            joint_X_c[joint],
                            joint_X_c_identity[joint],
                            body_com[child],
                            joint_q,
                            q_start,
                            joint_qd,
                            qd_start,
                            joint_S_s,
                        )
                    body_q[child] = X_wc

                    v_s = v_PB_W
                    a_s = A_PB_W
                    if parent >= 0:
                        v_parent_s = body_v_s[parent]
                        a_parent_s = body_a_s[parent]
                        p_parent = wp.transform_point(body_q[parent], body_com[parent])
                        p_child = wp.transform_point(X_wc, body_com[child])
                        p_PB_W = p_child - p_parent
                        v_s = _compose_velocity(v_parent_s, p_PB_W, v_PB_W)
                        a_s = _compose_acceleration(a_parent_s, v_parent_s, p_PB_W, v_PB_W, A_PB_W)

                    body_v_s[child] = v_s
                    body_a_s[child] = a_s

                slot = slot + stride

            sync_values = wp.tile_zeros((tile_size,), dtype=wp.int32, storage="shared")
            sync_values[tid] = wp.int32(0)
            _ = wp.tile_sum(sync_values)

    return _eval_rigid_id_tiled_articulations


@wp.kernel
def _eval_rigid_body_dynamics_parallel(
    joint_child: wp.array(dtype=int),
    body_inertia: wp.array(dtype=wp.mat33),
    body_mass: wp.array(dtype=wp.float32),
    body_q: wp.array(dtype=wp.transform),
    body_world: wp.array(dtype=wp.int32),
    gravity: wp.array(dtype=wp.vec3),
    body_gravity_scale: wp.array(dtype=wp.float32),
    body_I_s: wp.array(dtype=wp.spatial_matrix),
    body_v_s: wp.array(dtype=wp.spatial_vector),
    body_f_s: wp.array(dtype=wp.spatial_vector),
    body_a_s: wp.array(dtype=wp.spatial_vector),
):
    joint = wp.tid()
    child = joint_child[joint]
    if child < 0:
        return

    X_wc = body_q[child]
    v_s = body_v_s[child]
    a_s = body_a_s[child]
    mass = body_mass[child]
    body_inertia_d = body_inertia[child]
    world_idx = body_world[child]
    # a scale of 0 removes the body's weight from the dynamics: the plant compensates its own
    # gravity, the way a controller with gravity compensation does (MuJoCo's per-body gravcomp)
    world_g = gravity[wp.max(world_idx, 0)] * body_gravity_scale[child]

    I_s = _spatial_inertia_com_world(X_wc, body_inertia_d, mass)
    f_b_s = I_s * a_s + _dynamic_bias_force_com_world(X_wc, body_inertia_d, v_s)
    f_g_s = _gravity_force_com_world(mass, world_g)

    body_f_s[child] = f_b_s - f_g_s
    body_I_s[child] = I_s


@wp.kernel
def _eval_rigid_jacobian_columns(
    articulation_start: wp.array(dtype=int),
    articulation_J_start: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    joint_support_mask: wp.array(dtype=wp.uint64),
    dof_local_joint_slot: wp.array(dtype=int),
    joint_S_s: wp.array(dtype=wp.spatial_vector),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_active: wp.array(dtype=int),
    J: wp.array(dtype=wp.float32),
):
    """Assemble J one (column, body) cell at a time — six contiguous rows each.

    The row-per-thread alternative (`_eval_rigid_jacobian_parallel`) has to clear
    a whole row before scattering into it, because it cannot tell which columns
    its ancestor walk will reach; that doubles the store traffic, and the scatter
    itself is divergent because neighbouring threads own joints with different
    ancestor chains. Here each thread owns one 6-row cell of one column, decides
    from a precomputed support bitmask whether the cell is structurally zero, and
    writes six *consecutive* addresses either way. Nothing is written twice, the
    walk is gone, and a warp's stores are one contiguous run.

    Requires `joint_support_mask`, so it is only valid for articulations of at
    most 64 joints; `assemble_jacobian` picks the other kernel otherwise.
    """
    art, col, slot = wp.tid()

    joint_start = articulation_start[art]
    joint_count = articulation_start[art + 1] - joint_start
    if slot >= joint_count:
        return
    articulation_dof_start = joint_qd_start[joint_start]
    if col >= joint_qd_start[joint_start + joint_count] - articulation_dof_start:
        return

    row_body = joint_child[joint_start + slot]
    if body_active[row_body] == 0:
        return

    base = articulation_J_start[art] + col * (joint_count * 6) + 6 * slot

    col_slot = dof_local_joint_slot[articulation_dof_start + col]
    supports = (joint_support_mask[joint_start + slot] >> wp.uint64(col_slot)) & wp.uint64(1)
    if supports == wp.uint64(0):
        for axis in range(6):
            J[base + axis] = wp.float32(0.0)
        return

    col_joint = joint_start + col_slot
    col_body = joint_child[col_joint]
    p_col_row = wp.transform_point(body_q[row_body], body_com[row_body]) - wp.transform_point(
        body_q[col_body], body_com[col_body]
    )
    S_Brow = _shift_velocity(joint_S_s[articulation_dof_start + col], p_col_row)
    for axis in range(6):
        J[base + axis] = wp.float32(S_Brow[axis])


@wp.kernel
def _eval_rigid_jacobian_parallel(
    articulation_start: wp.array(dtype=int),
    articulation_J_start: wp.array(dtype=int),
    joint_ancestor: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    joint_S_s: wp.array(dtype=wp.spatial_vector),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_active: wp.array(dtype=int),
    J: wp.array(dtype=wp.float32),
):
    art, joint_slot, axis = wp.tid()

    joint_start = articulation_start[art]
    joint_end = articulation_start[art + 1]
    joint_count = joint_end - joint_start
    if joint_slot >= joint_count:
        return
    # Each (joint_slot, axis) thread owns one row of the child body's block, so
    # the caller's per-body mask gates the whole row.
    if body_active[joint_child[joint_start + joint_slot]] == 0:
        return

    articulation_dof_start = joint_qd_start[joint_start]
    articulation_dof_count = joint_qd_start[joint_end] - articulation_dof_start
    J_offset = articulation_J_start[art]

    # The block is column major (see the layout note on `J`): one column's rows
    # are contiguous, so consecutive threads -- which own consecutive rows --
    # write consecutive addresses and a warp's stores coalesce. Row major
    # instead put `col_stride` between neighbouring threads' addresses, which
    # measured 13x slower on this kernel at robot_h1's shape.
    col_stride = joint_count * 6
    row_base = J_offset + joint_slot * 6 + axis

    # Clear this row before scattering into it: the ancestor walk below writes
    # only the support entries, so the rest of the row has to start at zero.
    # A (joint_slot, axis) thread owns exactly one row of the articulation's
    # block and no other thread touches it, so the clear needs no separate pass
    # -- and doing it here rather than in one costs nothing extra, since an
    # unflagged body has already returned above and keeps its stale row either
    # way.
    #
    # The whole row is cleared even though readers only ever visit the body's
    # support span (`body_cols` in dynamics.py). Clearing just the span was
    # measured and came out slightly *slower*: neighbouring threads own joints
    # with different span lengths, so the warp runs to the longest one anyway and
    # only loses the uniform store pattern. Clearing everything also keeps J
    # fully defined, which the H == JᵀMJ test relies on.
    for col in range(articulation_dof_count):
        J[row_base + col * col_stride] = wp.float32(0.0)

    # Scatter the support entries. Every thread evaluates the whole shifted
    # 6-vector and keeps one component of it, which looks like six times the
    # necessary work per (row body, column dof) pair. Specializing it -- the
    # angular rows of S_Brow = [v + w x p; w] are just S_Bc, so axis >= 3 needs
    # neither body pose nor cross product -- was measured at 356 us against
    # 184 us for this version. The `axis` branch splits every warp, and the two
    # halves then walk the ancestor chain one after the other; the redundant
    # arithmetic is far cheaper than serializing the walk.
    joint = joint_start + joint_slot
    row_body = joint_child[joint]
    p_row = wp.transform_point(body_q[row_body], body_com[row_body])
    while joint != -1:
        col_body = joint_child[joint]
        p_col = wp.transform_point(body_q[col_body], body_com[col_body])
        p_col_row = p_row - p_col
        joint_dof_start = joint_qd_start[joint]
        joint_dof_end = joint_qd_start[joint + 1]
        joint_dof_count = joint_dof_end - joint_dof_start

        for dof in range(joint_dof_count):
            col = (joint_dof_start - articulation_dof_start) + dof
            S_Bc = joint_S_s[joint_dof_start + dof]
            S_Brow = _shift_velocity(S_Bc, p_col_row)
            J[row_base + col * col_stride] = wp.float32(S_Brow[axis])

        joint = joint_ancestor[joint]


# -- Composite-rigid-body assembly of H ---------------------------------------
#
# H is the joint-space mass matrix in minimal coordinates, [ndof, ndof]: dense
# and configuration dependent (a double pendulum's off-diagonal goes as
# cos(q2)), with all of that q dependence entering through J. It is H = Jᵀ M J
# with M the spatial inertia in maximal coordinates, [6*nbodies, 6*nbodies],
# whose block b is body b's own 6x6 inertia and whose off-diagonal blocks are
# all zero -- block diagonal by construction, at any configuration, and never
# materialized. Do not read M's block structure as decoupling an articulation.
#
# Forming H that way costs a 6*nbodies x ndof Jacobian product per articulation;
# CRB gets the same matrix in O(nbodies + ndof * tree depth) by accumulating
# composite inertias up the tree instead.
#
# Everything is referred to a single point per articulation -- the root body's
# origin -- because spatial inertias may only be summed about a common point.
# The world origin would also serve, but a world laid out on a grid puts bodies
# tens of metres out, and the m*r^2 terms of the shift would then swamp the
# local inertia in f32. The root origin keeps r within one robot's size.
#
# A composite inertia is carried as its 10 independent parameters -- mass,
# first moment h = m*c, and the 3x3 second moment about the reference point --
# because those add across bodies, while the assembled 6x6 does not add unless
# every term is already about the same point. The 6x6 about that point is
#
#     [ m*1  -[h]x ]
#     [ [h]x    I   ]   in Newton order [linear; angular],
#
# which is what `_crb_assemble_h` applies without ever materializing it.


@wp.kernel
def _crb_body_composite_init(
    articulation_start: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    body_inertia: wp.array(dtype=wp.mat33),
    body_mass: wp.array(dtype=wp.float32),
    body_com: wp.array(dtype=wp.vec3),
    joint_S_s: wp.array(dtype=wp.spatial_vector),
    crb_mass: wp.array(dtype=wp.float32),
    crb_h: wp.array(dtype=wp.vec3),
    crb_inertia: wp.array(dtype=wp.mat33),
    dof_S_ref: wp.array(dtype=wp.spatial_vector),
):
    """Seed each joint's composite with its own body, about the articulation's
    reference point, and shift the joint's motion subspaces to that same point.
    """
    art, slot = wp.tid()
    joint_start = articulation_start[art]
    if slot >= articulation_start[art + 1] - joint_start:
        return
    joint = joint_start + slot
    child = joint_child[joint]

    zero3 = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if child < 0:
        crb_mass[joint] = wp.float32(0.0)
        crb_h[joint] = zero3
        crb_inertia[joint] = wp.mat33(
            wp.float32(0.0), wp.float32(0.0), wp.float32(0.0),
            wp.float32(0.0), wp.float32(0.0), wp.float32(0.0),
            wp.float32(0.0), wp.float32(0.0), wp.float32(0.0),
        )
        return

    root_body = joint_child[joint_start]
    p_ref = wp.transform_point(body_q[root_body], body_com[root_body])

    X_wc = body_q[child]
    p_Bcm = wp.transform_point(X_wc, body_com[child])

    mass = body_mass[child]
    I_com_W = _inertia_com_world(X_wc, body_inertia[child])
    # Offset from the reference point to this body's centre of mass.
    c = p_Bcm - p_ref
    I3 = wp.mat33(
        wp.float32(1.0), wp.float32(0.0), wp.float32(0.0),
        wp.float32(0.0), wp.float32(1.0), wp.float32(0.0),
        wp.float32(0.0), wp.float32(0.0), wp.float32(1.0),
    )
    crb_mass[joint] = mass
    crb_h[joint] = mass * c
    crb_inertia[joint] = I_com_W + mass * (wp.dot(c, c) * I3 - wp.outer(c, c))

    # joint_S_s is referred to this joint's child body COM (that is the frame
    # `_eval_rigid_jacobian_parallel` shifts from); move it to the reference
    # point so every subspace in the articulation shares one origin.
    p_BcmRef = p_ref - p_Bcm
    dof_start = joint_qd_start[joint]
    dof_end = joint_qd_start[joint + 1]
    for dof in range(dof_start, dof_end):
        dof_S_ref[dof] = _shift_velocity(joint_S_s[dof], p_BcmRef)


@wp.kernel
def _crb_accumulate(
    subtree_start: wp.array(dtype=int),
    subtree_joint: wp.array(dtype=int),
    self_mass: wp.array(dtype=wp.float32),
    self_h: wp.array(dtype=wp.vec3),
    self_inertia: wp.array(dtype=wp.mat33),
    crb_mass: wp.array(dtype=wp.float32),
    crb_h: wp.array(dtype=wp.vec3),
    crb_inertia: wp.array(dtype=wp.mat33),
):
    """Composite of each joint = the sum of its whole subtree's own inertias.

    One thread per *joint*, gathering over a subtree membership list built once
    at construction, rather than one thread per articulation walking the tree
    level by level. The level walk had to be single-threaded per articulation
    (siblings share a parent and would race), which left the whole pass running
    on `articulation_count` threads; gathering instead makes it embarrassingly
    parallel, and the fixed list order keeps the sum bit-reproducible.

    The seeds arrive in separate `self_*` arrays because a gather cannot
    accumulate in place.
    """
    joint = wp.tid()
    m = wp.float32(0.0)
    h = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    inertia = wp.mat33(
        wp.float32(0.0), wp.float32(0.0), wp.float32(0.0),
        wp.float32(0.0), wp.float32(0.0), wp.float32(0.0),
        wp.float32(0.0), wp.float32(0.0), wp.float32(0.0),
    )
    for k in range(subtree_start[joint], subtree_start[joint + 1]):
        d = subtree_joint[k]
        m += self_mass[d]
        h += self_h[d]
        inertia += self_inertia[d]
    crb_mass[joint] = m
    crb_h[joint] = h
    crb_inertia[joint] = inertia


@wp.kernel
def _crb_assemble_h(
    articulation_dof_start: wp.array(dtype=wp.int32),
    articulation_j_cols: wp.array(dtype=wp.int32),
    articulation_h_start: wp.array(dtype=wp.int32),
    dof_joint_index: wp.array(dtype=wp.int32),
    joint_ancestor: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    dof_S_ref: wp.array(dtype=wp.spatial_vector),
    crb_mass: wp.array(dtype=wp.float32),
    crb_h: wp.array(dtype=wp.vec3),
    crb_inertia: wp.array(dtype=wp.mat33),
    h: wp.array(dtype=wp.float32),
):
    """H[i, j] = S_jᵀ I^c_{body(i)} S_i for every j in i's support.

    One thread per (articulation, env-local dof i). Thread i owns the whole
    column of pairs (i, j) with j an ancestor dof, plus the pairs inside i's own
    joint with j <= i, so every unordered pair is written exactly once and the
    entries outside the support pattern keep the zero `h` arrives with.
    """
    art, i_local = wp.tid()
    n = articulation_j_cols[art]
    if i_local >= n:
        return
    dof_start = articulation_dof_start[art]
    i = dof_start + i_local

    S_i = dof_S_ref[i]
    w_i = _ang(S_i)
    v_i = _lin(S_i)

    joint_i = dof_joint_index[i]
    I_c = crb_inertia[joint_i]
    h_c = crb_h[joint_i]
    m_c = crb_mass[joint_i]

    # F = I^c S_i, with I^c the 6x6 about the reference point.
    tau = I_c @ w_i + wp.cross(h_c, v_i)
    force = m_c * v_i - wp.cross(h_c, w_i)

    h_start = articulation_h_start[art]
    joint = joint_i
    own_joint = int(1)
    while joint >= 0:
        d0 = joint_qd_start[joint]
        d1 = joint_qd_start[joint + 1]
        for d in range(d0, d1):
            j_local = d - dof_start
            # Siblings inside i's own joint would otherwise be written by both
            # threads; the deeper index takes them.
            if own_joint == 0 or j_local <= i_local:
                S_j = dof_S_ref[d]
                value = wp.dot(_ang(S_j), tau) + wp.dot(_lin(S_j), force)
                h[h_start + i_local * n + j_local] = value
                if j_local != i_local:
                    h[h_start + j_local * n + i_local] = value
        own_joint = int(0)
        joint = joint_ancestor[joint]


class FreeMotion:
    """Standalone free-motion calculation for articulated models.

    Takes a `newton.Model` and steps a `newton.State`/`newton.Control` directly:
    inputs and outputs are in Newton's own convention throughout, so a FREE or
    DISTANCE joint's DOFs are `[v_com; w]` in the joint parent-anchor basis and
    every spatial buffer is `[linear; angular]` about the body COM. Nothing is
    converted on the way in.
    """

    def __init__(self, model):
        if int(model.joint_count) <= 0 or int(model.joint_dof_count) <= 0:
            raise ValueError("FreeMotion requires a model with articulated joint DOFs.")
        check_supported_topology(model)

        self.model = model
        self._compute_articulation_indices(model)
        self.rigid_tile_size = max(32, int(self.max_articulation_level_width))
        self._rigid_id_tiled = _make_eval_rigid_id_tiled_articulations(
            int(self.rigid_tile_size)
        )
        self._rigid_tau_tiled = _make_eval_rigid_tau_no_drives_tiled(
            int(self.rigid_tile_size)
        )
        self._build_dof_maps(model)
        self._allocate_buffers(model)

    @property
    def device(self):
        """Return the Warp device that owns the free-motion work buffers."""
        return self.model.device

    def _compute_articulation_indices(self, model) -> None:
        self.max_articulation_level_count = 0
        self.max_articulation_level_width = 0
        self.max_articulation_joint_count = 0
        self.max_articulation_j_cols = 0

        self.J_size = 0
        self.H_size = 0

        articulation_J_start = []
        articulation_H_start = []
        articulation_H_rows = []
        articulation_J_rows = []
        articulation_J_cols = []
        articulation_dof_start = []
        articulation_level_lists = []

        articulation_start = model.articulation_start.numpy()
        joint_parent = model.joint_parent.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        joint_ancestor = model.joint_ancestor.numpy()

        # Articulation-local dof span supporting each joint's child body: the
        # dofs of that joint and of its ancestors. Every other column of the
        # body's 6-row strip of J is structurally zero, so this is both the range
        # the assembly kernel has to clear and the range readers have to visit.
        joint_support_lo = np.zeros(max(int(model.joint_count), 1), dtype=np.int32)
        joint_support_count = np.zeros(max(int(model.joint_count), 1), dtype=np.int32)

        # Support of each joint's child body as a bitmask over the articulation's
        # *local joint slots*, plus the local slot each dof belongs to. Together
        # they answer "does dof c move body b" in two loads and no tree walk,
        # which is what lets the column-per-thread assembly below stay uniform.
        # Only defined for articulations of at most 64 joints; wider ones fall
        # back to the ancestor-walking kernel.
        joint_support_mask = np.zeros(max(int(model.joint_count), 1), dtype=np.uint64)
        dof_local_joint_slot = np.zeros(max(int(model.joint_dof_count), 1), dtype=np.int32)
        self.support_masks_valid = True

        for art in range(int(model.articulation_count)):
            first_joint = int(articulation_start[art])
            last_joint = int(articulation_start[art + 1])
            joint_count = last_joint - first_joint
            first_dof = int(joint_qd_start[first_joint])
            last_dof = int(joint_qd_start[last_joint])
            dof_count = last_dof - first_dof

            articulation_J_start.append(self.J_size)
            articulation_H_start.append(self.H_size)
            articulation_H_rows.append(dof_count)
            articulation_J_rows.append(joint_count * 6)
            articulation_J_cols.append(dof_count)
            articulation_dof_start.append(first_dof)

            self.max_articulation_joint_count = max(self.max_articulation_joint_count, joint_count)
            self.max_articulation_j_cols = max(self.max_articulation_j_cols, dof_count)

            if joint_count > 64:
                self.support_masks_valid = False

            for joint in range(first_joint, last_joint):
                lo, hi = last_dof, first_dof - 1
                mask = np.uint64(0)
                walk = joint
                while walk != -1:
                    lo = min(lo, int(joint_qd_start[walk]))
                    hi = max(hi, int(joint_qd_start[walk + 1]) - 1)
                    slot = walk - first_joint
                    if 0 <= slot < 64:
                        mask |= np.uint64(1) << np.uint64(slot)
                    walk = int(joint_ancestor[walk])
                joint_support_lo[joint] = lo - first_dof
                joint_support_count[joint] = max(hi - lo + 1, 0)
                joint_support_mask[joint] = mask
                for dof in range(int(joint_qd_start[joint]), int(joint_qd_start[joint + 1])):
                    dof_local_joint_slot[dof] = joint - first_joint

            local_children = [[] for _ in range(joint_count)]
            local_depth = [-1] * joint_count
            queue = []
            for joint in range(first_joint, last_joint):
                parent_joint = int(joint_parent[joint])
                local_joint = joint - first_joint
                if parent_joint < first_joint or parent_joint >= last_joint:
                    local_depth[local_joint] = 0
                    queue.append(local_joint)
                else:
                    local_children[parent_joint - first_joint].append(local_joint)

            q_head = 0
            while q_head < len(queue):
                local_joint = queue[q_head]
                q_head += 1
                for child_local in local_children[local_joint]:
                    local_depth[child_local] = local_depth[local_joint] + 1
                    queue.append(child_local)

            level_count = max(local_depth) + 1 if local_depth else 0
            level_lists = [[] for _ in range(level_count)]
            for local_joint, depth in enumerate(local_depth):
                level_lists[depth].append(first_joint + local_joint)
            articulation_level_lists.append(level_lists)
            self.max_articulation_level_count = max(self.max_articulation_level_count, level_count)
            for joints_at_level in level_lists:
                self.max_articulation_level_width = max(
                    self.max_articulation_level_width,
                    len(joints_at_level),
                )

            self.J_size += 6 * joint_count * dof_count
            self.H_size += dof_count * dof_count

        self.max_articulation_level_count = max(self.max_articulation_level_count, 1)
        self.max_articulation_level_width = max(self.max_articulation_level_width, 1)
        self.max_articulation_joint_count = max(self.max_articulation_joint_count, 1)
        self.max_articulation_j_cols = max(self.max_articulation_j_cols, 1)

        self.articulation_J_start = wp.array(articulation_J_start, dtype=wp.int32, device=model.device)
        self.articulation_H_start = wp.array(articulation_H_start, dtype=wp.int32, device=model.device)
        self.articulation_H_rows = wp.array(articulation_H_rows, dtype=wp.int32, device=model.device)
        # Rows of J per articulation (6 per body). No kernel reads this any more --
        # tests/test_dynamics_matrix.py uses it to reshape J when checking H == JᵀMJ.
        self.articulation_J_rows = wp.array(articulation_J_rows, dtype=wp.int32, device=model.device)
        self.articulation_J_cols = wp.array(articulation_J_cols, dtype=wp.int32, device=model.device)
        self.articulation_dof_start = wp.array(articulation_dof_start, dtype=wp.int32, device=model.device)
        # Articulation -> world index, for kernels reading per-world arrays
        # (the momentum kernel's dt_world). Worlds are homogeneous, so they
        # partition the DOF range uniformly; clamped so a zero-DOF
        # articulation at a world boundary still indexes a valid entry.
        num_envs = max(int(getattr(model, "world_count", 1)), 1)
        dof_per_env = max(int(model.joint_dof_count) // num_envs, 1)
        self.articulation_env = wp.array(
            [min(ds // dof_per_env, num_envs - 1) for ds in articulation_dof_start],
            dtype=wp.int32,
            device=model.device,
        )
        self.joint_support_mask = wp.array(joint_support_mask, dtype=wp.uint64, device=model.device)
        self.dof_local_joint_slot = wp.array(
            dof_local_joint_slot, dtype=wp.int32, device=model.device
        )
        # `setup_body_dof_mappings` uses these on the host to narrow each body's
        # J block to its support; no kernel reads them.
        self.joint_support_lo_np = joint_support_lo
        self.joint_support_count_np = joint_support_count

        level_index = np.full(
            int(model.articulation_count) * self.max_articulation_level_count * self.max_articulation_level_width,
            -1,
            dtype=np.int32,
        )
        for art, level_lists in enumerate(articulation_level_lists):
            for level, joints_at_level in enumerate(level_lists):
                base = (art * self.max_articulation_level_count + level) * self.max_articulation_level_width
                level_index[base : base + len(joints_at_level)] = joints_at_level
        self.articulation_level_joint_index = wp.array(level_index, dtype=wp.int32, device=model.device)
        self._build_crb_subtrees(model)

    def _build_crb_subtrees(self, model) -> None:
        """CSR membership lists of every joint's subtree, for `_crb_accumulate`.

        `subtree_joint[subtree_start[j] : subtree_start[j+1]]` lists j itself
        and every joint below it, so a composite inertia is one gather instead
        of a level-by-level accumulation up the tree. Total length is
        `sum over joints of (depth + 1)` — a few hundred entries per
        articulation, ~4 bytes each.

        Built ancestor-chain-first so each joint's list is in ascending joint
        order, which is what makes the gathered sum reproducible.
        """
        joint_ancestor = np.asarray(model.joint_ancestor.numpy(), dtype=np.int64).reshape(-1)
        joint_count = int(model.joint_count)

        # Every (ancestor-or-self, joint) pair, one chain level per pass. Bounded
        # by tree depth, so this is a handful of vector ops however many
        # environments the model replicates to.
        owners: list[np.ndarray] = []
        members: list[np.ndarray] = []
        node = np.arange(joint_count, dtype=np.int64)
        live = np.arange(joint_count, dtype=np.int64)
        while node.size:
            owners.append(node)
            members.append(live)
            parent = joint_ancestor[node]
            keep = parent >= 0
            node = parent[keep]
            live = live[keep]

        owner_flat = np.concatenate(owners)
        member_flat = np.concatenate(members)
        order = np.lexsort((member_flat, owner_flat))
        owner_flat = owner_flat[order]
        member_flat = member_flat[order]

        counts = np.bincount(owner_flat, minlength=joint_count)
        start = np.zeros(joint_count + 1, dtype=np.int32)
        start[1:] = np.cumsum(counts)

        self.crb_subtree_start = wp.array(start, dtype=wp.int32, device=model.device)
        self.crb_subtree_joint = wp.array(
            member_flat.astype(np.int32), dtype=wp.int32, device=model.device
        )

    def _build_dof_maps(self, model) -> None:
        """Map each dof to its owning joint, and validate FREE/DISTANCE arity."""
        dof_count = int(model.joint_dof_count)
        joint_for_dof = np.full(dof_count, -1, dtype=np.int32)

        joint_type = model.joint_type.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        joint_dof_dim = model.joint_dof_dim.numpy()

        for joint in range(int(model.joint_count)):
            start = int(joint_qd_start[joint])
            axis_count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
            for axis in range(axis_count):
                joint_for_dof[start + axis] = joint

            free_or_distance = int(joint_type[joint]) in (
                int(newton.JointType.FREE),
                int(newton.JointType.DISTANCE),
            )
            if free_or_distance and axis_count != 6:
                raise ValueError("FREE/DISTANCE joints must have 6 velocity DOFs.")

        self.dof_joint_index = wp.array(joint_for_dof, dtype=wp.int32, device=model.device)

    def _allocate_buffers(self, model) -> None:
        self.body_gravity_scale = wp.ones(int(model.body_count), dtype=wp.float32, device=model.device)
        self.model_joint_X_c_identity = self._make_transform_identity_flags(model, "joint_X_c")

        # Articulation-packed COM-referenced Jacobian. Articulation a's block is
        # `6*joints_a` rows by `ndof_a` columns starting at
        # `articulation_J_start[a]`, stored **column major**: element (r, c) sits
        # at `+ c * 6*joints_a + r`. Body b's own 6 rows begin at
        # `body_src_row_start[b]` and step by `body_col_stride[b]` per column.
        #
        # The transpose is not cosmetic. Every producer and consumer of J walks
        # rows with the thread index and columns in an inner loop, so column
        # major is what makes their accesses coalesce; see the note in
        # `_eval_rigid_jacobian_parallel`.
        self.J = wp.zeros((self.J_size,), dtype=wp.float32, device=model.device)
        self._all_bodies_active_arr = None
        self.H = wp.zeros((self.H_size,), dtype=wp.float32, device=model.device)

        # Composite-rigid-body scratch: per joint, the 10 parameters of the
        # composite spatial inertia of its subtree about the articulation's
        # reference point; per dof, the motion subspace shifted to that point.
        # `crb_self_*` hold each joint's own body inertia about its
        # articulation's reference point; `crb_*` hold the subtree composites
        # gathered from them (see `_crb_accumulate`).
        self.crb_self_mass = wp.zeros((model.joint_count,), dtype=wp.float32, device=model.device)
        self.crb_self_h = wp.zeros((model.joint_count,), dtype=wp.vec3, device=model.device)
        self.crb_self_inertia = wp.zeros((model.joint_count,), dtype=wp.mat33, device=model.device)
        self.crb_mass = wp.zeros((model.joint_count,), dtype=wp.float32, device=model.device)
        self.crb_h = wp.zeros((model.joint_count,), dtype=wp.vec3, device=model.device)
        self.crb_inertia = wp.zeros((model.joint_count,), dtype=wp.mat33, device=model.device)
        self.dof_S_ref = wp.zeros((model.joint_dof_count,), dtype=wp.spatial_vector, device=model.device)

        self.joint_tau = wp.zeros((model.joint_dof_count,), dtype=wp.float32, device=model.device)
        self.joint_S_s = wp.empty((model.joint_dof_count,), dtype=wp.spatial_vector, device=model.device)

        self.joint_q_input = wp.zeros((model.joint_coord_count,), dtype=wp.float32, device=model.device)
        self.joint_qd_input = wp.zeros((model.joint_dof_count,), dtype=wp.float32, device=model.device)
        self.joint_f_input = wp.zeros((model.joint_dof_count,), dtype=wp.float32, device=model.device)
        # Inverse-dynamics residual r = A v0 + dt tau (Newton dof order).
        # Computed directly from inverse dynamics, no linear solve required.
        self.free_motion_joint_r = wp.zeros((model.joint_dof_count,), dtype=wp.float32, device=model.device)

        self.body_q = wp.empty((model.body_count,), dtype=wp.transform, device=model.device)
        self.body_I_s = wp.empty((model.body_count,), dtype=wp.spatial_matrix, device=model.device)
        # Zeroed, not empty: bodies that are no joint's child are never written
        # by the inverse-dynamics pass, and downstream consumers (the ICF patch
        # builder reads this as the lagged body velocity V_WB0) index bodies by
        # patch role rather than by joint.
        self.body_v_s = wp.zeros((model.body_count,), dtype=wp.spatial_vector, device=model.device)
        self.body_a_s = wp.empty((model.body_count,), dtype=wp.spatial_vector, device=model.device)
        self.body_f_s = wp.zeros((model.body_count,), dtype=wp.spatial_vector, device=model.device)
        self.body_ft_s = wp.zeros((model.body_count,), dtype=wp.spatial_vector, device=model.device)
        self.body_f_ext_s = wp.zeros((model.body_count,), dtype=wp.spatial_vector, device=model.device)

    @staticmethod
    def _make_transform_identity_flags(model, name: str) -> wp.array:
        src = getattr(model, name)
        if isinstance(src, wp.array):
            src_np = src.numpy()
        else:
            src_np = np.asarray(src)
        transforms = np.asarray(src_np, dtype=np.float32).reshape((-1, 7))
        identity = (
            (np.linalg.norm(transforms[:, 0:3], axis=1) <= 1.0e-12)
            & (np.linalg.norm(transforms[:, 3:6], axis=1) <= 1.0e-12)
            & (np.abs(transforms[:, 6] - 1.0) <= 1.0e-12)
        )
        return wp.array(identity.astype(np.int32), dtype=wp.int32, device=model.device)

    def _prepare_joint_q_input(self, state_in: newton.State) -> None:
        wp.launch(
            _copy_f32,
            dim=self.model.joint_coord_count,
            inputs=[state_in.joint_q, self.joint_q_input],
            device=self.model.device,
        )

    def _launch_rigid_id(self) -> None:
        model = self.model
        rigid_id_inputs = [
            self.articulation_level_joint_index,
            int(self.max_articulation_level_count),
            int(self.max_articulation_level_width),
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            self.joint_q_input,
            self.joint_qd_input,
            self.model.joint_axis,
            model.joint_dof_dim,
            self.body_q,
            self.model.body_com,
            self.model.joint_X_p,
            self.model.joint_X_c,
            self.model_joint_X_c_identity,
            self.joint_S_s,
            self.body_v_s,
            self.body_a_s,
        ]
        wp.launch_tiled(
            self._rigid_id_tiled,
            dim=model.articulation_count,
            block_dim=int(self.rigid_tile_size),
            inputs=rigid_id_inputs,
            device=model.device,
        )

    def forward_kinematics(self, state: newton.State) -> None:
        """Write `state.body_q` / `state.body_qd` from `state.joint_q` / `joint_qd`.

        The same articulation-level-parallel sweep `_launch_rigid_id` runs, with
        the pose and spatial-velocity outputs pointed at the caller's state
        instead of this object's buffers, and no dynamics pass behind it. Newton
        defines `body_qd` as the COM twist in world axes, which is exactly
        `body_v_s`, so nothing is converted.

        Equivalent to `newton.eval_fk(model, state.joint_q, state.joint_qd,
        state)` -- and measurably cheaper, because upstream's kernel walks a
        whole articulation on one thread while this one walks it a level at a
        time across a block.

        This also writes `joint_S_s` and `body_a_s`. The adaptive solver can
        reuse all four outputs for the immediately following dynamics pass.
        """
        model = self.model
        wp.launch_tiled(
            self._rigid_id_tiled,
            dim=model.articulation_count,
            block_dim=int(self.rigid_tile_size),
            inputs=[
                self.articulation_level_joint_index,
                int(self.max_articulation_level_count),
                int(self.max_articulation_level_width),
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                state.joint_q,
                state.joint_qd,
                model.joint_axis,
                model.joint_dof_dim,
                state.body_q,
                model.body_com,
                model.joint_X_p,
                model.joint_X_c,
                self.model_joint_X_c_identity,
                self.joint_S_s,
                state.body_qd,
                self.body_a_s,
            ],
            device=model.device,
        )

    def _launch_rigid_body_dynamics(self) -> None:
        model = self.model
        wp.launch(
            _eval_rigid_body_dynamics_parallel,
            dim=model.joint_count,
            inputs=[
                model.joint_child,
                self.model.body_inertia,
                self.model.body_mass,
                self.body_q,
                model.body_world,
                self.model.gravity,
                self.body_gravity_scale,
                self.body_I_s,
                self.body_v_s,
                self.body_f_s,
                self.body_a_s,
            ],
            device=model.device,
        )

    def set_body_gravity_scale(self, scale) -> None:
        """Per-body gravity scale, 1 = full weight, 0 = the body's weight is compensated.

        `scale` is a sequence or array of length `model.body_count`. Read by every free-motion
        evaluation, so it can be set after construction and changed between steps."""
        arr = np.asarray(scale, dtype=np.float32).reshape(-1)
        if arr.shape[0] != int(self.model.body_count):
            raise ValueError(f"expected {int(self.model.body_count)} body scales, got {arr.shape[0]}")
        self.body_gravity_scale.assign(arr)

    def assemble_jacobian(self, *, body_active=None) -> None:
        """Fill `self.J` with the per-body 6 x nv COM-referenced Jacobians.

        `J` feeds nothing inside free motion — the momentum comes from inverse
        dynamics and `H` from the composite-rigid-body pass — so it is assembled
        separately from `_assemble_articulation_matrices` and a caller that needs
        it for only some bodies can say so.

        With `body_active` (a per-body int mask), rows of bodies flagged 0 are
        neither re-zeroed nor rebuilt, and hold stale values afterwards. The ICF
        pipeline passes its contact mask here, so a step whose environments are
        all contact-free assembles no Jacobian at all.

        The assembly kernel clears each row it is about to scatter into, so
        there is no separate zeroing pass and no need for the caller to hand
        over the row offsets that one used.
        """
        model = self.model
        if body_active is None:
            body_active = self._all_bodies_active()
        if self.support_masks_valid:
            wp.launch(
                _eval_rigid_jacobian_columns,
                dim=(
                    model.articulation_count,
                    self.max_articulation_j_cols,
                    self.max_articulation_joint_count,
                ),
                inputs=[
                    model.articulation_start,
                    self.articulation_J_start,
                    model.joint_child,
                    model.joint_qd_start,
                    self.joint_support_mask,
                    self.dof_local_joint_slot,
                    self.joint_S_s,
                    self.body_q,
                    self.model.body_com,
                    body_active,
                ],
                outputs=[self.J],
                device=model.device,
            )
            return
        wp.launch(
            _eval_rigid_jacobian_parallel,
            dim=(model.articulation_count, self.max_articulation_joint_count, 6),
            inputs=[
                model.articulation_start,
                self.articulation_J_start,
                model.joint_ancestor,
                model.joint_child,
                model.joint_qd_start,
                self.joint_S_s,
                self.body_q,
                self.model.body_com,
                body_active,
            ],
            outputs=[self.J],
            device=model.device,
        )

    def _all_bodies_active(self) -> wp.array:
        """An all-ones body mask, for the unmasked `assemble_jacobian` path."""
        if self._all_bodies_active_arr is None:
            self._all_bodies_active_arr = wp.full(
                (self.model.body_count,), 1, dtype=int, device=self.model.device
            )
        return self._all_bodies_active_arr

    def _assemble_articulation_matrices(self, *, assemble_jacobian: bool = True) -> None:
        model = self.model
        self.H.zero_()
        if assemble_jacobian:
            self.assemble_jacobian()

        # H by composite rigid body, not by multiplying J out: seed each
        # joint's composite with its own body, sum up the tree, then contract
        # against the motion subspaces over each dof's support.
        wp.launch(
            _crb_body_composite_init,
            dim=(model.articulation_count, self.max_articulation_joint_count),
            inputs=[
                model.articulation_start,
                model.joint_child,
                model.joint_qd_start,
                self.body_q,
                self.model.body_inertia,
                self.model.body_mass,
                self.model.body_com,
                self.joint_S_s,
            ],
            outputs=[
                self.crb_self_mass,
                self.crb_self_h,
                self.crb_self_inertia,
                self.dof_S_ref,
            ],
            device=model.device,
        )
        wp.launch(
            _crb_accumulate,
            dim=model.joint_count,
            inputs=[
                self.crb_subtree_start,
                self.crb_subtree_joint,
                self.crb_self_mass,
                self.crb_self_h,
                self.crb_self_inertia,
            ],
            outputs=[self.crb_mass, self.crb_h, self.crb_inertia],
            device=model.device,
        )
        wp.launch(
            _crb_assemble_h,
            dim=(model.articulation_count, self.max_articulation_j_cols),
            inputs=[
                self.articulation_dof_start,
                self.articulation_J_cols,
                self.articulation_H_start,
                self.dof_joint_index,
                model.joint_ancestor,
                model.joint_qd_start,
                self.dof_S_ref,
                self.crb_mass,
                self.crb_h,
                self.crb_inertia,
            ],
            outputs=[self.H],
            device=model.device,
        )

    def _snapshot_inputs(self, state_in: newton.State, control) -> None:
        """Copy the step's velocity/force inputs into free-motion work buffers."""
        model = self.model

        # Both snapshots are joint_dof_count long and neither reads the other,
        # so they go in one launch (see copy_many: these are launch-bound).
        joint_f = None if control is None else getattr(control, "joint_f", None)
        if joint_f is None:
            self.joint_f_input.zero_()

        snapshots = []
        if state_in.joint_qd is not self.joint_qd_input:
            snapshots.append((state_in.joint_qd, self.joint_qd_input))
        if joint_f is not None and joint_f is not self.joint_f_input:
            snapshots.append((joint_f, self.joint_f_input))
        if len(snapshots) == 1:
            src, dst = snapshots[0]
            wp.launch(_copy_f32, dim=model.joint_dof_count, inputs=[src, dst], device=model.device)
        elif snapshots:
            copy_many(*snapshots)

        body_f = getattr(state_in, "body_f", None)
        if not int(model.body_count) or body_f is None:
            self.body_f_ext_s.zero_()
        elif body_f is self.body_f_ext_s:
            return
        elif body_f.dtype == wp.spatial_vector:
            wp.copy(dest=self.body_f_ext_s, src=body_f)
        else:
            raise TypeError("state.body_f must have dtype wp.spatial_vector.")

    def _compute_core(
        self,
        state_in: newton.State,
        dt: wp.array,
        *,
        assemble_jacobian: bool,
        kinematics_ready: bool,
    ) -> None:
        """Run the free-motion sweep off the snapshotted inputs.

        Inputs at this layer are `joint_qd_input` and `joint_f_input`; spatial
        buffers are `[linear; angular]` about each body's COM, in W.
        """
        model = self.model
        # Forces and the PD position snapshot are needed even after FK.
        zero_many(self.body_f_s, self.body_ft_s)
        self._prepare_joint_q_input(state_in)
        if not kinematics_ready:
            self._launch_rigid_id()
        self._launch_rigid_body_dynamics()

        wp.launch_tiled(
            self._rigid_tau_tiled,
            dim=model.articulation_count,
            block_dim=int(self.rigid_tile_size),
            inputs=[
                self.articulation_level_joint_index,
                int(self.max_articulation_level_count),
                int(self.max_articulation_level_width),
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_qd_start,
                model.joint_dof_dim,
                self.joint_f_input,
                self.joint_S_s,
                self.body_q,
                self.model.body_com,
                self.body_f_s,
                self.body_f_ext_s,
                self.body_ft_s,
                self.joint_tau,
            ],
            device=model.device,
        )

        self._assemble_articulation_matrices(assemble_jacobian=assemble_jacobian)

        # Inverse-dynamics residual r = A v0 + dt tau. Needs only the assembled
        # H and tau, so no linear solve.
        wp.launch(
            _assemble_free_motion_momentum_kernel,
            dim=(model.articulation_count, int(self.max_articulation_j_cols)),
            inputs=[
                self.articulation_H_start,
                self.articulation_H_rows,
                self.articulation_dof_start,
                self.articulation_env,
                self.H,
                self.model.joint_armature,
                self.joint_qd_input,
                self.joint_tau,
                dt,
                self.free_motion_joint_r,
            ],
            device=model.device,
        )

    def refresh_momentum(self, dt: wp.array) -> None:
        """Rebuild `free_motion_joint_r` at a new per-world dt, nothing else.

        Valid only while the state and control that produced the last
        `compute()` still stand: r = A v0 + dt*tau is the single free-motion
        output that depends on dt, so a re-solve at a different step size from
        the SAME state (the step-doubling full/first-half pair) needs only this
        one launch, not a rebuild of H, tau or the Jacobians.
        """
        model = self.model
        wp.launch(
            _assemble_free_motion_momentum_kernel,
            dim=(model.articulation_count, int(self.max_articulation_j_cols)),
            inputs=[
                self.articulation_H_start,
                self.articulation_H_rows,
                self.articulation_dof_start,
                self.articulation_env,
                self.H,
                self.model.joint_armature,
                self.joint_qd_input,
                self.joint_tau,
                dt,
                self.free_motion_joint_r,
            ],
            device=model.device,
        )

    def compute(
        self,
        state_in: newton.State,
        control: newton.Control | None,
        dt: wp.array,
        *,
        assemble_jacobian: bool = True,
        kinematics_ready: bool = False,
    ) -> None:
        """Compute free motion from a Newton state/control.

        `dt` is a per-world f32 device array (one entry per world).
        `kinematics_ready` requires a just-completed `forward_kinematics`
        on unchanged joints and this object's body buffers.

        Produces the residual `free_motion_joint_r = A v0 + dt*tau`, the only
        momentum input the ICF objective takes. No velocity is solved for here,
        for any environment.

        Outputs are read off this object's buffers (`free_motion_joint_r`, `H`,
        `J`), not returned: every consumer already reads them by name.
        """
        if getattr(state_in, "requires_grad", False):
            raise NotImplementedError("FreeMotion does not support grad states.")
        if kinematics_ready and (state_in.body_q is not self.body_q or state_in.body_qd is not self.body_v_s):
            raise ValueError("Reusing kinematics requires shared free-motion body buffers.")

        self._snapshot_inputs(state_in, control)
        self._compute_core(state_in, dt, assemble_jacobian=assemble_jacobian, kinematics_ready=kinematics_ready)
