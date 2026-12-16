"""Host-side index maps derived once from a `newton.Model`.

Every map here is NumPy work done at construction and uploaded as a `wp.array`;
nothing in this module launches a kernel or runs per step. It exists because
the same *kind* of computation used to live in three places -- a
`_build_dof_maps` on `FreeMotion`, a differently-behaved `_build_dof_maps` on a
mixin inside the linear-algebra module, and a `setup_body_dof_mappings` that
mutated eight attributes onto whatever object it was handed.

Each builder now takes a model and returns a frozen struct.

Frames/units follow `docs/icf.md`: Jacobian rows are in Newton's spatial order
at the body COM (translational 3, then angular 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

from icf_warp.model_types import dof_has_authored_limit, dof_has_authored_velocity_limit


@dataclass(frozen=True)
class DofIndexMaps:
    """Per-DOF maps into the model's coordinate, target and limit arrays."""

    dof_coord_index: wp.array   # int [ndof]: dof -> generalized coordinate, -1 if none
    limit_supported: wp.array   # int [ndof]: 1 iff this dof has a scalar
    #   generalized coordinate whose rate is this dof, so the per-dof diagonal
    #   limit term is *exact* for it. Not "a limit was authored" -- see
    #   `dof_index_maps` for why the two are different questions.


@dataclass(frozen=True)
class BodyDofMaps:
    """Where each body's 6 x nv Jacobian block lives inside the packed `J`."""

    body_src_row_start: wp.array
    body_local_dof_start: wp.array
    body_cols: wp.array
    body_col_stride: wp.array
    max_articulations_per_env: int
    env_articulation_ids: wp.array
    env_articulation_count: wp.array
    articulation_local_dof_start: wp.array


@dataclass(frozen=True)
class Layout:
    """The per-environment sizes every stage is dimensioned by."""

    num_envs: int
    body_count: int
    bodies_per_env: int
    dof_count: int
    dof_per_env: int
    device: object

    @classmethod
    def of(cls, model) -> Layout:
        num_envs = max(int(getattr(model, "world_count", 1)), 1)
        body_count = int(model.body_count)
        dof_count = int(model.joint_dof_count)
        return cls(
            num_envs=num_envs,
            body_count=body_count,
            bodies_per_env=body_count // num_envs,
            dof_count=dof_count,
            dof_per_env=dof_count // num_envs,
            device=model.device,
        )


def dof_index_maps(model, device) -> DofIndexMaps:
    dof_count = int(model.joint_dof_count)
    dof_coord_index = np.full(dof_count, -1, dtype=np.int32)
    limit_supported = np.zeros(dof_count, dtype=np.int32)

    joint_type = model.joint_type.numpy()
    joint_q_start = model.joint_q_start.numpy()
    joint_qd_start = model.joint_qd_start.numpy()
    joint_dof_dim = model.joint_dof_dim.numpy()
    supported_types = {
        int(newton.JointType.PRISMATIC),
        int(newton.JointType.REVOLUTE),
        int(newton.JointType.D6),
    }

    for joint_idx, jtype in enumerate(joint_type):
        dof_start = int(joint_qd_start[joint_idx])
        if int(jtype) not in supported_types:
            continue
        coord_start = int(joint_q_start[joint_idx])
        axis_count = int(joint_dof_dim[joint_idx, 0] + joint_dof_dim[joint_idx, 1])
        coord_count = int(joint_q_start[joint_idx + 1]) - coord_start

        # A diagonal per-dof limit is exact exactly when each dof *is* the rate
        # of its own scalar coordinate. Gate on that property rather than on the
        # joint-type list, so a joint type added later cannot silently inherit a
        # limit term that no longer applies to it.
        #
        # It holds for all three types above, multi-axis D6 included: Newton's
        # `transform_2d_rotational_axes` / `transform_3d_rotational_axes` return
        # the axes for which `w = sum_i axis_i(q) * qd_i`, so `qd_i` is exactly
        # `d/dt q_i` there too. It does *not* hold for BALL (quaternion
        # coordinate, `joint_qd` is w) or DISTANCE (the limit is on ||p||),
        # which is why `model_support` refuses those rather than approximating
        # them here.
        coords_are_per_dof = coord_count == axis_count

        for axis in range(axis_count):
            dof = dof_start + axis
            if 0 <= dof < dof_count:
                dof_coord_index[dof] = coord_start + axis
                if coords_are_per_dof:
                    limit_supported[dof] = 1

    return DofIndexMaps(
        dof_coord_index=wp.array(dof_coord_index, dtype=int, device=device),
        limit_supported=wp.array(limit_supported, dtype=int, device=device),
    )


def model_can_have_pd_terms(model) -> bool:
    mode_none = int(newton.JointTargetMode.NONE)
    target_mode = np.asarray(model.joint_target_mode.numpy(), dtype=np.int64).reshape(-1)
    target_ke = np.asarray(model.joint_target_ke.numpy(), dtype=np.float64).reshape(-1)
    target_kd = np.asarray(model.joint_target_kd.numpy(), dtype=np.float64).reshape(-1)
    count = min(target_mode.size, target_ke.size, target_kd.size)
    if count <= 0:
        return False
    active = (target_mode[:count] != mode_none) & (
        (target_ke[:count] > 0.0) | (target_kd[:count] > 0.0)
    )
    return bool(np.any(active))


def model_can_have_limit_terms(model, limit_supported: wp.array) -> bool:
    limit_supported = np.asarray(limit_supported.numpy(), dtype=np.int64).reshape(-1)
    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float64).reshape(-1)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float64).reshape(-1)
    ke = np.asarray(model.joint_limit_ke.numpy(), dtype=np.float64).reshape(-1)
    count = min(limit_supported.size, lower.size, upper.size, ke.size)
    if count <= 0:
        return False
    active = (
        (limit_supported[:count] != 0)
        & (ke[:count] > 0.0)
        & dof_has_authored_limit(lower[:count], upper[:count])
    )
    return bool(np.any(active))


def model_can_have_velocity_limit_terms(model, limit_supported: wp.array) -> bool:
    """Whether any dof carries an authored `joint_velocity_limit`.

    Separate from `model_can_have_limit_terms` because the two arm the kernel
    for different reasons and a model may have either without the other: a
    velocity limit needs no coordinate, no `joint_limit_ke` and no position
    range, only a dof whose `v` is its own scalar rate (`limit_supported`).
    Kept as its own gate so a velocity-limit-only model still launches the
    kernel, and a model with neither still skips it.
    """
    velocity_limit = getattr(model, "joint_velocity_limit", None)
    if velocity_limit is None:
        return False
    limit_supported = np.asarray(limit_supported.numpy(), dtype=np.int64).reshape(-1)
    vmax = np.asarray(velocity_limit.numpy(), dtype=np.float64).reshape(-1)
    count = min(limit_supported.size, vmax.size)
    if count <= 0:
        return False
    active = (limit_supported[:count] != 0) & dof_has_authored_velocity_limit(vmax[:count])
    return bool(np.any(active))


def body_dof_maps(model, free_motion, layout) -> BodyDofMaps:
    """Body/articulation -> per-env DOF-block index maps.

    These are what let the constraint kernels read each body's 6 x nv
    COM-referenced Jacobian block in place out of free motion's column-major
    packed `J`, with no expanded per-body copy.
    """
    body_src_row_start_np = np.full(layout.body_count, -1, dtype=np.int32)
    body_dof_start_np = np.zeros(layout.body_count, dtype=np.int32)
    body_cols_np = np.zeros(layout.body_count, dtype=np.int32)
    body_col_stride_np = np.zeros(layout.body_count, dtype=np.int32)

    articulation_start = model.articulation_start.numpy()
    articulation_j_start = free_motion.articulation_J_start.numpy()
    articulation_dof_start = free_motion.articulation_dof_start.numpy()
    joint_child = model.joint_child.numpy()
    # Free motion owns J's layout, so it also owns the per-joint support span
    # that layout is narrowed to; recomputing it here would be a second copy of
    # the same ancestor walk, free to drift.
    support_lo = free_motion.joint_support_lo_np
    support_count = free_motion.joint_support_count_np

    for art_idx in range(int(model.articulation_count)):
        first_joint = int(articulation_start[art_idx])
        last_joint = int(articulation_start[art_idx + 1])
        dof_start = int(articulation_dof_start[art_idx])
        j_start = int(articulation_j_start[art_idx])

        # J is column major within an articulation block, so a body's 6 rows are
        # 6 *consecutive* elements of each column and successive columns are one
        # articulation's full row count apart.
        col_stride = 6 * (last_joint - first_joint)
        for local_joint_idx in range(last_joint - first_joint):
            joint_idx = first_joint + local_joint_idx
            body = int(joint_child[joint_idx])

            # A body's block is narrowed to the dofs that actually support it —
            # its own joint's and its ancestors' — rather than the whole
            # articulation's. J is structurally zero outside that span, so every
            # reader was multiplying exact zeros: dropping them is bit-exact and
            # measured ~1.5-1.8x fewer columns on the benchmark robots (a
            # humanoid foot is moved by the root free joint and one leg, not by
            # all 25 dofs).
            lo_local = int(support_lo[joint_idx])
            count = int(support_count[joint_idx])
            if count <= 0:  # a jointless / dofless body
                continue

            body_src_row_start_np[body] = (
                j_start + 6 * local_joint_idx + lo_local * col_stride
            )
            body_dof_start_np[body] = dof_start + lo_local
            body_cols_np[body] = count
            body_col_stride_np[body] = col_stride

    body_local_dof_start_np = body_dof_start_np.copy()
    for body in range(layout.body_count):
        env = body // layout.bodies_per_env
        body_local_dof_start_np[body] -= env * layout.dof_per_env

    body_src_row_start = wp.array(body_src_row_start_np, dtype=int, device=layout.device)
    body_local_dof_start = wp.array(body_local_dof_start_np, dtype=int, device=layout.device)
    body_cols = wp.array(body_cols_np, dtype=int, device=layout.device)
    body_col_stride = wp.array(body_col_stride_np, dtype=int, device=layout.device)

    art_count = int(model.articulation_count)
    art_local_dof_start_np = np.zeros(art_count, dtype=np.int32)
    env_lists: list[list[int]] = [[] for _ in range(layout.num_envs)]
    for art_idx in range(art_count):
        dof_start = int(articulation_dof_start[art_idx])
        env = min(max(dof_start // layout.dof_per_env, 0), layout.num_envs - 1)
        art_local_dof_start_np[art_idx] = dof_start - env * layout.dof_per_env
        env_lists[env].append(art_idx)

    max_arts = max((len(v) for v in env_lists), default=1)
    max_arts = max(max_arts, 1)
    env_articulation_ids_np = np.full((layout.num_envs, max_arts), -1, dtype=np.int32)
    env_articulation_count_np = np.zeros((layout.num_envs,), dtype=np.int32)
    for env, items in enumerate(env_lists):
        env_articulation_count_np[env] = len(items)
        for slot, art_idx in enumerate(items):
            env_articulation_ids_np[env, slot] = art_idx

    max_articulations_per_env = int(max_arts)
    env_articulation_ids = wp.array(env_articulation_ids_np, dtype=int, device=layout.device)
    env_articulation_count = wp.array(env_articulation_count_np, dtype=int, device=layout.device)
    articulation_local_dof_start = wp.array(art_local_dof_start_np, dtype=int, device=layout.device)

    return BodyDofMaps(
        body_src_row_start=body_src_row_start,
        body_local_dof_start=body_local_dof_start,
        body_cols=body_cols,
        body_col_stride=body_col_stride,
        max_articulations_per_env=max_articulations_per_env,
        env_articulation_ids=env_articulation_ids,
        env_articulation_count=env_articulation_count,
        articulation_local_dof_start=articulation_local_dof_start,
    )
