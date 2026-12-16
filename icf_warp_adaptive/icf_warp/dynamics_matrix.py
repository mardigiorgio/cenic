"""Per-environment dynamics-matrix assembly.

Scatters the per-articulation joint-space mass matrix H and the armature into
`a_env`, the per-environment dynamics matrix A = H + diag(armature).

The index maps this assembly reads live in `icf_warp/model_maps.py`. None of
this is contact-model specific.

Frames/units follow `docs/icf.md`: Jacobian rows are in Newton's spatial order
at the body COM (translational 3, then angular 3).
"""

from __future__ import annotations

import warp as wp

wp.config.enable_backward = False


@wp.kernel
def _assemble_dynamics_matrix_multi_env(
    a_env: wp.array(dtype=wp.float32, ndim=3),
    h_flat: wp.array(dtype=wp.float32),
    joint_armature: wp.array(dtype=wp.float32),
    articulation_h_start: wp.array(dtype=int),
    articulation_h_rows: wp.array(dtype=int),
    env_articulation_ids: wp.array(dtype=int, ndim=2),
    env_articulation_count: wp.array(dtype=int),
    articulation_local_dof_start: wp.array(dtype=int),
    max_articulations_per_env: int,
    dof_per_env: int,
):
    env, i, j = wp.tid()
    out = wp.float32(0.0)

    count = env_articulation_count[env]
    count = min(count, max_articulations_per_env)

    for slot in range(count):
        art = env_articulation_ids[env, slot]
        if art < 0:
            continue
        rows = articulation_h_rows[art]
        local_dof_start = articulation_local_dof_start[art]
        if (
            i >= local_dof_start
            and i < local_dof_start + rows
            and j >= local_dof_start
            and j < local_dof_start + rows
        ):
            li = i - local_dof_start
            lj = j - local_dof_start
            src = articulation_h_start[art] + li * rows + lj
            out = h_flat[src]

    if i == j:
        out = out + wp.float32(joint_armature[env * dof_per_env + i])

    a_env[env, i, j] = out


@wp.kernel
def _assemble_dynamics_matrix_blocks(
    a_env: wp.array(dtype=wp.float32, ndim=3),
    h_flat: wp.array(dtype=wp.float32),
    joint_armature: wp.array(dtype=wp.float32),
    articulation_h_start: wp.array(dtype=int),
    env_articulation_ids: wp.array(dtype=int, ndim=2),
    env_articulation_count: wp.array(dtype=int),
    articulation_local_dof_start: wp.array(dtype=int),
    dof_per_env: int,
):
    # Block-shaped form of `_assemble_dynamics_matrix_multi_env` for layouts
    # whose every articulation is a 6-dof block (free bodies): one thread per
    # entry of each articulation's 6x6 block, over a zeroed `a_env`, instead
    # of one thread per N*N entry scanning every articulation. Same source
    # value and the same armature add, so entries are bit-identical.
    env, slot, e = wp.tid()
    if slot >= env_articulation_count[env]:
        return
    art = env_articulation_ids[env, slot]
    if art < 0:
        return
    li = e / 6
    lj = e - 6 * li
    start = articulation_local_dof_start[art]
    i = start + li
    j = start + lj
    out = h_flat[articulation_h_start[art] + li * 6 + lj]
    if i == j:
        out = out + wp.float32(joint_armature[env * dof_per_env + i])
    a_env[env, i, j] = out


__all__ = ["_assemble_dynamics_matrix_blocks", "_assemble_dynamics_matrix_multi_env"]
