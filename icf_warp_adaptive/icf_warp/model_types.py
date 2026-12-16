"""Model-reading helpers.

Everything the solver consumes from outside is a Newton object: `SolverICF`
takes a `newton.Model` and steps `newton.State`/`newton.Control`/
`newton.Contacts` directly, reading their arrays in place. There is no model,
state, control or contact container of our own wrapping them, and no
convention conversion at the step boundary -- every stage below works in
Newton's `[v_com; w]` layout, so a `newton.State` goes straight to
`FreeMotion`, `IcfContactPatches` and `IcfContactSolve`.

What lives here is the small amount of shape the solver needs on top of that:
`resolve_joint_targets` and `dof_target_source_index`, which read Newton's
joint targets and build the gather that puts them in the DOF order the ICF
kernels index by; `shape_collision_filter_pairs`, papering over one Newton
accessor that has both a canonical and a deprecated spelling; and
`dof_has_authored_limit` / `dof_has_authored_velocity_limit`, which read
Newton's two *different* "unlimited" sentinels the one way every caller must
agree on.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

LIMIT_SENTINEL = 0.5e10
"""Half of Newton's `MAXVAL`, the threshold separating an authored joint limit
from Newton's "unlimited" sentinel.

Newton spells "no limit" as `+/-MAXVAL = +/-1e10`, **not** `+/-inf`, so
`isfinite` is true for an unlimited dof and cannot be used to detect one.
`kernels_dof.py` carries the same constant for the device-side test; keep the
two in step.
"""


VELOCITY_LIMIT_SENTINEL = 0.5e6
"""Half of Newton's default `joint_velocity_limit`, the threshold separating an
authored velocity limit from "unlimited".

Newton spells "no velocity limit" **differently from a position limit**:
`ModelBuilder.JointDofConfig.velocity_limit` defaults to `1e6`, not to the
`+/-MAXVAL = +/-1e10` sentinel :data:`LIMIT_SENTINEL` tests, and the USD
importer maps an authored `inf` back onto that same default. So a velocity
limit needs its own predicate and its own constant -- reusing `LIMIT_SENTINEL`
would arm a limit on every unlimited dof in the model.

Halved for the same reason `LIMIT_SENTINEL` is: it is a threshold, not an
equality test. The margin is free here, since a velocity limit anywhere near
5e5 rad/s is numerically inert anyway.

`kernels_dof.py` carries the same constant for the device-side test; keep the
two in step.
"""


def dof_has_authored_velocity_limit(vmax):
    """True where a dof carries a real velocity limit rather than the default.

    Elementwise over NumPy arrays, and equally valid on a scalar. `inf` and
    `nan` both compare False and so read as unlimited.

    A *negative* limit is authored but infeasible -- it asks for
    `v >= |vmax|` and `v <= -|vmax|` at once -- so it counts as authored here
    and `model_support.check_supported_constraints` refuses it. Zero is
    authored and enforceable: it locks the dof.
    """
    vmax = np.asarray(vmax, dtype=np.float64)
    return vmax < VELOCITY_LIMIT_SENTINEL


def dof_has_authored_limit(lower, upper):
    """True where a dof carries a real limit rather than Newton's sentinel.

    Elementwise over NumPy arrays, and equally valid on two scalars. A dof is
    limited if *either* side was authored, matching how the constraint kernel
    activates the two sides independently.
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    return (lower > -LIMIT_SENTINEL) | (upper < LIMIT_SENTINEL)


@wp.kernel
def gather_dof_targets(
    src: wp.array(dtype=wp.float32),
    idx: wp.array(dtype=wp.int32),
    dst: wp.array(dtype=wp.float32),
):
    """dst[dof] = src[idx[dof]], or 0 where idx[dof] < 0.

    Puts `joint_target_q` in DOF order; `idx` is `dof_target_source_index`.
    """
    i = wp.tid()
    j = idx[i]
    if j >= 0:
        dst[i] = src[j]
    else:
        dst[i] = wp.float32(0.0)


def resolve_joint_targets(obj: Any) -> tuple[wp.array | None, wp.array | None]:
    """Return (position_target, velocity_target) off a Newton `Model` or
    `Control`, or (None, None) for an object carrying neither.

    ``joint_target_q`` is indexed by :func:`dof_target_source_index`, not
    directly; ``joint_target_qd`` is already DOF-indexed like ``joint_qd``.
    """
    return getattr(obj, "joint_target_q", None), getattr(obj, "joint_target_qd", None)


def dof_target_source_index(model: Any) -> np.ndarray | None:
    """For each DOF, the index into ``joint_target_q`` holding its position
    target (-1 for a DOF with no target slot of its own). ``None`` when that map
    is the identity and ``joint_target_q`` can be handed to the kernels as-is.

    Built from ``joint_target_q_start``, which is Newton's own per-joint index
    into ``joint_target_q`` -- the accessor upstream documents as the one
    solvers should index targets through. Reading it rather than reconstructing
    the offsets is what keeps this a pure gather with no notion of how
    ``joint_target_q`` happens to be laid out.
    """
    dof_count = int(model.joint_dof_count)
    t_start = np.asarray(model.joint_target_q_start.numpy()).reshape(-1).astype(np.int64)
    qd_start = np.asarray(model.joint_qd_start.numpy()).reshape(-1).astype(np.int64)
    target_count = int(t_start[-1]) if t_start.size else 0
    idx = np.full(dof_count, -1, dtype=np.int32)
    for j in range(int(model.joint_count)):
        t0 = int(t_start[j])
        t1 = int(t_start[j + 1]) if j + 1 < t_start.size else target_count
        d0 = int(qd_start[j])
        d1 = int(qd_start[j + 1]) if j + 1 < qd_start.size else dof_count
        for k in range(d1 - d0):
            # Each DOF takes the like-indexed target slot. Only meaningful for
            # 1-DOF joints (revolute/prismatic), which is where PD position
            # targets actually apply: a multi-coord joint (free/ball/distance)
            # servos a quaternion, not a scalar, so it carries target_mode NONE
            # and the slot this lands on is never read.
            if k < t1 - t0:
                idx[d0 + k] = t0 + k
    if np.array_equal(idx, np.arange(dof_count, dtype=np.int32)):
        return None  # Every DOF already reads its own index; nothing to gather.
    return idx


def shape_collision_filter_pairs(model: Any) -> Any | None:
    """Excluded shape pairs, as an (N, 2) int array or a set of index pairs.

    Newton exposes these two ways. `shape_collision_filter_pairs_array()` is the
    supported accessor; the `shape_collision_filter_pairs` attribute is a
    deprecated set-like alias that emits a DeprecationWarning on access, so it
    is only the fallback (a hand-built model in a test may carry the plain
    attribute and no accessor).
    """
    accessor = getattr(model, "shape_collision_filter_pairs_array", None)
    if callable(accessor):
        try:
            pairs = accessor()
        except Exception:  # noqa: BLE001 - fall through to the attribute form
            pairs = None
        if pairs is not None:
            return pairs
    return getattr(model, "shape_collision_filter_pairs", None)
