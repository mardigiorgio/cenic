"""Model features ICF does not implement, refused at construction.

Every check here answers the same question: would the solver read this part of
the model, do nothing with it, and step on regardless? A joint limit that is
authored, uploaded and then dropped is the worst kind of defect -- the
`repro/multi_axis_joint_limits.py` humanoid diverges to NaN because of exactly
that -- so anything ICF cannot enforce raises `NotImplementedError` rather than
being silently ignored. There is no warning path and no override flag: a model
either steps with the physics it asked for or it does not construct.

Each check reports *every* offending joint in one raise, not the first, so a
model is fixed in one pass rather than N constructions.

Two calls, each at the stage that owns the concern:

    FreeMotion.__init__       -> check_supported_topology
    IcfContactSolve.__init__  -> check_supported_constraints

so `SolverICF` gets both and a test driving either stage directly gets the one
that applies to it. Topology is checked first and before any buffer is
allocated, because a model that breaks the tree walk also breaks the index maps
built from it.

`joint_velocity_limit` is refused on the same three joint types, for the same
reason plus one of its own: Newton documents a FREE joint's `joint_qd` in the
*joint parent* frame, while ICF's generalized velocity for a floating base is
the COM twist in *world* axes, so clamping one component there would bound a
direction the author never wrote.

What is deliberately *not* refused: a position target on a FREE, BALL or
DISTANCE dof. Those dofs have no scalar coordinate, so `build_dof_constraints`
gates the gain off -- but a floating base carrying `target_ke` is authoring
noise, not intent (`robot_h1` and `robot_anymal_d` both set it with a blanket
`for i in range(len(joint_target_ke))` loop), and SolverMuJoCo drops it too:
it emits no actuator for `mjJNT_FREE`. Refusing it would reject working models
over a field every solver ignores.
"""

from __future__ import annotations

import newton
import numpy as np

from icf_warp.model_types import dof_has_authored_limit, dof_has_authored_velocity_limit

# Joint types whose coordinates are not one-per-dof, so the per-dof diagonal
# limit term in `kernels_dof.py` cannot represent their limits:
#   BALL     -- the coordinate is a quaternion and `joint_qd` is omega, so a
#               per-axis limit needs an Euler decomposition ICF does not do.
#   DISTANCE -- the limit is on ||p|| between the anchors, one scalar spanning
#               three linear dofs, so its Hessian block is not diagonal.
#   FREE     -- carries limit fields it has never had a meaning for.
_UNENFORCEABLE_LIMIT_TYPES = (
    newton.JointType.BALL,
    newton.JointType.DISTANCE,
    newton.JointType.FREE,
)

_VELOCITY_LIMIT_ADVICE = {
    int(newton.JointType.BALL): (
        "ICF enforces a velocity limit only on dofs that are the rate of their "
        "own scalar coordinate; a BALL joint's `joint_qd` is an angular "
        "velocity in the joint frame, not three independent coordinate rates. "
        "Model the joint as a D6 with angular axes, whose per-axis velocity "
        "limits ICF does enforce."
    ),
    int(newton.JointType.DISTANCE): (
        "A DISTANCE joint's dofs are not per-coordinate rates, so a per-dof "
        "velocity bound does not mean what it says."
    ),
    int(newton.JointType.FREE): (
        "Newton documents a FREE joint's `joint_qd` in the *joint parent* "
        "frame, while ICF's generalized velocity for a floating base is the "
        "COM twist in *world* axes -- so clamping component i would bound a "
        "different direction than the one authored. If the intent was to bound "
        "a floating base, express it as a D6 joint with limited axes."
    ),
}

_LIMIT_ADVICE = {
    int(newton.JointType.BALL): (
        "ICF enforces limits only on dofs that are the rate of their own scalar "
        "coordinate; a BALL joint's coordinate is a quaternion. No solver in "
        "Newton enforces these -- SolverMuJoCo builds the joint with "
        "limited=False. Drop the limit, or model the joint as a D6 with "
        "angular axes, whose per-axis limits ICF does enforce."
    ),
    int(newton.JointType.DISTANCE): (
        "A DISTANCE joint's limit is on the distance between the anchors, not on "
        "any one coordinate. Newton supports it only in SolverXPBD."
    ),
    int(newton.JointType.FREE): (
        "A FREE joint has no scalar coordinate to limit. If the intent was to "
        "bound a floating base, express it as a D6 joint with limited axes."
    ),
}


def _joint_name(model, joint: int) -> str:
    """`label [index]` when the model carries labels, else `joint [index]`."""
    labels = getattr(model, "joint_label", None)
    if labels is not None:
        try:
            label = labels[joint]
        except (IndexError, TypeError):
            label = None
        if label:
            return f"{label!s} [joint {joint}]"
    return f"joint {joint}"


def _authored_limit_dofs(jtype: int, lower, upper, start: int, stop: int) -> list[int]:
    """Dofs in `[start, stop)` carrying a limit the model's author meant.

    Newton has *two* "unlimited" spellings and they do not agree, so this cannot
    be one predicate:

    - Everywhere else, unlimited is the `+/-MAXVAL = +/-1e10` sentinel, which
      `dof_has_authored_limit` tests. Note `isfinite` does not: 1e10 is finite.
    - A DISTANCE joint's range is a *distance*, and `add_joint_distance`
      documents "no limit if negative" for both `min_distance` and
      `max_distance`, writing them onto the first linear axis. So its default
      `(-1.0, 1.0)` is a genuine 1 m ceiling, while `(-1.0, -1.0)` is a distance
      joint with no constraint at all -- which ICF steps correctly, since
      without its range it is just a FREE joint.
    """
    dofs = [d for d in range(start, stop) if bool(dof_has_authored_limit(lower[d], upper[d]))]
    if jtype == int(newton.JointType.DISTANCE):
        dofs = [d for d in dofs if lower[d] >= 0.0 or upper[d] >= 0.0]
    return dofs


def loop_closure_joints(model) -> list[tuple[int, int]]:
    """`(joint, owner)` pairs whose child body some earlier joint already owns.

    Newton's articulations are trees: one joint per child body. A second joint
    into the same body is a loop closure, which ICF has no constraint for.

    Classified on a duplicate `joint_child` rather than on
    `joint_articulation == -1`, because those two are not the same set and the
    difference is load-bearing. `articulation_start` partitions the *joint index
    range*, so a joint outside every articulation is still swept into whichever
    range brackets it -- and an unassigned *standalone root* (an `add_joint_free`
    with no `add_articulation`, static or dynamic) is picked up that way and
    simulates correctly. Only a duplicate child corrupts, which it does
    silently: the second joint overwrites its child's entry in `body_dof_maps`,
    yielding a negative `body_src_row_start` that reads out of bounds in `J`, a
    `body_cols` from the wrong articulation, and a cleared `body_is_floating`.
    """
    joint_child = np.asarray(model.joint_child.numpy()).reshape(-1)
    owner: dict[int, int] = {}
    duplicates: list[tuple[int, int]] = []
    for joint, child in enumerate(joint_child):
        child = int(child)
        if child < 0:
            continue
        if child in owner:
            duplicates.append((joint, owner[child]))
        else:
            owner[child] = joint
    return duplicates


def check_supported_topology(model) -> None:
    """Refuse joint topologies `FreeMotion`'s tree sweep cannot represent."""
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)

    cable = np.flatnonzero(joint_type == int(newton.JointType.CABLE))
    if cable.size:
        listed = ", ".join(_joint_name(model, int(j)) for j in cable[:8])
        if cable.size > 8:
            listed += f", ... ({cable.size} total)"
        raise NotImplementedError(
            f"ICF does not support JointType.CABLE joints: {listed}. "
            "(Mirrors newton.eval_inverse_dynamics_force's restriction.)"
        )

    duplicates = loop_closure_joints(model)
    if duplicates:
        joint_child = np.asarray(model.joint_child.numpy()).reshape(-1)
        articulation = getattr(model, "joint_articulation", None)
        articulation = (
            np.asarray(articulation.numpy()).reshape(-1) if articulation is not None else None
        )
        lines = []
        for joint, owner in duplicates:
            child = int(joint_child[joint])
            line = (
                f"  {_joint_name(model, joint)} "
                f"({newton.JointType(int(joint_type[joint])).name}) closes a loop onto "
                f"body {child}, already the child of {_joint_name(model, owner)}"
            )
            # Newton's builder leaves loop joints out of every articulation. If
            # one is assigned, the two classifications disagree and the model is
            # stranger than a plain loop closure -- say so rather than imply the
            # usual fix will work.
            if articulation is not None and int(articulation[joint]) >= 0:
                line += (
                    f" -- and unusually is assigned to articulation "
                    f"{int(articulation[joint])}"
                )
            lines.append(line)
        raise NotImplementedError(
            "ICF does not support kinematic loop closures; it solves in minimal "
            "coordinates over a joint tree, and has no weld or equality "
            "constraint to close a loop with.\n"
            + "\n".join(lines)
            + "\nRemove the extra joint, or merge the bodies with "
            "ModelBuilder.collapse_fixed_joints() if it is a fixed joint. "
            "SolverMuJoCo maps these to equality constraints; ICF does not."
        )


def _check_supported_velocity_limits(model) -> None:
    """Refuse velocity limits ICF would read and then drop, or cannot satisfy.

    Two failures, both otherwise silent:

    - a limit on a BALL/FREE/DISTANCE dof, which ICF has no per-dof rate to
      apply it to (see `_VELOCITY_LIMIT_ADVICE`), and
    - a *negative* limit on any dof, which asks for `v >= |vmax|` and
      `v <= -|vmax|` at once. The feasible set is empty, so the two near-rigid
      penalties fight each other instead of anything raising.

    `vmax == 0` is neither: it locks the dof, which the constraint enforces
    exactly, so it is left alone.
    """
    velocity_limit = getattr(model, "joint_velocity_limit", None)
    if velocity_limit is None:
        return
    vmax = np.asarray(velocity_limit.numpy(), dtype=np.float64).reshape(-1)
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)
    joint_qd_start = np.asarray(model.joint_qd_start.numpy()).reshape(-1)
    joint_dof_dim = np.asarray(model.joint_dof_dim.numpy())

    lines: list[str] = []

    negative = np.flatnonzero(vmax < 0.0)
    if negative.size:
        listed = ", ".join(f"dof {int(d)}: {vmax[int(d)]:g}" for d in negative[:8])
        if negative.size > 8:
            listed += f", ... ({negative.size} total)"
        lines.append(
            f"  negative joint_velocity_limit -- {listed}\n"
            "    A velocity limit is a magnitude: |v| <= vmax. A negative value "
            "makes the feasible set empty. Use Newton's 'unlimited' default of "
            "1e6 if the dof is meant to be unbounded."
        )

    unenforceable: list[tuple[int, int]] = []
    for jtype in _UNENFORCEABLE_LIMIT_TYPES:
        for joint in np.flatnonzero(joint_type == int(jtype)):
            joint = int(joint)
            start = int(joint_qd_start[joint])
            count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
            stop = min(start + count, vmax.size)
            if stop <= start:
                continue
            if any(bool(dof_has_authored_velocity_limit(vmax[d])) for d in range(start, stop)):
                unenforceable.append((joint, int(jtype)))

    unenforceable.sort()
    for joint, jtype in unenforceable:
        start = int(joint_qd_start[joint])
        count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
        stop = min(start + count, vmax.size)
        limited = [
            d for d in range(start, stop) if bool(dof_has_authored_velocity_limit(vmax[d]))
        ]
        ranges = ", ".join(f"dof {d}: |v| <= {vmax[d]:g}" for d in limited)
        lines.append(
            f"  {_joint_name(model, joint)} "
            f"({newton.JointType(jtype).name}) -- {ranges}\n"
            f"    {_VELOCITY_LIMIT_ADVICE[jtype]}"
        )

    if lines:
        raise NotImplementedError(
            "ICF cannot enforce these joint velocity limits, and refuses to "
            "drop them silently:\n" + "\n".join(lines)
        )


def check_supported_constraints(model) -> None:
    """Refuse authored constraints the solve would read and then drop."""
    _check_supported_velocity_limits(model)
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)
    joint_qd_start = np.asarray(model.joint_qd_start.numpy()).reshape(-1)
    joint_dof_dim = np.asarray(model.joint_dof_dim.numpy())
    lower = np.asarray(model.joint_limit_lower.numpy(), dtype=np.float64).reshape(-1)
    upper = np.asarray(model.joint_limit_upper.numpy(), dtype=np.float64).reshape(-1)

    offenders: list[tuple[int, int]] = []
    for jtype in _UNENFORCEABLE_LIMIT_TYPES:
        for joint in np.flatnonzero(joint_type == int(jtype)):
            joint = int(joint)
            start = int(joint_qd_start[joint])
            count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
            stop = min(start + count, lower.size, upper.size)
            if stop <= start:
                continue
            if _authored_limit_dofs(int(jtype), lower, upper, start, stop):
                offenders.append((joint, int(jtype)))

    if not offenders:
        return

    offenders.sort()
    lines = []
    for joint, jtype in offenders:
        start = int(joint_qd_start[joint])
        count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
        stop = min(start + count, lower.size, upper.size)
        limited = _authored_limit_dofs(jtype, lower, upper, start, stop)
        ranges = ", ".join(f"dof {d}: [{lower[d]:g}, {upper[d]:g}]" for d in limited)
        lines.append(
            f"  {_joint_name(model, joint)} "
            f"({newton.JointType(jtype).name}) -- {ranges}\n"
            f"    {_LIMIT_ADVICE[jtype]}"
        )

    raise NotImplementedError(
        "ICF cannot enforce joint limits on these joints, and refuses to drop "
        "them silently:\n" + "\n".join(lines)
    )
