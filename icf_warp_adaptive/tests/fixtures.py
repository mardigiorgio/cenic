"""Newton `ModelBuilder` scenes used by the tests.

Each fixture builds one world, replicates it `num_worlds` times, adds a ground
plane, and finalizes to a Newton `Model` — the same object `SolverICF` takes in
production, since there is no model conversion anywhere.

`Scene` carries the finalized model together with its `newton.State` and
`newton.Control`. Tests that drive `FreeMotion`/`IcfContactPatches` directly
hand those same objects over: the solver has no state or control type of its
own and converts nothing at the step boundary, so the stages take exactly what
`SolverICF.step()` gets.

Collision detection is Newton's: `Scene.collision_pipeline()` hands back a
`newton.CollisionPipeline` over the same finalized model, and tests step it
against `newton_state`.

`make_contacts` builds a `newton.Contacts` from an explicit list of contact
entries, for tests that need a known contact set rather than whatever the
collision pipeline reports.

Tests generally overwrite `joint_q`/`joint_qd` themselves; the poses here just
need to be a valid, non-degenerate starting configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

ShapeConfig = newton.ModelBuilder.ShapeConfig


@dataclass
class Scene:
    """A finalized Newton model plus the state and control the solver steps."""

    newton_model: newton.Model
    newton_state: newton.State
    newton_control: object
    rigid_contact_max: int

    def collision_pipeline(self) -> newton.CollisionPipeline:
        """Newton's collision pipeline over this scene, sized for `rigid_contact_max`."""
        return newton.CollisionPipeline(self.newton_model, rigid_contact_max=self.rigid_contact_max)


def _finalize(
    world: newton.ModelBuilder,
    *,
    num_worlds: int,
    device,
    rigid_contact_max: int,
    ground: bool = True,
    spacing: tuple[float, float, float] = (1.0, 1.0, 0.0),
) -> Scene:
    """Replicate `world` `num_worlds` times, add a ground plane, and finalize."""
    scene = newton.ModelBuilder()
    scene.replicate(world, num_worlds, spacing=spacing)
    if ground:
        scene.add_ground_plane()
    model = scene.finalize(device=device)
    state = model.state()
    control = model.control()

    return Scene(
        newton_model=model,
        newton_state=state,
        newton_control=control,
        rigid_contact_max=rigid_contact_max,
    )


def _box(
    builder: newton.ModelBuilder,
    *,
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    density: float = 1000.0,
    mu: float = 1.0,
    ke: float = 1.0e4,
    collide: bool = True,
    free: bool = True,
) -> int:
    """A box, free-floating or articulated. Returns the body/link index.

    `add_body` implicitly creates a free joint and its own articulation;
    `add_link` does not, so articulated parts must be joined and registered with
    `add_articulation` by the caller.
    """
    xform = wp.transform(wp.vec3(*pos), wp.quat_identity())
    body = builder.add_body(xform=xform) if free else builder.add_link(xform=xform)
    hx, hy, hz = half_extents
    builder.add_shape_box(
        body,
        hx=hx,
        hy=hy,
        hz=hz,
        cfg=ShapeConfig(density=density, mu=mu, ke=ke, has_shape_collision=collide),
    )
    return body


def two_cubes(*, num_worlds: int = 2, device=None, rigid_contact_max: int = 64) -> Scene:
    """Two free cubes per world (upper stacked on lower) plus a ground plane.

    Exercises the two-dynamic-body patch path, where neither body of a contact
    patch is anchored.
    """
    w = newton.ModelBuilder()
    _box(w, pos=(0.0, 0.0, 0.02), half_extents=(0.02, 0.02, 0.02), density=1500.0, mu=0.5)
    _box(w, pos=(0.0, 0.0, 0.06), half_extents=(0.02, 0.02, 0.02), density=800.0, mu=0.3)
    return _finalize(w, num_worlds=num_worlds, device=device, rigid_contact_max=rigid_contact_max)


def free_cube(*, num_worlds: int = 1, device=None, rigid_contact_max: int = 256) -> Scene:
    """A single free cube above the ground, spinning and translating."""
    w = newton.ModelBuilder()
    _box(w, pos=(0.35, 0.0, 0.12), half_extents=(0.02, 0.02, 0.02), density=1500.0, mu=0.5)
    scene = _finalize(w, num_worlds=num_worlds, device=device, rigid_contact_max=rigid_contact_max)

    # Spin and release: linear (0.5, 0.2, 0.3) m/s, angular (2, 1, 6) rad/s.
    qd = scene.newton_state.joint_qd.numpy()
    for env in range(num_worlds):
        qd[env * 6 : env * 6 + 6] = [0.5, 0.2, 0.3, 2.0, 1.0, 6.0]
    scene.newton_state.joint_qd.assign(qd)
    return scene


def offset_com_body(*, num_worlds: int = 1, device=None, rigid_contact_max: int = 8) -> Scene:
    """A free body whose COM is far from its body origin, tumbling, no ground.

    Two boxes of very different density welded into one body put the COM well
    off the origin (and give a non-diagonal inertia), which is what separates a
    COM-referenced convention from a body-origin one. `free_cube` cannot: a
    centred box has `body_com == 0`, so both conventions coincide on it and any
    reference-point mistake is invisible.
    """
    w = newton.ModelBuilder()
    body = w.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()))
    w.add_shape_box(
        body, hx=0.02, hy=0.02, hz=0.02,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        cfg=ShapeConfig(density=500.0, mu=0.5, has_shape_collision=False),
    )
    w.add_shape_box(
        body, hx=0.03, hy=0.015, hz=0.01,
        xform=wp.transform(wp.vec3(0.11, 0.07, -0.05), wp.quat_identity()),
        cfg=ShapeConfig(density=6000.0, mu=0.5, has_shape_collision=False),
    )
    scene = _finalize(
        w, num_worlds=num_worlds, device=device,
        rigid_contact_max=rigid_contact_max, ground=False,
    )
    # A pose that is not axis aligned, and a tumble that mixes all six dofs.
    q = scene.newton_state.joint_q.numpy()
    qd = scene.newton_state.joint_qd.numpy()
    rot = wp.quat_rpy(0.4, -0.3, 0.9)
    for env in range(num_worlds):
        q[env * 7 : env * 7 + 7] = [0.1, -0.2, 0.5, rot[0], rot[1], rot[2], rot[3]]
        qd[env * 6 : env * 6 + 6] = [0.5, 0.2, 0.3, 2.0, 1.0, 6.0]
    scene.newton_state.joint_q.assign(q)
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        scene.newton_model, scene.newton_state.joint_q, scene.newton_state.joint_qd,
        scene.newton_state,
    )
    return scene


def pendulum_pd(*, num_worlds: int = 1, device=None, rigid_contact_max: int = 8) -> Scene:
    """A revolute pendulum with PD position control and joint limits, no ground.

    No contacts at all, so the solve runs purely on per-DOF constraints - this
    is the fixture for the gain/limit constraint path.
    """
    w = newton.ModelBuilder()
    anchor = _box(
        w, pos=(0.0, 0.0, 1.0), half_extents=(0.02, 0.02, 0.02), collide=False, free=False
    )
    arm = _box(
        w, pos=(0.0, 0.0, 0.75), half_extents=(0.02, 0.02, 0.25), collide=False, free=False
    )
    j_anchor = w.add_joint_fixed(
        parent=-1,
        child=anchor,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
    )
    j_hinge = w.add_joint_revolute(
        parent=anchor,
        child=arm,
        axis=wp.vec3(1.0, 0.0, 0.0),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        limit_lower=-1.2,
        limit_upper=1.2,
        limit_ke=1000.0,
        limit_kd=10.0,
        target_ke=60.0,
        target_kd=8.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    w.add_articulation([j_anchor, j_hinge], label="pendulum")
    return _finalize(
        w, num_worlds=num_worlds, device=device, rigid_contact_max=rigid_contact_max, ground=False
    )


def floating_base_pd(*, num_worlds: int = 1, device=None, rigid_contact_max: int = 8) -> Scene:
    """A free-floating base with a PD position-controlled revolute arm, no gravity.

    The one scene whose coordinate and DOF counts differ (the FREE joint's 7
    target slots against 6 DOFs) *and* which carries a real position target, so
    the hinge's slot in `joint_target_q` is one past its DOF index. That makes
    it the fixture for `dof_target_source_index` + `gather_dof_targets`: read
    the target at the DOF index instead of through the gather and the hinge
    tracks a quaternion component of the base pose.

    Gravity is off so the closed loop settles at exactly `q_target` — a free
    base has no gravity torque to balance against, unlike `pendulum_pd`.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    base = _box(w, pos=(0.0, 0.0, 1.0), half_extents=(0.1, 0.1, 0.1), collide=False, free=False)
    arm = _box(w, pos=(0.0, 0.0, 0.75), half_extents=(0.02, 0.02, 0.25), collide=False, free=False)
    j_free = w.add_joint_free(child=base)
    j_hinge = w.add_joint_revolute(
        parent=base,
        child=arm,
        axis=wp.vec3(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        target_ke=60.0,
        target_kd=8.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    w.add_articulation([j_free, j_hinge], label="floating_base_pd")
    return _finalize(
        w, num_worlds=num_worlds, device=device, rigid_contact_max=rigid_contact_max, ground=False
    )


def multi_joints(*, num_worlds: int = 1, device=None, rigid_contact_max: int = 32) -> Scene:
    """Mixed articulation: a revolute arm, a limited prismatic arm, two free boxes.

    Covers revolute + prismatic + fixed + free joints in one model, which is
    what makes it the fixture for DOF-map and limit handling.
    """
    w = newton.ModelBuilder()
    cfg = {"density": 1000.0, "mu": 0.75, "ke": 5.0e5}

    a_rev = _box(w, pos=(0.0, -3.0, 2.1875), half_extents=(0.1, 0.1, 0.1875), free=False, **cfg)
    b_rev = _box(w, pos=(0.0, -3.0, 1.25), half_extents=(0.1, 0.1, 0.75), free=False, **cfg)
    j_rev_anchor = w.add_joint_fixed(
        parent=-1,
        child=a_rev,
        parent_xform=wp.transform(wp.vec3(0.0, -3.0, 2.1875), wp.quat_identity()),
    )
    j_rev = w.add_joint_revolute(
        parent=a_rev,
        child=b_rev,
        axis=wp.vec3(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1875), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity()),
        limit_ke=100.0,
        limit_kd=10.0,
    )
    w.add_articulation([j_rev_anchor, j_rev], label="revolute_arm")

    a_pri = _box(w, pos=(0.0, 0.0, 2.1875), half_extents=(0.1, 0.1, 0.1875), free=False, **cfg)
    b_pri = _box(w, pos=(0.0, 0.0, 1.25), half_extents=(0.1, 0.1, 0.75), free=False, **cfg)
    j_pri_anchor = w.add_joint_fixed(
        parent=-1,
        child=a_pri,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.1875), wp.quat_identity()),
    )
    j_pri = w.add_joint_prismatic(
        parent=a_pri,
        child=b_pri,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1875), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity()),
        limit_lower=-0.3,
        limit_upper=0.3,
        limit_ke=100.0,
        limit_kd=10.0,
    )
    w.add_articulation([j_pri_anchor, j_pri], label="prismatic_arm")

    _box(w, pos=(0.0, -2.0, 3.2), half_extents=(0.5, 0.5, 0.5), density=10.0, mu=0.75, ke=5.0e5)
    _box(w, pos=(0.0, -1.5, 0.6), half_extents=(0.5, 0.5, 0.5), density=10.0, mu=0.75, ke=5.0e5)

    return _finalize(w, num_worlds=num_worlds, device=device, rigid_contact_max=rigid_contact_max)


def d6_pendulums(
    *,
    limit: float = 0.5,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 8,
) -> Scene:
    """One pendulum on a 1-axis REVOLUTE joint, one on a 2-axis D6 joint.

    The two carry the same limit and the same inertia, so under an equal torque
    they must stop at the same place. That equivalence is the point: a D6 dof is
    the rate of its own scalar coordinate exactly as a revolute dof is, so the
    per-dof diagonal limit term is exact for both. Before multi-axis limits were
    supported the D6 one sailed 95 rad past its stop.

    Joint/dof layout (one world): dof 0 is the revolute, dofs 1-2 the D6's two
    angular axes, so `joint_q[0]` and `joint_q[1]` are the two limited
    coordinates the tests compare.
    """
    w = newton.ModelBuilder()
    inertia = wp.mat33(np.eye(3) * 0.01)

    def angular_axis(axis):
        return newton.ModelBuilder.JointDofConfig(
            axis=axis, limit_lower=-limit, limit_upper=limit, limit_ke=1.0e4, limit_kd=1.0e1
        )

    revolute_body = w.add_link(mass=1.0, inertia=inertia)
    w.add_shape_sphere(revolute_body, radius=0.05)
    w.add_articulation(
        [
            w.add_joint_revolute(
                parent=-1,
                child=revolute_body,
                axis=(0.0, 0.0, 1.0),
                limit_lower=-limit,
                limit_upper=limit,
                limit_ke=1.0e4,
                limit_kd=1.0e1,
            )
        ],
        label="revolute_pendulum",
    )

    d6_body = w.add_link(mass=1.0, inertia=inertia)
    w.add_shape_sphere(d6_body, radius=0.05)
    w.add_articulation(
        [
            w.add_joint_d6(
                parent=-1,
                child=d6_body,
                angular_axes=[angular_axis((0.0, 0.0, 1.0)), angular_axis((0.0, 1.0, 0.0))],
            )
        ],
        label="d6_pendulum",
    )

    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def velocity_limited_pendulum(
    *,
    velocity_limit: float | None = 2.0,
    position_limit: float | None = None,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 8,
) -> Scene:
    """A revolute pendulum under gravity, limited on its *velocity*.

    Deliberately position-unlimited by default, so it isolates the velocity
    limit: with `position_limit=None` the model's `joint_limit_lower/upper` stay
    at Newton's +/-MAXVAL sentinel and `model_can_have_limit_terms` is False, so
    the only thing that can arm the constraint is `joint_velocity_limit`.

    Gravity drives the arm through the bottom of its swing, where an unlimited
    pendulum reaches ~6 rad/s from horizontal -- comfortably past the 2 rad/s
    default -- so the limited and unlimited runs separate clearly.

    `velocity_limit=None` leaves Newton's 1e6 default in place, which is the
    "unlimited" spelling and must not arm anything.
    """
    w = newton.ModelBuilder()
    body = w.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    w.add_shape_sphere(body, radius=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    kwargs = {}
    if position_limit is not None:
        kwargs = {
            "limit_lower": -position_limit,
            "limit_upper": position_limit,
            "limit_ke": 1.0e4,
            "limit_kd": 1.0e1,
        }
    if velocity_limit is not None:
        kwargs["velocity_limit"] = velocity_limit
    w.add_articulation(
        [
            w.add_joint_revolute(
                parent=-1,
                child=body,
                axis=(0.0, 1.0, 0.0),
                child_xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
                **kwargs,
            )
        ],
        label="velocity_limited_pendulum",
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def d6_three_axis(*, num_worlds: int = 1, device=None, rigid_contact_max: int = 8) -> Scene:
    """A free root carrying a 3-axis D6 joint, all three axes limited.

    Three angular axes is the case where Newton's coordinates are least like
    plain angles (`compute_3d_rotational_dofs`), so it is the one worth pinning
    `qd_i == d/dt q_i` on. The free root puts the D6 anchor at a non-identity,
    rotating pose rather than at the world frame.
    """
    w = newton.ModelBuilder()
    inertia = wp.mat33(np.eye(3) * 0.02)

    def angular_axis(axis):
        return newton.ModelBuilder.JointDofConfig(
            axis=axis, limit_lower=-0.4, limit_upper=0.4, limit_ke=1.0e4, limit_kd=1.0e1
        )

    root = w.add_link(mass=2.0, inertia=inertia)
    w.add_shape_box(root, hx=0.2, hy=0.2, hz=0.1)
    child = w.add_link(mass=1.0, inertia=inertia)
    w.add_shape_sphere(child, radius=0.08)
    w.add_articulation(
        [
            w.add_joint_free(child=root),
            w.add_joint_d6(
                parent=root,
                child=child,
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.3), wp.quat_identity()),
                angular_axes=[
                    angular_axis((1.0, 0.0, 0.0)),
                    angular_axis((0.0, 1.0, 0.0)),
                    angular_axis((0.0, 0.0, 1.0)),
                ],
            ),
        ],
        label="d6_three_axis",
    )

    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def branching_tree(
    *, depth: int = 3, branch: int = 4, num_worlds: int = 2, device=None, rigid_contact_max: int = 32
) -> Scene:
    """A free root with `branch` revolute chains of `depth` links each.

    Branching gives each level of the tree more than one joint, which is what
    the level-parallel forward-kinematics path needs to have anything to
    spread across threads; the non-identity `child_xform` on every revolute
    joint is what exercises the child-body-origin velocity transport in
    `newton.eval_fk` (as opposed to sampling motion at the joint anchor).
    """
    w = newton.ModelBuilder()
    cfg = ShapeConfig(density=400.0, mu=0.7)
    root = w.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.2), wp.quat_identity()))
    w.add_shape_box(root, hx=0.08, hy=0.08, hz=0.04, cfg=cfg)
    joints = [w.add_joint_free(child=root)]
    for b in range(branch):
        parent = root
        for d in range(depth):
            link = w.add_link(
                xform=wp.transform(
                    wp.vec3(0.1 * b, 0.0, 1.2 - 0.12 * (d + 1)), wp.quat_identity()
                )
            )
            w.add_shape_box(link, hx=0.03, hy=0.03, hz=0.05, cfg=cfg)
            joints.append(
                w.add_joint_revolute(
                    parent=parent, child=link,
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.06), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.06), wp.quat_identity()),
                )
            )
            parent = link
    w.add_articulation(joints, label="tree")
    return _finalize(
        w, num_worlds=num_worlds, device=device, rigid_contact_max=rigid_contact_max,
        spacing=(2.0, 2.0, 0.0),
    )


def make_contacts(device, capacity, entries, stiffness=None):
    """A `newton.Contacts` holding exactly `entries`, for tests with a known contact set.

    Each entry is `(shape0, shape1, p0_local, p1_local, normal)`. `stiffness`
    (optional) is a per-contact secant stiffness written into
    `rigid_contact_stiffness` for every active contact, which is what Newton's
    hydroelastic pipeline supplies.
    """
    n = len(entries)
    shape0 = np.full(capacity, -1, dtype=np.int32)
    shape1 = np.full(capacity, -1, dtype=np.int32)
    p0 = np.zeros((capacity, 3), dtype=np.float32)
    p1 = np.zeros((capacity, 3), dtype=np.float32)
    nrm = np.zeros((capacity, 3), dtype=np.float32)
    for i, (s0, s1, x0, x1, nv) in enumerate(entries):
        shape0[i], shape1[i] = s0, s1
        p0[i], p1[i], nrm[i] = x0, x1, nv

    with wp.ScopedDevice(device):
        contacts = newton.Contacts(
            rigid_contact_max=capacity,
            soft_contact_max=0,
            per_contact_shape_properties=stiffness is not None,
        )
    contacts.rigid_contact_count.assign(np.array([n], dtype=np.int32))
    contacts.rigid_contact_shape0.assign(shape0)
    contacts.rigid_contact_shape1.assign(shape1)
    contacts.rigid_contact_point0.assign(p0)
    contacts.rigid_contact_point1.assign(p1)
    contacts.rigid_contact_normal.assign(nrm)
    contacts.rigid_contact_margin0.zero_()
    contacts.rigid_contact_margin1.zero_()
    if stiffness is not None:
        sv = np.zeros(capacity, dtype=np.float32)
        sv[:n] = stiffness
        contacts.rigid_contact_stiffness.assign(sv)
    return contacts


def revolute_chain(num_links: int, *, filter_self: bool, device):
    """A serial revolute chain, optionally with self-collision filtered out."""
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.8)
    parent = -1
    shapes, joints = [], []
    for i in range(num_links):
        link = w.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.4 + 0.1 * i), wp.quat_identity()))
        shapes.append(w.add_shape_box(link, hx=0.04, hy=0.04, hz=0.04, cfg=cfg))
        if parent < 0:
            joints.append(w.add_joint_free(child=link))
        else:
            joints.append(
                w.add_joint_revolute(
                    parent=parent, child=link, axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                )
            )
        parent = link
    w.add_articulation(joints, label="chain")
    if filter_self:
        # Filtering is expressed on shapes, not bodies.
        for i in range(num_links):
            for j in range(i + 1, num_links):
                w.add_shape_collision_filter_pair(shapes[i], shapes[j])

    scene = newton.ModelBuilder()
    scene.replicate(w, 1, spacing=(1.0, 1.0, 0.0))
    scene.add_ground_plane()
    return scene.finalize(device=device)


def dt_world(model, dt):
    """Per-world dt array, one f32 entry per world.

    The internal stages (`FreeMotion.compute`, `IcfContactPatches.compute`,
    `IcfContactSolve.solve`) take dt as a per-world device array — the same
    array `SolverICF.step()` fills from its scalar `dt`.
    """
    n = max(int(getattr(model, "world_count", 1)), 1)
    return wp.full(n, float(dt), dtype=wp.float32, device=model.device)


def find_shapes(model):
    """(ground shape index, {body index: shape index})."""
    shape_body = np.asarray(model.shape_body.numpy()).reshape(-1)
    ground_shapes = np.nonzero(shape_body < 0)[0]
    cube_shapes = {int(shape_body[s]): int(s) for s in np.nonzero(shape_body >= 0)[0]}
    assert len(ground_shapes) >= 1
    return int(ground_shapes[0]), cube_shapes


# ---------------------------------------------------------------------------
# Models `icf_warp.model_support` is expected to refuse, and the near-misses it
# must not. These return a bare `newton.Model` rather than a `Scene`: the point
# is what happens at solver construction, so there is no state to step.
# ---------------------------------------------------------------------------

_UNIT_INERTIA = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))


def _sphere_link(builder: newton.ModelBuilder, *, mass: float = 1.0) -> int:
    link = builder.add_link(mass=mass, inertia=wp.mat33(_UNIT_INERTIA))
    builder.add_shape_sphere(link, radius=0.05)
    return link


def ball_joint_model(*, limit: float | None = None, device=None) -> newton.Model:
    """A single BALL joint, limited on all three axes when `limit` is given.

    `limit=None` goes through `add_joint_ball`, which leaves the limits at
    Newton's +/-MAXVAL sentinel — the "unlimited" case that must still build.
    """
    w = newton.ModelBuilder()
    body = _sphere_link(w)
    if limit is None:
        joint = w.add_joint_ball(parent=-1, child=body)
    else:
        axes = [
            newton.ModelBuilder.JointDofConfig(axis=axis, limit_lower=-limit, limit_upper=limit)
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ]
        joint = w.add_joint(newton.JointType.BALL, -1, body, angular_axes=axes)
    w.add_articulation([joint], label="ball")
    return w.finalize(device=device)


def distance_joint_model(*, limited: bool = True, device=None) -> newton.Model:
    """A free body with a DISTANCE joint hanging off it.

    Newton reads a negative min/max as "no limit", which is how `limited=False`
    produces a distance joint that carries no authored range.
    """
    w = newton.ModelBuilder()
    parent = _sphere_link(w)
    child = _sphere_link(w)
    # Negative bounds are Newton's "no limit" spelling for a distance joint;
    # the `add_joint_distance` default of (-1.0, 1.0) is a real 1 m ceiling, so
    # the unlimited case has to be asked for explicitly.
    bounds = (
        {"min_distance": 0.2, "max_distance": 0.5}
        if limited
        else {"min_distance": -1.0, "max_distance": -1.0}
    )
    w.add_articulation(
        [
            w.add_joint_free(child=parent),
            w.add_joint_distance(parent=parent, child=child, **bounds),
        ],
        label="distance",
    )
    return w.finalize(device=device)


def free_joint_limited_model(*, device=None) -> newton.Model:
    """A FREE joint with an authored linear limit — meaningless, so refused."""
    w = newton.ModelBuilder()
    body = _sphere_link(w)
    limited = newton.ModelBuilder.JointDofConfig(
        axis=(1.0, 0.0, 0.0), limit_lower=-0.5, limit_upper=0.5
    )
    unlimited = [
        newton.ModelBuilder.JointDofConfig.create_unlimited(axis)
        for axis in (newton.Axis.Y, newton.Axis.Z)
    ]
    angular = [
        newton.ModelBuilder.JointDofConfig.create_unlimited(axis)
        for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
    ]
    joint = w.add_joint(
        newton.JointType.FREE,
        -1,
        body,
        linear_axes=[limited, *unlimited],
        angular_axes=angular,
    )
    w.add_articulation([joint], label="free_limited")
    return w.finalize(device=device)


def loop_closure_model(*, device=None) -> newton.Model:
    """Two free bodies welded together — a kinematic loop ICF cannot close.

    Body 1 ends up the child of both its own free joint and the weld, which is
    the duplicate-`joint_child` condition `loop_closure_joints` detects. Left
    unrefused it silently corrupts body 1's entry in `body_dof_maps`.
    """
    w = newton.ModelBuilder()
    first = _sphere_link(w)
    second = _sphere_link(w)
    w.add_articulation([w.add_joint_free(child=first)], label="first")
    w.add_articulation([w.add_joint_free(child=second)], label="second")
    w.add_joint_fixed(
        parent=first,
        child=second,
        parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
    )
    return w.finalize(device=device)


def standalone_root_model(*, device=None) -> newton.Model:
    """An articulated body plus a free body added with no `add_articulation`.

    The second joint is outside every articulation (`joint_articulation == -1`)
    but owns its child outright, so it is a standalone root, not a loop closure.
    `articulation_start` partitions the joint index range and sweeps it into the
    neighbouring articulation, where it simulates correctly — so refusing it
    would reject a working model. This is the fixture that keeps the
    duplicate-child criterion honest.
    """
    w = newton.ModelBuilder()
    articulated = _sphere_link(w)
    w.add_articulation([w.add_joint_free(child=articulated)], label="articulated")
    standalone = _sphere_link(w)
    w.add_joint_free(child=standalone)
    return w.finalize(device=device)


def in_tree_fixed_model(*, device=None) -> newton.Model:
    """A revolute arm with a welded tip: a FIXED joint that is a tree edge.

    Zero dofs, one child body, entirely handled by forward kinematics —
    `pendulum_pd` relies on the same construction for its world anchor.
    """
    w = newton.ModelBuilder()
    arm = _sphere_link(w)
    tip = _sphere_link(w)
    w.add_articulation(
        [
            w.add_joint_revolute(parent=-1, child=arm, axis=(0.0, 0.0, 1.0)),
            w.add_joint_fixed(
                parent=arm,
                child=tip,
                parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()),
            ),
        ],
        label="welded_arm",
    )
    return w.finalize(device=device)


# --- Reaction-force scenes ---------------------------------------------------
#
# `State.body_parent_f` and `State.body_qdd` are Newton *extended* state
# attributes: `Model.state()` allocates them only after
# `request_state_attributes`, so these return the finalized model and leave the
# state to the caller, who asks for the attributes it wants.


def parent_force_pendulum(
    *,
    joint_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    child_offset: tuple[float, float, float] = (0.0, 0.0, 1.0),
    parent_xform: wp.transform | None = None,
    device=None,
) -> newton.Model:
    """One box on a world-anchored revolute, with gravity along -Z.

    The scene newton's own `tests/test_parent_force.py` builds for its analytic
    reaction cases, so the numbers ICF is checked against there are the ones
    SolverMuJoCo and SolverFeatherstone are checked against upstream. `-Z`
    gravity is spelled out because the reaction is stated in world axes.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link = w.add_link()
    w.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    joint = w.add_joint_revolute(
        -1,
        link,
        parent_xform=parent_xform if parent_xform is not None else wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(*child_offset), wp.quat_identity()),
        axis=wp.vec3(*joint_axis),
    )
    w.add_articulation([joint], label="pendulum")
    return w.finalize(device=device)


def parent_force_two_link(*, device=None) -> newton.Model:
    """A world-anchored two-link chain, both joints revolute about +Y.

    Joint 0 at the origin with link 0's COM at (0, 0, -1); joint 1 at
    (0, 0, -2) with link 1's COM at (0, 0, -3). A wrench applied to link 1 in a
    direction neither joint can rotate away has to appear whole at the base, so
    this is what pins the shift up the tree.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link0 = w.add_link()
    w.add_shape_box(link0, hx=0.1, hy=0.1, hz=0.1)
    joint0 = w.add_joint_revolute(
        -1,
        link0,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    link1 = w.add_link()
    w.add_shape_box(link1, hx=0.1, hy=0.1, hz=0.1)
    joint1 = w.add_joint_revolute(
        link0,
        link1,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    w.add_articulation([joint0, joint1], label="two_link")
    return w.finalize(device=device)


def sliding_box_on_ground(*, device=None) -> newton.Model:
    """A box on a world-anchored vertical PRISMATIC, dropped onto the ground.

    The one dof the joint has is the one gravity pulls along, so once the box
    rests the ground carries all of the weight and the joint carries none: the
    contact term of `body_parent_f` is the whole difference between `m*g` and
    zero here, with a single anchored-A patch producing it.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link = w.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()))
    w.add_shape_box(
        link, hx=0.1, hy=0.1, hz=0.1, cfg=ShapeConfig(density=1000.0, mu=1.0)
    )
    joint = w.add_joint_prismatic(-1, link, axis=wp.vec3(0.0, 0.0, 1.0))
    w.add_articulation([joint], label="slider")
    w.add_ground_plane()
    return w.finalize(device=device)
