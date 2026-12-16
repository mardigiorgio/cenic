"""Models `icf_warp.model_support` refuses, and the near-misses it must not.

Every check here is a hard `NotImplementedError` at construction rather than a
warning, because the failure mode it replaces is silence: a limit that is
authored, uploaded and then dropped steps on looking healthy until the physics
diverges (see `repro/multi_axis_joint_limits.py`).

The negative cases carry as much weight as the positive ones. `model_support`
classifies loop closures on a duplicate `joint_child`, not on
`joint_articulation == -1`, and `test_standalone_root_*` is what holds that
line: an unassigned standalone root has no articulation either, but simulates
correctly and must keep constructing.
"""

from __future__ import annotations

import fixtures
import newton
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams, SolverICF
from icf_warp.free_motion import FreeMotion
from icf_warp.model_support import (
    check_supported_constraints,
    check_supported_topology,
    loop_closure_joints,
)

PARAMS = IcfParams(max_rigid_contact=16)


# ---------------------------------------------------------------------------
# Limits ICF cannot enforce.
# ---------------------------------------------------------------------------


def test_ball_limit_raises(device):
    model = fixtures.ball_joint_model(limit=0.4, device=device)
    with pytest.raises(NotImplementedError, match="cannot enforce joint limits") as excinfo:
        SolverICF(model, params=PARAMS)
    message = str(excinfo.value)
    assert "BALL" in message
    # The author has to be able to find the joint and see what was read off it.
    assert "joint 0" in message
    assert "-0.4" in message and "0.4" in message


def test_ball_limit_lists_every_limited_dof(device):
    """One raise reports all three axes, not just the first."""
    model = fixtures.ball_joint_model(limit=0.4, device=device)
    with pytest.raises(NotImplementedError) as excinfo:
        check_supported_constraints(model)
    message = str(excinfo.value)
    for dof in range(3):
        assert f"dof {dof}" in message


def test_unlimited_ball_constructs(device):
    """`add_joint_ball` leaves the limits at +/-MAXVAL, which is not a limit.

    This is the case `newton.examples` `basic_joints` relies on; refusing it
    would take a working example down.
    """
    model = fixtures.ball_joint_model(limit=None, device=device)
    check_supported_constraints(model)  # must not raise
    SolverICF(model, params=PARAMS)


def test_distance_limit_raises(device):
    model = fixtures.distance_joint_model(limited=True, device=device)
    with pytest.raises(NotImplementedError, match="cannot enforce joint limits") as excinfo:
        SolverICF(model, params=PARAMS)
    assert "DISTANCE" in str(excinfo.value)


def test_unlimited_distance_constructs(device):
    """Negative min/max is Newton's "no limit" for a distance joint.

    Without its range a DISTANCE joint is a FREE joint, which ICF steps
    correctly — so the MAXVAL predicate alone would refuse this wrongly.
    """
    model = fixtures.distance_joint_model(limited=False, device=device)
    check_supported_constraints(model)  # must not raise
    SolverICF(model, params=PARAMS)


def test_default_distance_bounds_are_a_real_limit(device):
    """`add_joint_distance()`'s default (-1.0, 1.0) is a 1 m ceiling, not a sentinel."""
    w = newton.ModelBuilder()
    parent = w.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    w.add_shape_sphere(parent, radius=0.05)
    child = w.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    w.add_shape_sphere(child, radius=0.05)
    w.add_articulation(
        [w.add_joint_free(child=parent), w.add_joint_distance(parent=parent, child=child)]
    )
    with pytest.raises(NotImplementedError):
        check_supported_constraints(w.finalize(device=device))


def test_free_joint_limit_raises(device):
    model = fixtures.free_joint_limited_model(device=device)
    with pytest.raises(NotImplementedError, match="cannot enforce joint limits") as excinfo:
        SolverICF(model, params=PARAMS)
    assert "FREE" in str(excinfo.value)


def test_free_joint_position_target_still_constructs(device):
    """A position target on a floating base is authoring noise, not a feature.

    `robot_h1` and `robot_anymal_d` both set `target_ke` on their free root with
    a blanket `for i in range(len(joint_target_ke))` loop, and SolverMuJoCo drops
    it too (it emits no actuator for `mjJNT_FREE`). ICF drops it as well — via
    the `coord < 0 and kp > 0` gate — and that is deliberately *not* refused.
    """
    scene = fixtures.free_cube(device=device, rigid_contact_max=16)
    model = scene.newton_model
    mode = model.joint_target_mode.numpy()
    mode[:] = int(newton.JointTargetMode.POSITION)
    model.joint_target_mode.assign(mode)
    ke = model.joint_target_ke.numpy()
    ke[:] = 150.0
    model.joint_target_ke.assign(ke)

    check_supported_constraints(model)  # must not raise
    SolverICF(model, params=PARAMS)


# ---------------------------------------------------------------------------
# Velocity limits ICF cannot enforce.
#
# Newton's "unlimited" spelling differs here: `joint_velocity_limit` defaults
# to 1e6, not to the +/-MAXVAL the position limits use, so these checks key on
# their own sentinel. Getting that wrong would refuse every model in the suite,
# which `test_default_velocity_limit_constructs` is what catches.
# ---------------------------------------------------------------------------


def _set_velocity_limit(model, value, dofs=None):
    """Write `value` into `joint_velocity_limit` (all dofs, or the given ones)."""
    vmax = model.joint_velocity_limit.numpy().copy()
    if dofs is None:
        vmax[:] = value
    else:
        vmax[list(dofs)] = value
    model.joint_velocity_limit.assign(vmax)
    return model


def test_free_joint_velocity_limit_raises(device):
    """A FREE joint's `joint_qd` is in the joint parent frame; ICF's `v` is the
    COM twist in world axes, so a per-component bound is not the one authored."""
    scene = fixtures.free_cube(device=device, rigid_contact_max=16)
    _set_velocity_limit(scene.newton_model, 3.0)
    with pytest.raises(NotImplementedError, match="cannot enforce these joint velocity limits") as e:
        SolverICF(scene.newton_model, params=PARAMS)
    message = str(e.value)
    assert "FREE" in message
    assert "joint 0" in message
    # Every limited dof of the joint is reported, not just the first.
    for dof in range(6):
        assert f"dof {dof}" in message


def test_ball_joint_velocity_limit_raises(device):
    model = fixtures.ball_joint_model(limit=None, device=device)
    _set_velocity_limit(model, 3.0)
    with pytest.raises(NotImplementedError, match="cannot enforce these joint velocity limits") as e:
        check_supported_constraints(model)
    assert "BALL" in str(e.value)


def test_negative_velocity_limit_raises(device):
    """|v| <= vmax with vmax < 0 has an empty feasible set.

    Left alone, the two near-rigid penalties would pull the dof in opposite
    directions with nothing raised — the silent-physics case, on an enforceable
    dof rather than an unenforceable joint type.
    """
    scene = fixtures.multi_joints(device=device, rigid_contact_max=32)
    _set_velocity_limit(scene.newton_model, -1.0, dofs=[0])
    with pytest.raises(NotImplementedError, match="negative joint_velocity_limit") as e:
        SolverICF(scene.newton_model, params=PARAMS)
    assert "dof 0" in str(e.value)


def test_zero_velocity_limit_constructs(device):
    """`vmax == 0` locks the dof, which the constraint enforces exactly."""
    scene = fixtures.multi_joints(device=device, rigid_contact_max=32)
    _set_velocity_limit(scene.newton_model, 0.0, dofs=[0])
    check_supported_constraints(scene.newton_model)  # must not raise
    SolverICF(scene.newton_model, params=IcfParams(max_rigid_contact=32))


def test_default_velocity_limit_constructs(device):
    """1e6 is Newton's "unlimited", on a FREE joint as much as anywhere else.

    `add_joint_free` fills all six dofs with it, so reusing the position
    sentinel (0.5e10) here would refuse every model that has a floating base —
    which is most of them.
    """
    scene = fixtures.free_cube(device=device, rigid_contact_max=16)
    assert np.all(scene.newton_model.joint_velocity_limit.numpy() == 1.0e6)
    check_supported_constraints(scene.newton_model)  # must not raise
    SolverICF(scene.newton_model, params=PARAMS)


# ---------------------------------------------------------------------------
# Topology ICF cannot represent.
# ---------------------------------------------------------------------------


def test_loop_closure_raises(device):
    model = fixtures.loop_closure_model(device=device)
    with pytest.raises(NotImplementedError, match="loop closure") as excinfo:
        SolverICF(model, params=PARAMS)
    message = str(excinfo.value)
    # Both ends of the loop, so the author knows which joint to remove.
    assert "joint 2" in message and "joint 1" in message
    assert "collapse_fixed_joints" in message


def test_loop_closure_identifies_the_duplicated_child(device):
    model = fixtures.loop_closure_model(device=device)
    assert loop_closure_joints(model) == [(2, 1)]


def test_loop_closure_is_refused_before_any_buffer_is_built(device):
    """Topology is checked in `FreeMotion`, the first stage `SolverICF` builds.

    A model that breaks the tree walk also breaks every index map derived from
    it, so it must not get far enough to build one.
    """
    model = fixtures.loop_closure_model(device=device)
    with pytest.raises(NotImplementedError, match="loop closure"):
        FreeMotion(model)


def test_standalone_root_has_no_loop_closure(device):
    """An unassigned root owns its child outright — `joint_articulation` is -1
    for it, which is exactly why that field is the wrong thing to classify on."""
    model = fixtures.standalone_root_model(device=device)
    assert loop_closure_joints(model) == []
    assert int(model.joint_articulation.numpy()[1]) == -1


def test_standalone_root_constructs_and_simulates(device):
    """The unassigned root is swept into a neighbouring articulation and works.

    Both bodies are free, so both must fall the same distance; refusing this
    model — or excluding the joint from the tree — would freeze the second one.
    """
    model = fixtures.standalone_root_model(device=device)
    solver = SolverICF(model, params=PARAMS)
    state_0, state_1 = model.state(), model.state()
    for _ in range(100):
        state_0.clear_forces()
        solver.step(state_0, state_1, model.control(), None, 0.005)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    z = state_0.body_q.numpy()[:, 2]
    assert z[0] == pytest.approx(z[1], abs=1e-5)
    assert z[0] < -1.0  # actually fell, rather than being frozen at the origin


def test_in_tree_fixed_joint_constructs(device):
    """A FIXED joint that is a tree edge has one child and zero dofs.

    `pendulum_pd` anchors itself to the world exactly this way, so mistaking it
    for a loop closure would take out the existing constraint fixtures.
    """
    model = fixtures.in_tree_fixed_model(device=device)
    assert loop_closure_joints(model) == []
    check_supported_topology(model)  # must not raise
    SolverICF(model, params=PARAMS)


def test_cable_raises(device):
    """Pins the pre-existing cable refusal through its new home."""
    scene = fixtures.free_cube(device=device, rigid_contact_max=16)
    model = scene.newton_model
    joint_type = model.joint_type.numpy()
    joint_type[0] = int(newton.JointType.CABLE)
    model.joint_type.assign(joint_type)
    with pytest.raises(NotImplementedError, match="CABLE"):
        check_supported_topology(model)


# ---------------------------------------------------------------------------
# The checks must be quiet on models that already work.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["pendulum_pd", "multi_joints", "d6_pendulums", "free_cube"])
def test_working_fixtures_are_not_refused(device, name):
    """Guards against an over-eager predicate.

    `multi_joints` matters most: it carries FIXED world anchors and free boxes
    alongside its limited prismatic joint, so it exercises every near-miss at
    once.
    """
    scene = getattr(fixtures, name)(device=device)
    model = scene.newton_model
    check_supported_topology(model)
    check_supported_constraints(model)
