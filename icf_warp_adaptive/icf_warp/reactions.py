"""`State.body_qdd` and `State.body_parent_f` -- what a force or IMU sensor reads.

Both are Newton *extended* state attributes: `State` allocates them only when a
host asked for them (`ModelBuilder.request_state_attributes`), and they are
`None` otherwise. `SensorIMU` requires `body_qdd`; Isaac Lab's joint-force
readouts and `newton.tests.test_parent_force` read `body_parent_f`. A solver
that leaves them unwritten does not fail -- the arrays simply keep whatever was
in them -- so this module exists to make ICF report them, and
`SolverICF.step()` skips every launch here when the state carries neither.

Conventions are Newton's own, the same ones the rest of the package uses
(`docs/icf.md`, `icf_warp/spatial.py`): `[linear(3); angular(3)]` about each
body's centre of mass, world axes.

* `body_qdd` is the time derivative of `body_qd`: the *classical* acceleration
  of the COM point and the angular acceleration, both in W. `SensorIMU`
  subtracts gravity from the linear half to get specific force, so a body in
  free fall must report `+g` here, not zero.
* `body_parent_f` is the wrench transmitted from the parent body through the
  inbound joint, referenced to the child's COM, in W. A pendulum hanging at
  rest reports `+m*g` upward.

Both come out of one Newton-Euler recursion, run once after the solve:

    a_b     = a_bias_b + J_b * qdd                      (`_icf_body_accel_and_wrench`)
    f_own_b = I_b a_b + w x I_b w - m_b g - f_ext_b - f_contact_b
    f_parent_b = sum over the subtree of b, each shifted to b's COM
                                                        (`_icf_body_parent_f`)

`qdd` is the step's own `(v_{n+1} - v_n) / dt`, so the accelerations reported
are the ones the integrator actually applied, contacts and joint limits
included. `a_bias_b` (the qdd = 0 velocity-product acceleration), `I_b`, the
body poses and the motion subspaces are all free-motion outputs from earlier in
the same step -- which is why this has to run *before*
`FreeMotion.forward_kinematics(state_out)`, whose docstring warns that it
overwrites `joint_S_s` and `body_a_s` as scratch.

Two things deliberately do not appear in `f_own`:

* **Joint actuation** -- PD gains, limits, `Control.joint_f`, `joint_act`. Those
  are internal joint torques, and a Newton-Euler backward pass *computes* them
  rather than consuming them: they reach `body_parent_f` through their effect on
  `qdd`, and adding them again would double-count.
* **Armature.** `A = H + diag(joint_armature)` gives a rotor its own fictitious
  inertia at the joint, with no body to carry it, so it contributes no body
  wrench. SolverMuJoCo and SolverFeatherstone exclude it from their body-level
  recursions for the same reason; what `body_parent_f` reports is the reaction
  on the *link*.

Roots are not special-cased: a floating base gets the same backward-pass sum
every other body gets, which for a converged step is the residual balancing
gravity against contacts (SolverFeatherstone documents this as a diagnostic
rather than a joint reaction, and SolverMuJoCo reports the same quantity).
"""

from __future__ import annotations

import warp as wp

from icf_warp.copy_kernels import zero_many
from icf_warp.free_motion import FreeMotion
from icf_warp.patches import IcfPatchResult
from icf_warp.solve import IcfSolveResult
from icf_warp.spatial import (
    _dynamic_bias_force_com_world,
    _gravity_force_com_world,
    _shift_force,
    _shift_velocity,
    _spatial,
)

wp.config.enable_backward = False


@wp.kernel
def _icf_body_accel_and_wrench(
    inv_dt: wp.float32,
    joint_child: wp.array(dtype=int),
    joint_ancestor: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    joint_S_s: wp.array(dtype=wp.spatial_vector),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_inertia: wp.array(dtype=wp.mat33),
    body_mass: wp.array(dtype=wp.float32),
    body_world: wp.array(dtype=wp.int32),
    gravity: wp.array(dtype=wp.vec3),
    body_I_s: wp.array(dtype=wp.spatial_matrix),
    body_v_s: wp.array(dtype=wp.spatial_vector),
    body_a_bias_s: wp.array(dtype=wp.spatial_vector),
    body_f_ext_s: wp.array(dtype=wp.spatial_vector),
    v0: wp.array(dtype=wp.float32),
    v1: wp.array(dtype=wp.float32),
    body_qdd: wp.array(dtype=wp.spatial_vector),
    body_f_own: wp.array(dtype=wp.spatial_vector),
):
    """Per-body acceleration, and the wrench that acceleration needs from
    outside the body's own subtree.

    One thread per joint, writing its child body. The acceleration is
    `a = a_bias + J_b qdd` with `qdd = (v1 - v0)/dt`: `J_b`'s column for dof d
    is `joint_S_s[d]` shifted from the COM of d's own joint's child body to this
    body's COM, so walking the ancestor chain contracts J against qdd without
    ever materializing it. That matters -- the packed `J` free motion assembles
    is masked to contact-active bodies, so it is not readable here.

    `body_qdd` and `body_f_own` are both optional: pass `None` for either and
    the corresponding half is skipped.

    Outputs:
        body_qdd:   d(body_qd)/dt, `[a_com; alpha]` about the COM, in W
                                                          [m/s^2; rad/s^2]
        body_f_own: `I a + w x I w - m g - f_ext - f_contact`, about the COM,
                    in W -- the body's own term of the backward pass, before
                    any descendant wrench is added.               [N; N*m]
    """
    joint = wp.tid()
    body = joint_child[joint]
    if body < 0:
        return

    X_WB = body_q[body]
    p_body = wp.transform_point(X_WB, body_com[body])

    a = body_a_bias_s[body]
    walk = joint
    while walk != -1:
        col_body = joint_child[walk]
        p_col_body = p_body - wp.transform_point(body_q[col_body], body_com[col_body])
        dof_start = joint_qd_start[walk]
        dof_end = joint_qd_start[walk + 1]
        for dof in range(dof_start, dof_end):
            qdd = (v1[dof] - v0[dof]) * inv_dt
            a = a + _shift_velocity(joint_S_s[dof], p_col_body) * qdd
        walk = joint_ancestor[walk]

    if body_qdd:
        body_qdd[body] = a

    if body_f_own:
        inertia = body_inertia[body]
        world = wp.max(body_world[body], 0)
        f = body_I_s[body] * a + _dynamic_bias_force_com_world(X_WB, inertia, body_v_s[body])
        f = f - _gravity_force_com_world(body_mass[body], gravity[world])
        body_f_own[body] = f - body_f_ext_s[body]


@wp.kernel
def _icf_subtract_contact_wrench(
    bodies_per_env: int,
    num_patches: int,
    inv_dt: wp.float32,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=wp.vec3, ndim=2),
    patch_Gamma_Bcm_W: wp.array(dtype=wp.spatial_vector, ndim=2),
    body_f_own: wp.array(dtype=wp.spatial_vector),
):
    """Move the solved contact wrenches to the external side of `body_f_own`.

    `patch_Gamma_Bcm_W[e, p]` is the converged spatial *impulse* on the patch's
    body B about B's COM, in W (`kernels_contact.eval_patch_quantities`), so the
    force is `Gamma / dt` -- the same conversion `SolverICF.update_contacts`
    applies per pair. Body A takes the opposite wrench, shifted from B's COM to
    A's COM along `-patch_p_AB_W`; `A` is anchored (world/static) when
    `patch_body_a_local` is -1 and then takes nothing.

    Contacts are external to the articulation, so `f_own` *subtracts* them, and
    a patch with two bodies in the same articulation stays consistent: whatever
    one link pushes with, the other one absorbs.
    """
    env, p = wp.tid()
    if p >= num_patches:
        return
    if patch_pair_count_eff[env, p] == 0:
        return

    f_B = patch_Gamma_Bcm_W[env, p] * inv_dt
    bB = env * bodies_per_env + patch_body_b_local[env, p]
    wp.atomic_sub(body_f_own, bB, f_B)

    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        # A's contact wrench is -f_B about A's COM; f_own subtracts it, so the
        # two negations cancel and this is a plain add of the shifted wrench.
        wp.atomic_add(body_f_own, bA, _shift_force(f_B, -patch_p_AB_W[env, p]))


@wp.kernel
def _icf_body_parent_f(
    joint_child: wp.array(dtype=int),
    subtree_start: wp.array(dtype=int),
    subtree_joint: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_f_own: wp.array(dtype=wp.spatial_vector),
    body_parent_f: wp.array(dtype=wp.spatial_vector),
):
    """Sum each body's subtree into the wrench its inbound joint transmits.

    The Newton-Euler backward pass says `f_parent(b) = f_own(b) + sum over
    children c of f_parent(c)`, which unrolls to the sum of `f_own` over b's
    whole subtree, each term shifted to b's COM. Free motion already builds the
    subtree membership lists for its composite-rigid-body pass
    (`FreeMotion._build_crb_subtrees`), so one thread per joint gathers them
    directly -- no level-by-level sweep, no atomics, and a deterministic sum
    order, since each list is in ascending joint order.

    Cost is `sum over joints of (depth + 1)` reads, a few hundred per
    articulation.
    """
    joint = wp.tid()
    body = joint_child[joint]
    if body < 0:
        return

    p_body = wp.transform_point(body_q[body], body_com[body])
    total = _spatial(wp.vec3(), wp.vec3())
    for entry in range(subtree_start[joint], subtree_start[joint + 1]):
        member_body = joint_child[subtree_joint[entry]]
        if member_body >= 0:
            p_member = wp.transform_point(body_q[member_body], body_com[member_body])
            total = total + _shift_force(body_f_own[member_body], p_body - p_member)

    body_parent_f[body] = total


class BodyReactions:
    """Writes the optional extended state attributes ICF can report.

    Owned by `SolverICF`; `compute()` is a no-op costing no launches when the
    caller's `newton.State` carries neither attribute, which is the default.
    The one buffer allocated here is per-body and unconditional, because
    allocating on first use would land inside an example's CUDA graph capture.
    """

    def __init__(self, free_motion: FreeMotion):
        self.free_motion = free_motion
        self.model = free_motion.model
        # Each body's own Newton-Euler term, before descendants are folded in.
        # Never needs clearing: `_icf_body_accel_and_wrench` assigns it for
        # every joint-child body, and no other body is ever read from it.
        self.body_f_own = wp.zeros(
            (int(self.model.body_count),),
            dtype=wp.spatial_vector,
            device=self.model.device,
        )

    def compute(
        self,
        state_out,
        patch_result: IcfPatchResult,
        solve_result: IcfSolveResult,
        bodies_per_env: int,
        dt: float,
    ) -> None:
        """Write `state_out.body_qdd` / `body_parent_f` for the step just solved.

        Must run after `IcfContactSolve.solve()` and *before*
        `FreeMotion.forward_kinematics(state_out)`, which reuses `joint_S_s` and
        `body_a_s` as scratch.
        """
        # `getattr`, not attribute access: an extended attribute is absent
        # entirely on a state built before it was requested, not just None.
        body_qdd = getattr(state_out, "body_qdd", None)
        body_parent_f = getattr(state_out, "body_parent_f", None)
        if body_qdd is None and body_parent_f is None:
            return
        if float(dt) <= 0.0:
            return

        model = self.model
        fm = self.free_motion
        inv_dt = wp.float32(1.0 / float(dt))

        # A body that is no joint's child is never written below, so clear the
        # outputs rather than leaving stale contents in them -- the same
        # guarantee SolverFeatherstone gives. Grouped into one launch when both
        # were asked for; `zero_many` falls back to `zero_()` for a single one.
        if body_qdd is not None and body_parent_f is not None:
            zero_many(body_qdd, body_parent_f)
        elif body_qdd is not None:
            body_qdd.zero_()
        else:
            body_parent_f.zero_()

        wp.launch(
            _icf_body_accel_and_wrench,
            dim=model.joint_count,
            inputs=[
                inv_dt,
                model.joint_child,
                model.joint_ancestor,
                model.joint_qd_start,
                fm.joint_S_s,
                fm.body_q,
                model.body_com,
                model.body_inertia,
                model.body_mass,
                model.body_world,
                model.gravity,
                fm.body_I_s,
                fm.body_v_s,
                fm.body_a_s,
                fm.body_f_ext_s,
                fm.joint_qd_input,
                solve_result.v_flat,
                body_qdd,
                self.body_f_own if body_parent_f is not None else None,
            ],
            device=model.device,
        )

        if body_parent_f is None:
            return

        num_patches = int(patch_result.num_patches)
        if num_patches > 0:
            wp.launch(
                _icf_subtract_contact_wrench,
                dim=(int(patch_result.patch_pair_count_eff.shape[0]), num_patches),
                inputs=[
                    int(bodies_per_env),
                    num_patches,
                    inv_dt,
                    patch_result.patch_pair_count_eff,
                    patch_result.patch_body_b_local,
                    patch_result.patch_body_a_local,
                    patch_result.patch_p_AB_W,
                    solve_result.patch_Gamma_Bcm_W,
                    self.body_f_own,
                ],
                device=model.device,
            )

        wp.launch(
            _icf_body_parent_f,
            dim=model.joint_count,
            inputs=[
                model.joint_child,
                fm.crb_subtree_start,
                fm.crb_subtree_joint,
                fm.body_q,
                model.body_com,
                self.body_f_own,
                body_parent_f,
            ],
            device=model.device,
        )


__all__ = ["BodyReactions"]
