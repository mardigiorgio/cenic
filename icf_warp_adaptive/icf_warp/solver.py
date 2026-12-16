"""SolverICF: the ICF (Irrotational Contact Fields) solver pipeline.

A `newton.solvers.SolverBase` in its own right: it takes a `newton.Model` and
steps `newton.State`/`newton.Control`/`newton.Contacts` directly, reading and
writing their arrays in place, so it drops into any Newton example in place of
SolverMuJoCo/SolverXPBD/etc. with no adapter in between. Wires together:

1. `IcfContactPatches.compute()` — free motion (`FreeMotion`), per-body
   Jacobians, per-env dynamics blocks, and the ICF patch constraints. ICF groups
   contacts into per-body-pair patches and stores one 6 x nv body-frame Jacobian
   per body, rather than a 3 x nv Jacobian per contact.
2. `IcfContactSolve.solve()` — the ICF Newton solve with exact line search,
   under CUDA graph conditionals.
3. Position integration via `SolverIntegrateMixin` (`icf_warp/integrate.py`).
   There is no conversion step: every stage works in Newton's own `[v_com; w]`
   spatial convention, so the Newton state is read and written in place.

Scope: ICF is a rigid-body articulation solver, so this works for Newton's
rigid/articulated examples (pendulum, cartpole, robots, rigid contacts) but not
deformable/particle/MPM/cloth ones.

Frames, units and the spatial-vector convention are defined in `docs/icf.md`.
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp

from icf_warp.copy_kernels import _fill_f32
from icf_warp.integrate import SolverIntegrateMixin
from icf_warp.model_types import dof_target_source_index, resolve_joint_targets
from icf_warp.params import IcfParams
from icf_warp.patches import IcfContactPatches, IcfPatchResult
from icf_warp.reactions import BodyReactions
from icf_warp.solve import IcfContactSolve, IcfSolveResult

wp.config.enable_backward = False


@wp.kernel
def _icf_writeback_contact_forces(
    bodies_per_env: int,
    dt_world: wp.array(dtype=wp.float32),
    env_pair_total: wp.array(dtype=int),
    pair_source_contact: wp.array(dtype=int, ndim=2),
    pair_patch: wp.array(dtype=int, ndim=2),
    pair_p_BcmC_W: wp.array(dtype=wp.vec3, ndim=2),
    pair_gamma_W: wp.array(dtype=wp.vec3, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    shape_body: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    out_force: wp.array(dtype=wp.spatial_vector),
):
    """Scatter per-pair ICF contact impulses into Newton's `Contacts.force`.

    One thread per (env, slot): reads the converged impulse `gamma` (at contact
    point C, world frame, from A into B) and writes the spatial contact force on
    Newton's body0 (shape0's body) by body1, referenced to body0's COM, in W —
    matching the SolverXPBD/SolverMuJoCo `update_contacts` contract (force =
    impulse / dt; linear in the top half, torque in the bottom half).
    """
    env, slot = wp.tid()
    if slot >= env_pair_total[env]:
        return
    tid = pair_source_contact[env, slot]
    if tid < 0:
        return

    gamma = pair_gamma_W[env, slot]

    p = pair_patch[env, slot]
    bB_local = patch_body_b_local[env, p]
    bB = env * bodies_per_env + bB_local

    sh0 = rigid_contact_shape0[tid]
    b0 = int(-1)
    if sh0 >= 0:
        b0 = shape_body[sh0]
    lb0 = int(-1)
    if b0 >= 0:
        lb0 = b0 - env * bodies_per_env

    # gamma is the force on B from A; Newton stores the force on body0 (shape0's
    # body) by body1, so flip when body0 is the patch's A body.
    f = gamma
    if lb0 != bB_local:
        f = -gamma
    # dt is per world; the caller guarantees every entry is positive.
    f = f * (wp.float32(1.0) / dt_world[env])

    x_C = wp.transform_point(body_q[bB], body_com[bB]) + pair_p_BcmC_W[env, slot]
    tau = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if b0 >= 0:
        c = body_com[b0]
        com0 = wp.transform_point(
            body_q[b0], wp.vec3(wp.float32(c[0]), wp.float32(c[1]), wp.float32(c[2]))
        )
        tau = wp.cross(x_C - com0, f)

    out_force[tid] = wp.spatial_vector(
        wp.vec3(wp.float32(f[0]), wp.float32(f[1]), wp.float32(f[2])),
        wp.vec3(wp.float32(tau[0]), wp.float32(tau[1]), wp.float32(tau[2])),
    )


@wp.kernel
def _icf_reset_worlds(
    coords_per_world: int,
    dofs_per_world: int,
    reset_joint_qd: int,
    world_mask: wp.array(dtype=wp.bool),
    default_joint_q: wp.array(dtype=wp.float32),
    default_joint_qd: wp.array(dtype=wp.float32),
    joint_q: wp.array(dtype=wp.float32),
    joint_qd: wp.array(dtype=wp.float32),
    v_warm: wp.array(dtype=wp.float32),
):
    """Reset the selected worlds' joint state and ICF's warm start.

    One thread per (world, i), sized by the wider of the coordinate and DOF
    blocks. A null `world_mask` selects every world; a null `joint_q` leaves
    positions alone. `v_warm` is always rewritten from the *post-reset* joint
    velocity -- the same value a cold start would have seeded -- because the
    warm start is what a diverged world leaves NaN in.
    """
    world, i = wp.tid()
    if world_mask and not world_mask[world]:
        return
    if joint_q and i < coords_per_world:
        qi = world * coords_per_world + i
        joint_q[qi] = default_joint_q[qi]
    if i < dofs_per_world:
        di = world * dofs_per_world + i
        qd = joint_qd[di]
        if reset_joint_qd != 0:
            qd = default_joint_qd[di]
            joint_qd[di] = qd
        v_warm[di] = qd


class SolverICF(newton.solvers.SolverBase, SolverIntegrateMixin):
    """ICF-native solver pipeline. See module docstring."""

    def __init__(
        self,
        model: newton.Model,
        *,
        # Every solver default lives on IcfParams and nowhere else; see
        # icf_warp/icf/params.py. None means "all defaults".
        params: IcfParams | None = None,
    ):
        super().__init__(model)
        if int(model.joint_count) <= 0 or int(model.joint_dof_count) <= 0:
            raise ValueError("SolverICF requires a model with articulated joint DOFs.")
        if params is None:
            params = IcfParams()
        if not isinstance(params, IcfParams):
            raise TypeError(f"SolverICF requires an IcfParams, got {type(params).__name__}.")
        self.params = params

        self.max_rigid_contact = int(params.max_rigid_contact)

        self.contact_patches = IcfContactPatches(model, params=params)
        self.free_motion = self.contact_patches.free_motion
        self.contact_solve = IcfContactSolve(self.contact_patches, params=params)
        # Newton's optional extended state attributes (`body_qdd`,
        # `body_parent_f`). Built unconditionally -- it owns one per-body array
        # and launches nothing unless the stepped state carries an attribute --
        # because a state may request them after the solver was constructed.
        self.body_reactions = BodyReactions(self.free_motion)

        # `joint_target_q` is indexed per joint through `joint_target_q_start`
        # while the ICF kernels index targets by DOF. `_target_index` is that
        # gather, None when it would be the identity and the array can be handed
        # over as-is; `SolverIntegrateMixin._dof_position_target` runs it.
        idx = dof_target_source_index(model)
        if idx is None:
            self._target_index = None
            self._target_pos_buf = None
        else:
            self._target_index = wp.array(idx, dtype=wp.int32, device=model.device)
            self._target_pos_buf = wp.zeros(
                model.joint_dof_count, dtype=wp.float32, device=model.device
            )

        self.dof_count = int(model.joint_dof_count)
        self.num_envs = int(getattr(model, "world_count", 1))
        self.dof_per_env = self.dof_count // max(self.num_envs, 1)

        # Per-world time step. Every kernel that consumes dt reads it from this
        # array by world index; `step()` fills it with its scalar `dt`.
        self._dt_world = wp.zeros(max(self.num_envs, 1), dtype=wp.float32, device=model.device)
        # Joint -> world index for the position integrator's dt read. Worlds
        # are homogeneous, so they partition the DOF range uniformly; clamped
        # so a zero-DOF joint at a world boundary still indexes a valid entry
        # (its dt is never used -- FIXED joints integrate nothing).
        dof_per_env = max(self.dof_per_env, 1)
        joint_env = np.minimum(
            np.asarray(model.joint_qd_start.numpy()).reshape(-1)[: int(model.joint_count)]
            // dof_per_env,
            max(self.num_envs, 1) - 1,
        ).astype(np.int32)
        self._joint_env = wp.array(joint_env, dtype=wp.int32, device=model.device)

        self.last_contacts: object | None = None
        self.last_patch_result: IcfPatchResult | None = None
        self.last_solve_result: IcfSolveResult | None = None
        self.reset_runtime_state()

    def get_max_contact_count(self) -> int:
        # Total rigid-contact capacity across all worlds; examples pass this to
        # `newton.Contacts(rigid_contact_max, 0)` to size the contact buffer.
        return int(self.max_rigid_contact) * max(int(self.num_envs), 1)

    def set_rigid_history_update(self, *args, **kwargs) -> None:
        # XPBD/VBD-only warm-start knob; ICF refreshes contacts every step.
        return

    def close(self) -> None:
        pass

    def reset_runtime_state(self) -> None:
        """Return the solver to its freshly-constructed state, every world.

        Whole-solver, unmasked and unconditional: the step bookkeeping goes back
        to zero and the warm start back to the model's default velocities. Use
        `reset()` for the per-world Newton reset hook -- this is the one that
        makes a graph-captured replay start where the eager run did.
        """
        self.sim_time = 0.0
        self.frame_id = 0
        self.last_contact_count = 0
        self.last_solve_iterations = 0
        self.last_line_search_iterations = 0
        self.last_converged = True
        self.last_contacts = None
        self.last_patch_result = None
        self.last_solve_result = None
        self._last_dt = 0.0
        # The warm start is the solve's own `v_flat`, carried across steps. A
        # fresh solver starts from the model's default joint velocities, which
        # is exactly what `Model.state()` clones into `state.joint_qd`.
        wp.copy(dest=self.contact_solve.v_flat, src=self.model.joint_qd)

    def reset(
        self,
        state: newton.State,
        world_mask: wp.array | None = None,
        flags: newton.StateFlags | int | None = None,
    ) -> None:
        """Reset the selected worlds' joint state and drop ICF's warm start.

        ICF carries exactly one thing across steps: the solve's `v_flat`, which
        is both the converged v_{n+1} and the next step's first Newton iterate.
        A world that diverges leaves NaN there, and every later step re-seeds
        from it however clean the joint state the host writes — so this hook,
        which Isaac Lab calls through `SolverBase.reset` when it resets an
        environment, always re-seeds the warm start for the selected worlds,
        whatever `flags` say. It is re-seeded from the *post-reset*
        `state.joint_qd`, which is the velocity a cold start would have used.
        Nothing else is carried: patches, Jacobians and the dynamics matrix are
        rebuilt from the state every step.

        The requested entries of the Newton state are reset to the model
        defaults (`model.joint_q` / `model.joint_qd`) for the selected worlds,
        as SolverMuJoCo does:

        * `newton.StateFlags.JOINT_Q` resets `state.joint_q`.
        * `newton.StateFlags.JOINT_QD` resets `state.joint_qd`.

        `state.body_q` / `body_qd` are forward-kinematics outputs — ICF rebuilds
        them from the joint coordinates inside every step — so the BODY_* (and
        particle) flags are not actionable here and are ignored. Note that
        upstream collision detection reads `state.body_q` *before* the step, so
        a host that resets and then collides in the same frame should run
        `newton.eval_fk` after this call, exactly as it must under SolverMuJoCo.

        Args:
            state: the simulation state to reset (modified in place).
            world_mask: optional boolean mask of shape `(world_count + 1,)`
                selecting which worlds to reset. The final entry stands for
                global world -1 and is a no-op: ICF partitions joint DOFs
                uniformly across worlds. `None` resets every world.
            flags: optional `newton.StateFlags` bitmask choosing which joint
                quantities are reset; `None` resets both. The warm start is
                re-seeded regardless.
        """
        if state is None:
            raise ValueError("'state' argument is required.")
        world_mask = self._normalize_reset_world_mask(world_mask)

        model = self.model
        flags_value = int(newton.StateFlags.ALL if flags is None else flags)
        joint_q = state.joint_q if flags_value & int(newton.StateFlags.JOINT_Q) else None
        # The velocity is read whether or not it is reset: it is what the warm
        # start is re-seeded from. Without one on the state, the model defaults
        # stand in and nothing is written back.
        joint_qd = state.joint_qd
        reset_qd = joint_qd is not None and bool(flags_value & int(newton.StateFlags.JOINT_QD))
        if joint_qd is None:
            joint_qd = model.joint_qd

        coords_per_world = int(model.joint_coord_count) // max(self.num_envs, 1)
        # One thread per (world, i) over the wider of the two per-world blocks.
        width = max(coords_per_world if joint_q is not None else 0, self.dof_per_env)
        wp.launch(
            _icf_reset_worlds,
            dim=(self.num_envs, width),
            inputs=[
                coords_per_world,
                self.dof_per_env,
                int(reset_qd),
                world_mask,
                model.joint_q,
                model.joint_qd,
                joint_q,
                joint_qd,
                self.contact_solve.v_flat,
            ],
            device=model.device,
        )

    def report_buffer_bytes(self) -> dict[str, int]:
        """Constraint/solve memory by category, for SAP-vs-ICF comparisons."""
        out = dict(self.contact_patches.report_buffer_bytes())
        for key, value in self.contact_solve.report_buffer_bytes().items():
            out[f"solve.{key}"] = value
        return out

    def step(
        self,
        state_in: newton.State,
        state_out: newton.State,
        control: newton.Control | None,
        contacts: newton.Contacts | None,
        dt: float,
    ) -> None:
        """Advance one ICF time step, solving v_{n+1} = argmin ℓ(v) and
        integrating q_{n+1} = q_n + δt·N(q_n)·v_{n+1}.

        Args:
          state_in:  Newton state at t_n. Generalized positions q (m / rad /
            unit quaternion) and velocities (m/s, rad/s) in Newton's ordering;
            body poses X_WB are in the world frame W.
          state_out: Newton state at t_{n+1} = t_n + δt, written in place in
            Newton's ordering (`joint_q`, `joint_qd` and `body_q`).
          control:   actuation for this step — PD targets (q_d, v_d) and
            feed-forward effort (units per joint type, see §0); None => zero.
          contacts:  rigid contacts from `newton.CollisionPipeline` for the
            current configuration; grouped into patches internally. None =>
            no contact.
          dt:        time step δt.                                       [s]

        Frames, units and the `[linear; angular]` spatial convention follow
        docs/icf.md. Nothing is converted here: the solve reads and writes
        Newton's arrays in Newton's own convention.
        """
        if getattr(state_in, "requires_grad", False):
            raise NotImplementedError("SolverICF does not support grad states.")

        self.last_contacts = contacts
        target_q, target_qd = resolve_joint_targets(control)

        # Every stage reads dt per world out of `_dt_world`; this fixed-step
        # entry point fills every entry with its scalar. The value is a baked
        # launch parameter, so a captured graph replays the captured dt --
        # the same semantics a scalar kernel argument has under capture.
        wp.launch(
            _fill_f32,
            dim=self.num_envs,
            inputs=[float(dt), self._dt_world],
            device=self.model.device,
        )

        patch_result = self.contact_patches.compute(
            state_in,
            contacts,
            control=control,
            dt=self._dt_world,
        )

        # No velocity seed: the solve's `v_flat` still holds the previous
        # step's solution and is the warm start (`reset()` re-seeds it).
        solve_result = self.contact_solve.solve(
            patch_result,
            self.free_motion.free_motion_joint_r,  # r = A v0 + dt*tau
            self._dt_world,
            state=state_in,
            joint_target_pos=self._dof_position_target(target_q),
            joint_target_vel=target_qd,
            joint_act=getattr(control, "joint_act", None),
        )

        # Before forward_kinematics, which reuses `joint_S_s` / `body_a_s` as
        # scratch -- the Newton-Euler recursion needs both.
        self.body_reactions.compute(
            state_out,
            patch_result,
            solve_result,
            self.contact_patches.bodies_per_env,
            float(dt),
        )

        self._integrate_state(state_in, state_out, solve_result.v_flat, self._dt_world)
        self.free_motion.forward_kinematics(state_out)

        self.last_patch_result = patch_result
        self.last_solve_result = solve_result
        self._last_dt = float(dt)
        self.sim_time += float(dt)
        self.frame_id += 1

    def notify_model_changed(self, flags: int) -> None:
        """Refresh the little that ICF does not already read live off the model.

        Almost every model array a step touches is handed to the kernels as the
        model's *own* `wp.array` and re-read each step — `body_mass`,
        `body_inertia`, `body_com`, `gravity`, `joint_armature`,
        `joint_target_ke`/`kd`/`mode`, `joint_limit_lower`/`upper`/`ke`,
        `joint_effort_limit`, and (unless an explicit `contact_friction`
        overrides it) `shape_material_mu`. A host that writes new values in
        place into those arrays, which is how Newton and Isaac Lab randomize
        them, is therefore picked up on the next step whether or not this is
        called. `BODY_INERTIAL_PROPERTIES`, `MODEL_PROPERTIES`,
        `SHAPE_PROPERTIES`, `JOINT_PROPERTIES` and `CONSTRAINT_PROPERTIES`
        need nothing here for that reason, not because they are unsupported.

        What is *not* live is the pair of host-side booleans that decide
        whether the per-dof gain/limit kernel is launched at all, since those
        cannot be re-derived on the device without a launch of their own.
        `JOINT_DOF_PROPERTIES` refreshes them, at the cost of one
        synchronization per notify.

        Not modelled at all, so nothing here can make them take effect:
        `joint_damping` (viscous) and `joint_friction` (Coulomb frictionloss),
        both of which SolverMuJoCo does support. Randomizing either is silently
        a no-op under ICF.

        Structural facts — joint topology, articulation layout, the collision
        filtering that sizes the patch table — are read once at construction and
        no flag refreshes them. Changing those means a new `SolverICF`.
        """
        if int(flags) & int(newton.ModelFlags.JOINT_DOF_PROPERTIES):
            self.contact_solve.refresh_dof_constraint_gates()

    def update_contacts(self, contacts, state=None) -> None:
        """Write the last step's contact forces into a Newton `Contacts.force`.

        `contacts` must be the same object passed to the preceding `step()` (so
        per-contact indices line up). No-op if the caller did not request the
        'force' attribute (``contacts.force is None``).
        """
        pr = self.last_patch_result
        sr = self.last_solve_result
        if pr is None or sr is None:
            raise RuntimeError("SolverICF.update_contacts: call step() before update_contacts().")
        force = getattr(contacts, "force", None)
        shape0 = getattr(contacts, "rigid_contact_shape0", None)
        if force is None or shape0 is None:
            return
        dt = float(self._last_dt)
        if dt <= 0.0:
            return
        if sr.pair_gamma_W is None:
            return
        force.zero_()
        wp.launch(
            _icf_writeback_contact_forces,
            dim=(self.num_envs, self.max_rigid_contact),
            inputs=[
                int(self.contact_patches.bodies_per_env),
                self._dt_world,
                pr.env_pair_total,
                pr.pair_source_contact,
                pr.pair_patch,
                pr.pair_p_BcmC_W,
                sr.pair_gamma_W,
                pr.patch_body_b_local,
                self.free_motion.body_q,
                self.model.body_com,
                self.model.shape_body,
                shape0,
                force,
            ],
            device=self.model.device,
        )


__all__ = ["SolverICF"]
