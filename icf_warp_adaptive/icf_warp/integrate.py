"""Position integration.

Given a solved generalized velocity v_{n+1} in Newton's convention, integrate
q_{n+1} = q_n + dt * N(q_n) * v_{n+1}.

There is no convention conversion here, and no boundary kernel: every stage of
the solver works in Newton's `[v_com; w]` spatial layout, so `newton.State` and
`newton.Control` are consumed as-is. The one place the COM still has to be
traded for the body origin is right here, and it is forced by Newton's own
representation rather than by anything ICF does: a FREE joint stores its *pose*
as the body-origin transform while its *velocity* is the COM twist. So the
free-joint branch integrates the COM and converts back to an origin pose at the
end, exactly as upstream's `integrate_rigid_body` does
(`newton/_src/solvers/solver.py`).

Positions advance by semi-implicit (symplectic) Euler on the solved velocity.
Rotations use the linearized quaternion derivative q + (h/2)·Ω(w)·q followed by
renormalization.

Frames, units and the `[linear(3); angular(3)]` spatial ordering follow
`docs/icf.md`. `SolverIntegrateMixin` carries the integration and PD-target
methods; it reads `self.model` and the target-gather map its host solver
allocates.
"""

from __future__ import annotations

import newton
import warp as wp

from icf_warp.model_types import gather_dof_targets

wp.config.enable_backward = False


@wp.func
def _quat_integrate_xyzw(q: wp.quat, w: wp.vec3, dt: wp.float32) -> wp.quat:
    # The quaternion floating mobilizer maps angular velocity with
    # qdot = 0.5 * [0, w] * q. Runtime quaternions are stored as xyzw.
    qx = wp.float32(q.x)
    qy = wp.float32(q.y)
    qz = wp.float32(q.z)
    qw = wp.float32(q.w)
    half_dt = wp.float32(0.5) * dt
    x = qx + half_dt * (qw * w.x + w.y * qz - w.z * qy)
    y = qy + half_dt * (qw * w.y + w.z * qx - w.x * qz)
    z = qz + half_dt * (qw * w.z + w.x * qy - w.y * qx)
    s = qw - half_dt * (w.x * qx + w.y * qy + w.z * qz)
    norm = wp.sqrt(x * x + y * y + z * z + s * s)
    if norm > wp.float32(0.0):
        inv_norm = wp.float32(1.0) / norm
        x = x * inv_norm
        y = y * inv_norm
        z = z * inv_norm
        s = s * inv_norm
    return wp.quat(wp.float32(x), wp.float32(y), wp.float32(z), wp.float32(s))


@wp.kernel
def _integrate_generalized_positions_semi_implicit(
    joint_type: wp.array(dtype=int),
    joint_child: wp.array(dtype=int),
    joint_q_start: wp.array(dtype=int),
    joint_qd_start: wp.array(dtype=int),
    joint_dof_dim: wp.array(dtype=int, ndim=2),
    joint_env: wp.array(dtype=int),
    body_com: wp.array(dtype=wp.vec3),
    joint_q_in: wp.array(dtype=wp.float32),
    v: wp.array(dtype=wp.float32),
    dt_world: wp.array(dtype=wp.float32),
    joint_q_out: wp.array(dtype=wp.float32),
):
    joint = wp.tid()
    q_start = joint_q_start[joint]
    qd_start = joint_qd_start[joint]
    axis_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
    jtype = joint_type[joint]
    # dt is per world, read through the joint's world index.
    h = dt_world[joint_env[joint]]

    if jtype == newton.JointType.PRISMATIC or jtype == newton.JointType.REVOLUTE:
        joint_q_out[q_start] = joint_q_in[q_start] + h * wp.float32(v[qd_start])
        return

    if jtype == newton.JointType.BALL:
        q = wp.quat(
            joint_q_in[q_start + 0],
            joint_q_in[q_start + 1],
            joint_q_in[q_start + 2],
            joint_q_in[q_start + 3],
        )
        w = wp.vec3(
            wp.float32(v[qd_start + 0]),
            wp.float32(v[qd_start + 1]),
            wp.float32(v[qd_start + 2]),
        )
        q_next = _quat_integrate_xyzw(q, w, h)
        joint_q_out[q_start + 0] = q_next.x
        joint_q_out[q_start + 1] = q_next.y
        joint_q_out[q_start + 2] = q_next.z
        joint_q_out[q_start + 3] = q_next.w
        return

    if jtype == newton.JointType.FREE or jtype == newton.JointType.DISTANCE:
        # `joint_q` is the body-*origin* pose; `v` is the COM twist. Advance the
        # COM, then map back through the new rotation -- the same two-step that
        # upstream's `integrate_rigid_body` performs.
        q = wp.quat(
            joint_q_in[q_start + 3],
            joint_q_in[q_start + 4],
            joint_q_in[q_start + 5],
            joint_q_in[q_start + 6],
        )
        v_com = wp.vec3(
            wp.float32(v[qd_start + 0]),
            wp.float32(v[qd_start + 1]),
            wp.float32(v[qd_start + 2]),
        )
        w = wp.vec3(
            wp.float32(v[qd_start + 3]),
            wp.float32(v[qd_start + 4]),
            wp.float32(v[qd_start + 5]),
        )
        q_next = _quat_integrate_xyzw(q, w, h)
        com = body_com[joint_child[joint]]
        p_origin = wp.vec3(
            joint_q_in[q_start + 0],
            joint_q_in[q_start + 1],
            joint_q_in[q_start + 2],
        )
        p_com_next = p_origin + wp.quat_rotate(q, com) + h * v_com
        p_origin_next = p_com_next - wp.quat_rotate(q_next, com)
        joint_q_out[q_start + 0] = p_origin_next.x
        joint_q_out[q_start + 1] = p_origin_next.y
        joint_q_out[q_start + 2] = p_origin_next.z
        joint_q_out[q_start + 3] = q_next.x
        joint_q_out[q_start + 4] = q_next.y
        joint_q_out[q_start + 5] = q_next.z
        joint_q_out[q_start + 6] = q_next.w
        return

    if jtype == newton.JointType.FIXED:
        return

    for axis in range(axis_count):
        joint_q_out[q_start + axis] = joint_q_in[q_start + axis] + h * wp.float32(v[qd_start + axis])


class SolverIntegrateMixin:
    """Position integration and the PD-target gather.

    Mixed into a solver that provides `model`, the `_target_*` gather map and
    the `_joint_env` joint -> world index map.
    """

    def _dof_position_target(self, target_q: wp.array | None) -> wp.array | None:
        """A PD position target indexed by DOF.

        Newton indexes `joint_target_q` per joint through
        `joint_target_q_start`, so a joint with more target slots than DOFs
        shifts every DOF downstream of it; the ICF kernels index targets by DOF.
        `self._target_index` (built once from the model topology by
        `dof_target_source_index`) is that gather, and is None when it would be
        the identity and the array can be handed over as-is. Re-gathered every
        step because the caller may retarget between steps.
        """
        if target_q is None or self._target_index is None:
            return target_q
        wp.launch(
            gather_dof_targets,
            dim=self.model.joint_dof_count,
            inputs=[target_q, self._target_index, self._target_pos_buf],
            device=self.model.device,
        )
        return self._target_pos_buf

    def integrate_particles(self, model, state_in, state_out, dt: float) -> None:
        """Integrate particle state with semi-implicit Euler. ICF has none."""
        return

    def _integrate_state(
        self,
        state_in: newton.State,
        state_out: newton.State,
        v: wp.array,
        dt: wp.array,
    ) -> None:
        """Advance `joint_q` onto `state_out` and publish the solved `joint_qd`.

        `dt` is a per-world f32 device array. `v` is already in Newton's
        convention and DOF order, so the velocity writeback is a straight copy.
        """
        model = self.model
        if state_out.joint_q.dtype != wp.float32 or state_out.body_q.dtype != wp.transform:
            raise TypeError("Solver output requires float32 joint_q and transform body_q.")
        wp.launch(
            _integrate_generalized_positions_semi_implicit,
            dim=model.joint_count,
            inputs=[
                model.joint_type,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_dof_dim,
                self._joint_env,
                model.body_com,
                state_in.joint_q,
                v,
                dt,
                state_out.joint_q,
            ],
            device=model.device,
        )
        if state_out.joint_qd is not v:
            wp.copy(dest=state_out.joint_qd, src=v)
        if (
            int(model.body_count) > 0
            and getattr(state_in, "body_f", None) is not None
            and getattr(state_out, "body_f", None) is not None
        ):
            wp.copy(dest=state_out.body_f, src=state_in.body_f)
        self.integrate_particles(model, state_in, state_out, dt)


__all__ = ["SolverIntegrateMixin"]
