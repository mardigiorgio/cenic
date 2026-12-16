"""Per-dof constraints: PD actuation gains and near-rigid joint/velocity limits.

These are the only kernels that depend on `IcfParams.limit_beta`, which is
baked into codegen as a compile-time literal rather than passed as an
argument -- so this is the one module that keeps a `@cache` factory keyed on
it. A non-default value builds a fresh Warp module (~50-60 ms, disk-cached)
instead of costing anything per step.

`dof_constraint_terms` does *not* depend on limit_beta and lives at module
scope, because the gradient and line-search kernels both call it.
"""

# NOTE: no `from __future__ import annotations` -- see contact_law.py.
from functools import cache

import warp as wp

wp.config.enable_backward = False

scalar = wp.float32
vec3 = wp.vec3
vec2 = wp.vec2
mat33 = wp.mat33
spatial = wp.spatial_vector


@wp.func
def dof_constraint_terms(
    dt: scalar,
    v: scalar,
    g_active: int,
    K: scalar,
    b: scalar,
    e: scalar,
    l_active: int,
    u_active: int,
    vhat_l: scalar,
    vhat_u: scalar,
    Rinv: scalar,
) -> vec3:
    """Per-dof gain+limit constraint terms at a single generalized velocity v.

    Shared by `assemble_gradient_terms` (at v) and `ls_dof_contraction` (at
    v + alpha*dv). `gamma_upper` enters the impulse with a minus sign because
    the upper-limit constraint velocity is vc = -v.

    Args (all for ONE dof; units depend on joint type, see block above):
        dt:                 time step                                [s]
        v:                  generalized velocity of this dof  [m/s or rad/s]
        g_active:           1 if a PD gain acts on this dof
        K, b, e:            PD gain, bias, effort limit (units per joint type)
        l_active, u_active: 1 if lower / upper limit active (position limit,
                            velocity limit, or the tighter of the two)
        vhat_l, vhat_u:     limit breaking velocities         [m/s or rad/s]
        Rinv:               1/R limit regularization stiffness [kg or kg*m^2]

    Returns:
        vec3(impulse, hdiag, cost):
            impulse: generalized impulse on this dof     [N*s or N*m*s]
            hdiag:   diagonal Hessian contribution [N*s/m or N*m*s/rad]
            cost:    contribution to the constraint cost ℓc          [J]
    """
    impulse = scalar(0.0)
    hdiag = scalar(0.0)
    cost = scalar(0.0)

    if g_active == 1:
        y = -K * v + b
        if y < -e:
            gamma = -dt * e
            cost += gamma * (y + scalar(0.5) * e) / K
        elif y > e:
            gamma = dt * e
            cost += gamma * (y - scalar(0.5) * e) / K
        else:
            gamma = dt * y
            hdiag += dt * K
            cost += scalar(0.5) * y * y * dt / K
        impulse += gamma

    if l_active == 1 and v < vhat_l:
        dv = v - vhat_l
        cost += scalar(0.5) * dv * dv * Rinv
        impulse += -dv * Rinv  # gamma_lower
        hdiag += Rinv
    if u_active == 1:
        vc = -v
        if vc < vhat_u:
            dv = vc - vhat_u
            cost += scalar(0.5) * dv * dv * Rinv
            impulse -= -dv * Rinv  # -gamma_upper
            hdiag += Rinv

    return vec3(impulse, hdiag, cost)


@cache
def make_build_dof_constraints(limit_beta):
    """Build the joint-limit/PD constraint kernel for one `limit_beta`."""
    # -- Per-dof constraints: gains (PD actuation) and joint limits ---------
    # With one dense clique per env both are per-dof diagonal terms.
    #
    #   gains:  y = -K v + b,  gamma = dt clamp(y, -e, e),  G = dt K inside the
    #           effort limits, 0 outside. K = dt kp + kd and
    #           b = kp (qd - q0) + kd vd + u_ff are the raw PD gains: no
    #           near-rigid modulation is applied to them.
    #   limits: near-rigid only, R = eps diag(A)^-1 with eps = beta²/(4 pi²),
    #           and vhat_l = (ql - q0)/(dt (1+beta)),
    #           vhat_u = (q0 - qu)/(dt (1+beta)). Per side,
    #           gamma = -(vc - vhat)/R and G = 1/R when vc < vhat, else 0.
    #           There is no compliance from joint_limit_ke/kd, no activation
    #           window: `limit_beta` alone sets the softness.
    #   velocity
    #   limits: the same two half-spaces with vhat_l = vhat_u = -vmax, so
    #           `dof_constraint_terms` needs no third clique and the line search
    #           no extra work. A velocity limit needs no coordinate and no bias
    #           term -- there is no position error to drive out -- so `dt` and
    #           `limit_beta`'s bias denominator do not enter it; only eps does,
    #           through the shared R. Where both limits arm a side the tighter
    #           (larger) vhat wins, which is exactly the intersection of the two
    #           half-spaces.
    #
    # The combined per-dof impulse, entering ∇ℓ = A v - r - impulse, is
    #   impulse = gamma_gain + gamma_lower - gamma_upper,
    # and the combined diagonal Hessian term is G_gain + G_lower + G_upper.
    #
    # Units depend on the dof's joint type. For a prismatic dof the
    # generalized coordinate is a length [m] and velocity [m/s]; for a
    # revolute dof an angle [rad] and [rad/s]. Correspondingly:
    #   gain_K  = dt*kp + kd   [N*s/m]    (prismatic)  / [N*m*s/rad] (revolute)
    #   gain_b  = kp*(qd-q0)+kd*vd+u_ff   [N] (prismatic) / [N*m] (revolute)
    #   gain_e  = effort limit            [N] (prismatic) / [N*m] (revolute)
    #   limit_vhat_{lower,upper}          [m/s] (prismatic) / [rad/s] (revolute)
    #   limit_Rinv = 1/R                  [kg] (prismatic) / [kg*m^2] (revolute)
    # gamma (impulse) is [N*s] or [N*m*s] accordingly; per-dof Hessian G is
    # [N*s/m] or [N*m*s/rad]. The per-dof gradient/Hessian assembly treats
    # these as diagonal entries (each dof is its own clique row).

    # Limit regularization eps = beta²/(4 pi²) * (1 + beta/pi), with beta
    # `IcfParams.limit_beta`,
    # closed over from this factory's cache key; eps is computed in Python for
    # full precision in kernel codegen.
    _PI = 3.141592653589793
    _LIMIT_BETA = float(limit_beta)
    _LIMIT_EPS = _LIMIT_BETA * _LIMIT_BETA / (4.0 * _PI * _PI) * (1.0 + _LIMIT_BETA / _PI)

    # Newton spells "unlimited" as +/-MAXVAL = +/-1e10, not +/-inf, so an
    # `isfinite` test passes on every unlimited dof and would arm both sides of
    # a limit that was never authored. Mirrors `model_types.LIMIT_SENTINEL`;
    # keep the two in step.
    _LIMIT_SENTINEL = 0.5e10

    # Newton spells "no *velocity* limit" differently again: `velocity_limit`
    # defaults to 1e6, not to +/-MAXVAL, so the position sentinel would arm a
    # velocity limit on every unlimited dof. Mirrors
    # `model_types.VELOCITY_LIMIT_SENTINEL`; keep the two in step.
    _VELOCITY_LIMIT_SENTINEL = 0.5e6

    @wp.kernel(module="unique")
    def build_dof_constraints(
        pd_enabled: int,
        limits_enabled: int,
        velocity_limits_enabled: int,
        dof_per_env: int,
        dt_world: wp.array(dtype=scalar),
        mode_none: int,
        dof_coord_index: wp.array(dtype=int),
        joint_target_mode: wp.array(dtype=int),
        joint_target_ke: wp.array(dtype=float),
        joint_target_kd: wp.array(dtype=float),
        joint_effort_limit: wp.array(dtype=float),
        joint_q: wp.array(dtype=scalar),
        joint_target_pos: wp.array(dtype=float),
        joint_target_vel: wp.array(dtype=float),
        joint_act: wp.array(dtype=float),
        limit_supported: wp.array(dtype=int),
        joint_limit_lower: wp.array(dtype=float),
        joint_limit_upper: wp.array(dtype=float),
        joint_limit_ke: wp.array(dtype=float),
        joint_velocity_limit: wp.array(dtype=float),
        a_inv_diag: wp.array(dtype=scalar, ndim=2),
        gain_active: wp.array(dtype=int, ndim=2),
        gain_K: wp.array(dtype=scalar, ndim=2),
        gain_b: wp.array(dtype=scalar, ndim=2),
        gain_e: wp.array(dtype=scalar, ndim=2),
        limit_lower_active: wp.array(dtype=int, ndim=2),
        limit_upper_active: wp.array(dtype=int, ndim=2),
        limit_vhat_lower: wp.array(dtype=scalar, ndim=2),
        limit_vhat_upper: wp.array(dtype=scalar, ndim=2),
        limit_Rinv: wp.array(dtype=scalar, ndim=2),
    ):
        env, i = wp.tid()
        if i >= dof_per_env:
            return

        dt = dt_world[env]
        dof = env * dof_per_env + i
        coord = dof_coord_index[dof]

        gain_active[env, i] = 0
        gain_K[env, i] = scalar(0.0)
        gain_b[env, i] = scalar(0.0)
        gain_e[env, i] = scalar(0.0)
        limit_lower_active[env, i] = 0
        limit_upper_active[env, i] = 0
        limit_vhat_lower[env, i] = scalar(0.0)
        limit_vhat_upper[env, i] = scalar(0.0)
        limit_Rinv[env, i] = scalar(0.0)

        # Gains (PD actuation).
        # No re-indexing: dof order is Newton's throughout, so a dof indexes its
        # own entry of the model's per-dof PD arrays.
        if pd_enabled != 0 and joint_target_mode[dof] != mode_none:
            kp = scalar(joint_target_ke[dof])
            kd = scalar(joint_target_kd[dof])
            gate = 1
            if kp <= scalar(0.0) and kd <= scalar(0.0):
                gate = 0
            if coord < 0 and kp > scalar(0.0):
                gate = 0  # Position gain needs a coordinate.
            if gate == 1:
                K = dt * kp + kd
                if K > scalar(0.0):
                    q0 = scalar(0.0)
                    qd = scalar(0.0)
                    if coord >= 0:
                        q0 = joint_q[coord]
                        qd = scalar(joint_target_pos[dof])
                    vd = scalar(joint_target_vel[dof])
                    u0 = scalar(joint_act[dof])
                    gain_active[env, i] = 1
                    gain_K[env, i] = K
                    gain_b[env, i] = kp * (qd - q0) + kd * vd + u0
                    gain_e[env, i] = scalar(joint_effort_limit[dof])

        # Position and velocity limits, near-rigid, built in registers because
        # the two share the same pair of half-spaces (the ke > 0 gate preserves
        # the scene's SAP semantics of "this joint has a limit"; ICF itself does
        # not use ke/kd compliance).
        if (limits_enabled != 0 or velocity_limits_enabled != 0) and limit_supported[dof] == 1:
            l_active = int(0)
            u_active = int(0)
            vhat_l = scalar(0.0)
            vhat_u = scalar(0.0)
            R = scalar(_LIMIT_EPS) * wp.max(a_inv_diag[env, i], scalar(1.0e-20))
            Rinv = scalar(1.0) / R

            if limits_enabled != 0 and coord >= 0 and joint_limit_ke[dof] > 0.0:
                q0 = joint_q[coord]
                denom = dt * (scalar(1.0) + scalar(_LIMIT_BETA))
                lower = scalar(joint_limit_lower[dof])
                upper = scalar(joint_limit_upper[dof])
                if wp.isfinite(lower) and lower > scalar(-_LIMIT_SENTINEL):
                    l_active = 1
                    vhat_l = (lower - q0) / denom
                if wp.isfinite(upper) and upper < scalar(_LIMIT_SENTINEL):
                    u_active = 1
                    vhat_u = (q0 - upper) / denom

            # Velocity limit |v| <= vmax, i.e. v >= -vmax and vc = -v >= -vmax:
            # the *same* two half-spaces the position limit uses, with a
            # constant vhat and no bias denominator (there is no position error
            # to drive out). Where a position limit already claimed a side, the
            # binding bound is the larger vhat -- both are lower bounds on the
            # same scalar, so their max is exactly the intersection, and one
            # near-rigid penalty enforces it.
            if velocity_limits_enabled != 0:
                vmax = scalar(joint_velocity_limit[dof])
                if vmax < scalar(_VELOCITY_LIMIT_SENTINEL):
                    vhat_v = -vmax
                    if l_active == 1:
                        vhat_l = wp.max(vhat_l, vhat_v)
                    else:
                        l_active = 1
                        vhat_l = vhat_v
                    if u_active == 1:
                        vhat_u = wp.max(vhat_u, vhat_v)
                    else:
                        u_active = 1
                        vhat_u = vhat_v

            limit_lower_active[env, i] = l_active
            limit_upper_active[env, i] = u_active
            limit_vhat_lower[env, i] = vhat_l
            limit_vhat_upper[env, i] = vhat_u
            if l_active == 1 or u_active == 1:
                limit_Rinv[env, i] = Rinv

    return build_dof_constraints
