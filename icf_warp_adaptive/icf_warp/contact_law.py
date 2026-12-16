"""Discrete Hunt & Crossley contact law (lagged), normal direction.

The constitutive core of ICF's compliant contact: the normal impulse, its
derivative w.r.t. normal velocity, and its antiderivative (the normal
potential the exact line search integrates).

Frames and units follow `docs/icf.md`.
"""

# NOTE: no `from __future__ import annotations` -- Warp resolves the type
# annotations below at definition time, and PEP 563 would turn them into
# strings.
import warp as wp

wp.config.enable_backward = False

scalar = wp.float32
vec3 = wp.vec3
vec2 = wp.vec2
mat33 = wp.mat33
spatial = wp.spatial_vector

# 2/3 appears in the Hunt & Crossley potential's cubic term.
_TWO_THIRDS = 2.0 / 3.0


@wp.func
def hc_impulse_and_derivative(
    dt: scalar, vn: scalar, fe0: scalar, k: scalar, d: scalar
) -> vec2:
    """Discrete normal impulse of the lagged Hunt & Crossley model, and its
    derivative w.r.t. the normal velocity.

        gamma_n(vn) = dt * (fe0 - dt*k*vn)_+ * (1 - d*vn)_+        [N*s]

    where (x)_+ = max(0, x).

    Args:
        dt:  time step delta-t                                    [s]
        vn:  normal contact velocity, = v_AcBc_W . nhat_AB_W,
             positive when the bodies separate                    [m/s]
        fe0: previous-step elastic normal force, = k*phi_icf; SIGNED (negative
             when the effective surfaces are separated). The (fe0 - dt*k*vn)_+
             clamp below handles the separated case; friction uses (fe0)_+. [N]
        k:   linear contact stiffness                             [N/m]
        d:   Hunt & Crossley dissipation                          [s/m]

    Returns:
        vec2(gamma_n, d gamma_n / d vn) = (normal impulse [N*s], its slope
        [N*s^2/m]). Both zero outside the active region.
    """
    fe = fe0 - dt * k * vn
    if fe <= scalar(0.0):
        return vec2(scalar(0.0), scalar(0.0))
    damping = scalar(1.0) - d * vn
    if damping <= scalar(0.0):
        return vec2(scalar(0.0), scalar(0.0))
    gn = dt * fe * damping
    dgn_dvn = -dt * (k * dt * damping + d * fe)
    return vec2(gn, dgn_dvn)


@wp.func
def hc_antiderivative(
    dt: scalar, vn: scalar, fe0: scalar, k: scalar, d: scalar
) -> scalar:
    """Antiderivative N(vn) of the normal impulse (dN/dvn = gamma_n).

    This is the negative of the normal-direction constraint potential. N is
    constant beyond the breaking velocity v_hat = min(vx, vd); the 1e-20 guards
    push v_hat to a huge number in the rigid (k->0) or dissipation-free (d->0)
    limits.

    Args:
        Same as `hc_impulse_and_derivative`: dt [s], vn [m/s], fe0 [N],
        k [N/m], d [s/m].

    Returns:
        N(vn), the normal antiderivative                          [N*m] (= J)
    """
    vd = scalar(1.0) / (d + scalar(1.0e-20))
    vx = fe0 / dt / (k + scalar(1.0e-20))
    v_hat = wp.min(vx, vd)
    v = wp.min(vn, v_hat)
    df = -dt * k * v
    return dt * (
        v * (fe0 + scalar(0.5) * df)
        - d * v * v / scalar(2.0) * (fe0 + scalar(_TWO_THIRDS) * df)
    )
