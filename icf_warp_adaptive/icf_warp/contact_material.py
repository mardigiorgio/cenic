"""Per-shape friction lookup and pair combination for contact patches.

Friction is the one contact-material property ICF reads per shape from the
Newton model (`shape_material_mu`), as SolverMuJoCo also does; stiffness and
damping are global and come from `IcfParams`. `shape_material_ke`/`kd` are
deliberately ignored: they carry `ModelBuilder.ShapeConfig` defaults tuned for
penalty solvers (`ke = 2.5e3` N/m, combining to `k = 1250` N/m, which leaves a
27 kg quadruped resting 53 mm through 20 mm feet). SolverMuJoCo ignores them
too. See `IcfParams.contact_stiffness`.

`_resolve_contact_shape_mu` hands back the model's own `shape_material_mu`
array rather than a copy of it wherever it can, so friction written in place
into the model — how Isaac Lab randomizes it — reaches the kernels on the next
step. See that function for the one case that owns its values.

Also holds `_contact_env_from_shapes`, the shape -> body -> environment lookup
the patch grouping passes share.
"""
from __future__ import annotations

import numpy as np
import warp as wp

wp.config.enable_backward = False


def _shape_mu_numpy(model) -> np.ndarray:
    arr = model.shape_material_mu
    if arr is None:
        return np.empty((0,), dtype=np.float32)
    try:
        return np.asarray(arr.numpy(), dtype=np.float32).reshape(-1)
    except Exception:  # noqa: BLE001 - any unreadable array means "no per-shape friction"
        return np.empty((0,), dtype=np.float32)


def _infer_contact_mu_fallback(model, default: float) -> float:
    """Smallest positive per-shape friction on the model, or `default`.

    `default` is required: `IcfParams.contact_friction_fallback` owns that
    number, and a default here would be a second copy of it.
    """
    mu_np = _shape_mu_numpy(model)
    positive = mu_np[mu_np > 0.0]
    if positive.size == 0:
        return float(default)
    return float(np.min(positive))


def _resolve_contact_shape_mu(model, mu: float, *, override: bool) -> wp.array:
    """Per-shape friction coefficient as an f32 array the patch kernels read.

    Friction is the one contact material ICF reads off the model per-shape;
    stiffness and Hunt & Crossley dissipation are global (see
    `icf_warp/params.py`).

    This returns `model.shape_material_mu` *itself* wherever the model's own
    values are the ones to use, rather than a copy of them. That aliasing is
    what makes friction domain randomization work: a host that writes new mu
    in place into the model array — which is exactly what Isaac Lab's
    `randomize_rigid_body_material` event term does, through a binding onto
    `Model.shape_material_mu` — is seen on the very next step, with no
    `notify_model_changed` round trip and no per-step copy. Snapshotting here
    instead does not fail, it silently pins friction at its build-time values.

    `override` is `params.contact_friction is not None`, and `mu` the resolved
    scalar. An override replaces the model's values only where those are
    uniform; heterogeneous per-shape friction always wins, as documented on
    `IcfParams.contact_friction`. Only that uniform-override case owns its
    array, and it is the one case that does *not* track later model writes —
    which is the point of asking for an override.

    A model with no per-shape array at all gets a zero-length array, and every
    contact falls back to `mu` in the kernel.
    """
    model_mu = model.shape_material_mu
    if model_mu is None or int(getattr(model_mu, "size", 0)) == 0:
        return wp.full((0,), float(mu), dtype=wp.float32, device=model.device)
    if not override:
        return model_mu

    mu_np = _shape_mu_numpy(model)
    if mu_np.size == 0:
        return wp.full((0,), float(mu), dtype=wp.float32, device=model.device)
    if bool(np.allclose(mu_np, mu_np[0], rtol=0.0, atol=1.0e-7)):
        device = getattr(model_mu, "device", model.device)
        return wp.full(mu_np.shape, float(mu), dtype=wp.float32, device=device)
    return model_mu


@wp.func
def _shape_mu_or_fallback(
    shape_material_mu: wp.array(dtype=wp.float32),
    shape: int,
    fallback_mu: float,
) -> wp.float32:
    value = wp.float32(fallback_mu)
    if shape >= 0:
        value = wp.float32(shape_material_mu[shape])
    value = max(value, wp.float32(0.0))
    return value


@wp.func
def _combine_mu(mu0: wp.float32, mu1: wp.float32) -> wp.float32:
    denom = mu0 + mu1
    if denom <= wp.float32(1.0e-12):
        return wp.float32(0.0)
    return wp.float32(2.0) * mu0 * mu1 / denom


@wp.func
def _contact_mu_pair(
    shape_material_mu: wp.array(dtype=wp.float32),
    shape0: int,
    shape1: int,
    fallback_mu: float,
) -> wp.float32:
    mu0 = _shape_mu_or_fallback(shape_material_mu, shape0, fallback_mu)
    mu1 = _shape_mu_or_fallback(shape_material_mu, shape1, fallback_mu)
    return _combine_mu(mu0, mu1)


@wp.func
def _contact_env_from_shapes(
    bodies_per_env: int,
    shape_body: wp.array(dtype=int),
    shape0: int,
    shape1: int,
) -> int:
    b0 = -1
    b1 = -1
    if shape0 >= 0:
        b0 = shape_body[shape0]
    if shape1 >= 0:
        b1 = shape_body[shape1]

    env = -1
    if b0 >= 0:
        env = b0 // bodies_per_env
    elif b1 >= 0:
        env = b1 // bodies_per_env
    if env < 0:
        return -1
    if b0 >= 0 and b0 // bodies_per_env != env:
        return -1
    if b1 >= 0 and b1 // bodies_per_env != env:
        return -1
    return env
