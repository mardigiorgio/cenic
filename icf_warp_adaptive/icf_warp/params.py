"""Every tunable parameter of the ICF solver, in one struct.

`IcfParams` is the single definition of every default in `icf_warp/`. The
internal stages (`IcfContactPatches`, `IcfContactSolve`) take it as a *required*
argument, so a second set of defaults cannot appear and drift.

    SolverICF(model)                                     # all defaults
    SolverICF(model, params=IcfParams(contact_stiffness=1.0e6))

The struct is frozen; derive variants with `dataclasses.replace`.

To add a parameter: add a field here with its units in the docstring and read it
at the point of use. Do not put a default in a function signature.

Sections below, in order: contact law, constraint regularization, Newton
convergence, exact line search, linear solve, capacity. Symbols and units follow
`docs/icf.md`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class IcfParams:
    """Every tunable of the ICF solver. Frozen; vary with `dataclasses.replace`."""

    # ---- Contact law ---------------------------------------------------
    #
    # Contact compliance is global. Newton's per-shape `shape_material_ke`/`kd`
    # carry `ModelBuilder.ShapeConfig` defaults tuned for penalty solvers
    # (ke = 2.5e3 N/m, i.e. k = 1250 N/m combined) and are ignored, as
    # SolverMuJoCo also ignores them. Friction is the exception and *is* read
    # per-shape from `shape_material_mu`.

    contact_stiffness: float = 1.0e5
    """Linear contact stiffness `k` [N/m], applied to every rigid contact.

    Sets how deeply bodies rest: static penetration is `load / k` per contact.
    The default leaves a 27 kg quadruped ~0.7 mm penetrated across four feet.
    Raising it reduces penetration but stiffens the Newton system.

    Overridden per-contact by Newton's hydroelastic `rigid_contact_stiffness`
    where that is non-zero (see the tangent-vs-secant factor of 2 in
    `patches.py`).
    """

    max_hydroelastic_stiffness: float = 1.0e4
    """Ceiling on the per-contact hydroelastic stiffness `k` [N/m].

    Applies only where Newton supplies a non-zero `rigid_contact_stiffness`, and
    after the secant->tangent doubling: `k = min(2*kc, max_hydroelastic_stiffness)`.
    A hydroelastic stiffness scales with contact area and elastic modulus, so a
    large patch on a stiff material can reach orders of magnitude above the
    global default and make the Newton system ill-conditioned; this bounds that.
    Raising the cap tracks the pressure field more faithfully at the cost of
    conditioning. Contacts without a hydroelastic stiffness are not capped.
    """

    use_per_contact_stiffness: bool = True
    """Whether to honor Newton's per-contact `rigid_contact_stiffness` [-].

    Set `False` to ignore it and apply `contact_stiffness` to every contact,
    which isolates the compliant contact law from the hydroelastic pressure
    field when diagnosing a scene that gains energy or settles oddly.
    """

    contact_hc_dissipation: float = 10.0
    """Hunt & Crossley dissipation `d` [s/m], applied to every rigid contact.

    Sets how much energy an impact loses: HC restitution goes roughly as
    `1 - (8/15)*d*v`, so `d` near zero is nearly elastic (bouncy) and larger `d`
    settles faster. This is a rate per unit approach velocity, not a time
    constant.
    """

    contact_stiction_tolerance: float = 1.0e-4
    """Regularized-friction slip scale `vs` [m/s] — the "stiction velocity".

    Tangential speeds below `vs` are treated as sticking: the Stribeck
    interpolation of `mu` and the soft-norm regularization of the friction cone
    both use it as their scale. Smaller is closer to exact Coulomb stiction but
    worse conditioned. Despite the name it is a velocity, not a convergence
    criterion.

    The effective scale is `max(contact_stiction_tolerance, mu * Rt * n0)`, so a
    contact carrying a large normal impulse regularizes on the SAP scale.
    """

    contact_sigma: float = 1.0e-3
    """Friction regularization `sigma` [-], via `Rt = sigma * w` [1/kg].

    `w` is the patch's RMS Delassus (an inverse mass), so `Rt` scales the
    friction regularization with the contact's effective inertia rather than
    fixing it in absolute units. Dimensionless.
    """

    contact_friction: float | None = None
    """Friction coefficient `mu` [-] to use where the model does not author one.

    `None` (default) reads `shape_material_mu` off the model — the array
    itself, so friction written into the model later is live (see
    `contact_material._resolve_contact_shape_mu`).

    Passing a value applies it to shapes with no valid material index, and
    replaces the model's per-shape values when those are uniform. A model with
    *heterogeneous* per-shape friction always keeps its own values — this is a
    fallback, not an override. That uniform-replacement case is the one place
    friction stops tracking the model, which is the point of overriding it:
    setting this and randomizing the model's friction are contradictory.
    """

    contact_mu_dynamic_ratio: float = 1.0
    """Ratio `mu_dynamic / mu_static` [-] of the two friction coefficients.
    In `(0, 1]`.

    The model authors one friction coefficient per shape
    (`shape_material_mu`, and Newton has no second field), so it is taken as
    the *static* coefficient — as Isaac Lab does, whose material randomization
    samples `static_friction_range` into that array — and the dynamic one is
    this fraction of it, globally. `1.0` (the default) is a single Coulomb
    coefficient and the Stribeck interpolation is then exactly a no-op.

    Below 1 the combined `mu` decays from static to dynamic as the lagged
    tangential speed grows, which is what produces stick-slip. The transition
    is centred at `10 * contact_stiction_tolerance` (1 mm/s by default) and
    shares that scale — there is no separate Stribeck velocity. Values above 1
    are rejected: dynamic friction exceeding static is not a Stribeck curve,
    and the mistake is otherwise silent.
    """

    contact_friction_fallback: float = 0.1
    """Last-resort `mu` [-] for a contact whose shape has no material at all.

    Used when `contact_friction is None` and the model authors no positive
    friction on any shape. It only ever reaches a contact the kernel cannot
    look up per-shape — one with a negative shape index, or a model carrying no
    `shape_material_mu` array. A model that authors `mu = 0` on every shape is
    taken at its word and is frictionless; this does not override it.
    """

    # ---- Constraint regularization -------------------------------------

    limit_beta: float = 0.1
    """Joint-limit constraint stabilization `beta` [-].

    Sets the limit regularization `eps = beta^2/(4*pi^2) * (1 + beta/pi)` and the
    bias denominator `dt*(1 + beta)`. Larger `beta` is a softer, more damped
    limit; smaller is stiffer and closer to a hard stop.

    Unlike every other field here this one is baked into the generated kernels:
    it is part of the `_make_icf_kernel_table` cache key, so the constants stay
    compile-time literals. A non-default value builds a fresh Warp module the
    first time it is used (~50-60 ms, cached on disk) rather than costing
    anything per step.
    """

    hessian_jacobi_shift: float = 1.0e-6
    """Relative shift on the Jacobi-scaled Hessian diagonal [-].

    The dense solve factors `S H S` with `S = diag(1/sqrt(H_ii))`, whose diagonal
    is 1 by construction, so this lifts every eigenvalue by exactly this much,
    independent of the model's units or mass scale.

    It is non-zero by default because the factorization must not fail: `H`
    combines an articulated mass matrix (whose lightest DOFs can be ~1e-6) with
    contact terms reaching ~1e4 at hydroelastic stiffnesses, and even after the
    Jacobi rescaling a pivot can land within f32 rounding of zero, where
    `wp.tile_cholesky` returns NaN. 1e-6 is below the f32 noise floor of a
    well-conditioned solve and enough to keep a badly-conditioned one factorable;
    larger values perturb the Newton direction and cost iterations.

    This is a margin, not a guarantee. The solve additionally falls back to a
    preconditioned steepest-descent direction whenever a factorization still
    comes back unusable (see `icf/linalg.py`), so a model conditioned beyond f32
    degrades in convergence rate rather than producing NaN.
    """

    # ---- Newton convergence ---------------------------------------------

    newton_max_iterations: int = 100
    """Maximum Newton iterations per step [-]."""

    newton_tolerance: float = 1e-5
    """Newton convergence tolerance [-]. The only Newton tolerance there is.

    The solve forms one threshold per step,
    `scaled_tol = newton_tolerance * max(1, ||D r||)` with `D = diag(A)^(-1/2)`
    and `r = A v0 + dt*tau`, and stops an env as soon as any of three residuals falls to
    it (`update_active_conditional` in `kernels_newton.py`):

      - gradient:  `||D g|| <= scaled_tol`
      - cost:      `sqrt(2*(l_{k-1} - l_k)) <= scaled_tol`
      - step size: `||D^-1 dv|| <= scaled_tol`

    All three are the same quantity in the same units — a D-weighted gradient
    norm — which is why one number drives them all. A Newton step with exact line
    search decreases the cost by about half the Newton decrement squared, so
    `sqrt(2*dl)` is a norm rather than an energy. (The kernel tests the squared
    form `l_{k-1} - l_k <= scaled_tol^2/2` to skip a square root.)

    The default is 1e-5 because the solve is f32 throughout (eps ~1.2e-7): the
    D-scaled gradient floors near f32 epsilon relative to the problem scale, so
    on stiff problems the gradient criterion never trips and the cost or
    step-size criterion is what stops the env. Asking for a tolerance below that floor buys nothing
    but iterations.
    """

    # ---- Exact line search ------------------------------------------------
    #
    # The line search finds the root of the directional derivative, not an
    # Armijo point, so its tolerance is on the step size, not a cost decrease.

    line_search_max_iterations: int = 100
    """Maximum line-search (root-bracketing) iterations per Newton step [-]."""

    line_search_alpha_max: float = 1.0
    """Largest step size the line search may return [-].

    1.0 caps at the full Newton step; values above 1 permit overshoot.
    """

    line_search_tolerance: float = 1.0e-5
    """Line-search step-size tolerance [-]."""

    # ---- Newton-direction linear solve ------------------------------------

    cholesky_block_size: int | None = None
    """Tile width of the blocked dense Cholesky [-]; `None` picks it from the
    per-env DOF count."""

    # ---- Capacity ----------------------------------------------------------

    max_rigid_contact: int = 128
    """Per-world rigid-contact budget [-].

    Sizes the pair/patch pools and Newton's own contact buffer. Contacts beyond
    it are dropped, so raise it for dense manifolds; it costs memory linearly.
    """

    def __post_init__(self) -> None:
        for name in (
            "contact_stiffness",
            "max_hydroelastic_stiffness",
            "contact_stiction_tolerance",
            "contact_sigma",
            "newton_tolerance",
            "line_search_tolerance",
            "line_search_alpha_max",
        ):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}.")
        if not 0.0 < self.contact_mu_dynamic_ratio <= 1.0:
            raise ValueError(
                "contact_mu_dynamic_ratio must be in (0, 1], got "
                f"{self.contact_mu_dynamic_ratio!r}."
            )
        for name in (
            "contact_hc_dissipation",
            "contact_friction_fallback",
            "limit_beta",
            "hessian_jacobi_shift",
        ):
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)!r}.")
        if self.contact_friction is not None and not self.contact_friction >= 0.0:
            raise ValueError(
                f"contact_friction must be non-negative, got {self.contact_friction!r}."
            )

        for name in ("newton_max_iterations", "line_search_max_iterations", "max_rigid_contact"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}.")
        if self.cholesky_block_size is not None and not self.cholesky_block_size > 0:
            raise ValueError(
                f"cholesky_block_size must be positive or None, got {self.cholesky_block_size!r}."
            )


__all__ = ["IcfParams"]
