"""Parameters of the adaptive (CENIC step-doubling) ICF solver.

Solver-law parameters stay on `IcfParams`; this dataclass holds only what the
adaptive march adds on top. The same `IcfParams` object is handed to both the
fixed and adaptive arms of a comparison, so nothing here may change the
contact law -- only the stepping scheme.

The step controller follows CENIC (arXiv:2511.08771 §V-F), whose constants are
Drake's standard step-selection logic: safety 0.9, deadband (0.9, 1.2), growth
cap 5.0, shrink clamp 0.1, second-order error estimate (p = 2).
"""

from dataclasses import dataclass

__all__ = ["IcfAdaptiveParams"]


@dataclass(frozen=True)
class IcfAdaptiveParams:
    """Every tunable of the adaptive march. Frozen; vary with `dataclasses.replace`."""

    mode: str = "adaptive"
    """`"adaptive"` runs error-controlled step doubling; `"fixed"` marches at
    `dt_inner_init` with only the non-finite guard active (no error control,
    no resizing) -- the degradation mode the wall-time floor buys."""

    tol: float = 1.0e-3
    """Accuracy target ε_acc on the position-only L∞ error estimate
    `||q_soln - q_full||_∞` (S = I, dimensionless mixed units as in the
    paper). The paper's default; calibrated per scene by the ε-sweep."""

    dt_inner_init: float = 1.0 / 90.0
    """Seed inner step [s]. The IsaacLab manager passes the fixed arm's step
    (the outer boundary), so the first attempt of a fresh world is exactly one
    fixed step; the paper's k_Init factor is subsumed by this explicit seed."""

    dt_inner_min: float = 0.0
    """Step floor [s]. A finite step at the floor is committed even when its
    error exceeds `tol` (it cannot be subdivided further), so the accuracy
    guarantee is suspended exactly there -- track the floor fraction. `0.0`
    means no floor: only `max_substeps` bounds a boundary's work."""

    dt_inner_max: float | None = None
    """Step ceiling [s]. `None` means the outer boundary; the effective
    ceiling is always `min(dt_inner_max, boundary)` so a step never crosses a
    control (ZOH action) boundary."""

    max_substeps: int = 256
    """March-iteration cap per world per boundary. A world that exhausts it
    latches `diverged` and freezes at its last committed state, clock snapped
    to the boundary -- the consumer's signal to reset that world."""

    rtol: float = 0.0
    """Relative-error mixing: each coordinate difference is divided by
    `1 + (rtol/tol)·max(|q_a|, |q_b|)`, making the accept test
    `|d| <= tol + rtol·|q|`. `0.0` (default) is the paper's absolute test."""

    def __post_init__(self):
        if self.mode not in ("adaptive", "fixed"):
            raise ValueError(f"mode must be 'adaptive' or 'fixed', got {self.mode!r}")
        if not self.dt_inner_init > 0.0:
            raise ValueError(f"dt_inner_init must be positive, got {self.dt_inner_init}")
        if self.dt_inner_min < 0.0:
            raise ValueError(f"dt_inner_min must be >= 0, got {self.dt_inner_min}")
        if not self.dt_inner_min < self.dt_inner_init:
            raise ValueError(
                f"dt_inner_min ({self.dt_inner_min}) must be strictly below "
                f"dt_inner_init ({self.dt_inner_init}): the seed must sit above the floor."
            )
        if self.dt_inner_max is not None and not self.dt_inner_init <= self.dt_inner_max:
            raise ValueError(
                f"dt_inner_init ({self.dt_inner_init}) must not exceed "
                f"dt_inner_max ({self.dt_inner_max})."
            )
        if self.max_substeps < 1:
            raise ValueError(f"max_substeps must be >= 1, got {self.max_substeps}")
        if self.rtol < 0.0:
            raise ValueError(f"rtol must be >= 0, got {self.rtol}")
