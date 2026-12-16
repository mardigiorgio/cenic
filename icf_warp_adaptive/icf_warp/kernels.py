"""The ICF kernel table.

The kernels themselves live in four topic modules; this assembles them into the
flat namespace `IcfContactSolve` launches from:

  contact_law.py         Hunt & Crossley normal impulse, derivative, potential
  kernels_contact.py     body velocities, patch quantities, per-pair Hessians
  kernels_dof.py         PD gains and joint limits  (the only limit_beta users)
  kernels_newton.py      gradient/Hessian assembly, convergence, state setup
  kernels_linesearch.py  the exact line search

Only `build_dof_constraints` depends on `limit_beta` -- it is emitted as a
compile-time literal rather than a kernel argument -- so it is the one kernel in
this table built through a factory. Everything else is defined once at module
scope. The line search's `ls_solve_tiled` is a factory too, but
`IcfContactSolve` builds it directly: it is the one kernel whose launch this
table cannot describe, because it needs a `block_dim` as well.

Frames (W/A/B/C/Ab), units, and the `[w(3); v(3)]` spatial ordering are defined
in `docs/icf.md`; each kernel documents its arguments against that.
"""

from dataclasses import dataclass
from functools import cache

import warp as wp

from icf_warp import kernels_contact as _contact
from icf_warp import kernels_linesearch as _ls
from icf_warp import kernels_newton as _newton
from icf_warp.kernels_dof import make_build_dof_constraints

wp.config.enable_backward = False


@dataclass(frozen=True)
class IcfKernels:
    """Every kernel `IcfContactSolve` launches, plus the Warp types it sizes
    buffers with. Frozen so a missing kernel is an AttributeError at build
    time rather than a silently absent table entry."""

    scalar: type
    vec3: type
    mat33: type
    spatial: type

    # contact
    body_spatial_velocities: object
    advance_body_velocities: object
    eval_patch_quantities: object
    accumulate_patch_hessian_dense: object
    patch_relative_velocities: object
    # per-dof constraints
    build_dof_constraints: object
    # newton loop
    compute_scale_and_tolerance: object
    init_newton_state: object
    assemble_gradient_terms: object
    update_active_conditional: object
    pack_patch_hessian_products: object
    hessian_from_products: object
    # line search
    reduce_patch_cost: object
    ls_momentum_coeffs: object
    ls_commit: object


@cache
def _make_icf_kernel_table(limit_beta) -> IcfKernels:
    """The kernel set for one `limit_beta` (`IcfParams.limit_beta`).

    Cached on `limit_beta` because that constant is baked into the joint-limit
    kernel's codegen. It is required, with no default, because `IcfParams` owns
    that number and a default here would be a second copy of it.
    """
    return IcfKernels(
        scalar=wp.float32,
        vec3=wp.vec3,
        mat33=wp.mat33,
        spatial=wp.spatial_vector,
        body_spatial_velocities=_contact.body_spatial_velocities,
        advance_body_velocities=_contact.advance_body_velocities,
        eval_patch_quantities=_contact.eval_patch_quantities,
        accumulate_patch_hessian_dense=_contact.accumulate_patch_hessian_dense,
        patch_relative_velocities=_contact.patch_relative_velocities,
        build_dof_constraints=make_build_dof_constraints(limit_beta),
        compute_scale_and_tolerance=_newton.compute_scale_and_tolerance,
        init_newton_state=_newton.init_newton_state,
        assemble_gradient_terms=_newton.assemble_gradient_terms,
        update_active_conditional=_newton.update_active_conditional,
        pack_patch_hessian_products=_newton.pack_patch_hessian_products,
        hessian_from_products=_newton.hessian_from_products,
        reduce_patch_cost=_ls.reduce_patch_cost,
        ls_momentum_coeffs=_ls.ls_momentum_coeffs,
        ls_commit=_ls.ls_commit,
    )


__all__ = ["IcfKernels", "_make_icf_kernel_table"]
