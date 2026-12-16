"""Newton-loop kernels: state setup, gradient/Hessian assembly, convergence.

The gradient is `A v - r - impulse`; `assemble_gradient_terms` accumulates the
constraint impulse from the patches and the per-dof terms into it, and
`make_tiled_hessian_assembly` builds the Hessian `A + Sum_p X_p' G_Bp X_p + diag`
one environment per cooperative tile, staging its GEMM operands in shared memory;
`pack_patch_hessian_products` / `hessian_from_products` are the thread-per-entry
fallback for environments too wide to hold that tile, and the only reason
`J_pack` / `GJ_pack` exist at all. `update_active_conditional` runs the three-criterion
stopping test that drives the CUDA-graph conditional.
"""

# NOTE: no `from __future__ import annotations` -- see contact_law.py.
from functools import cache

import warp as wp

from icf_warp.kernels_contact import JAC_ROW_ANG, JAC_ROW_LIN, jac_rows3
from icf_warp.kernels_dof import dof_constraint_terms
from icf_warp.spatial import _ang, _lin, _spatial

wp.config.enable_backward = False

scalar = wp.float32
vec3 = wp.vec3
vec2 = wp.vec2
mat33 = wp.mat33
spatial = wp.spatial_vector


@wp.kernel(module="unique")
def compute_scale_and_tolerance(
    dof_per_env: int,
    tolerance: scalar,
    a_env: wp.array(dtype=scalar, ndim=3),
    r_env: wp.array(dtype=scalar, ndim=2),
    d_scale: wp.array(dtype=scalar, ndim=2),
    a_inv_diag: wp.array(dtype=scalar, ndim=2),
    scaled_tolerance: wp.array(dtype=scalar),
):
    # The step's convergence scale, one thread per env:
    #   D = diag(A)^(-1/2),  scaled_tol = eps * max(1, ||D r||).
    # D makes D*grad and D^-1*v dimensionless, so one tolerance can serve
    # every convergence criterion. Also emits diag(A)^-1, the Delassus
    # approximation the limit constraints use.
    # Args:
    #   tolerance:        dimensionless solver tolerance eps             [-]
    #   a_env[e,i,j]:     per-env dynamics matrix A = M + dt*D (SPD); the
    #                     diagonal is generalized inertia [kg or kg*m^2]
    #   r_env[e,i]:       residual r = A v0 + dt*tau       [N*s, N*m*s]
    # Outputs:
    #   d_scale[e,i]:     D_ii = diag(A)^(-1/2), unit-normalizing scale; D
    #                     makes D*grad and D^-1*v dimensionless          [-]
    #   a_inv_diag[e,i]:  diag(A)^-1, Delassus approx [1/kg or 1/(kg*m^2)]
    #   scaled_tolerance[e]: eps * max(1, ||D r||), the absolute
    #                     stopping threshold for the D-scaled gradient norm
    env = wp.tid()
    norm_sq = scalar(0.0)
    for i in range(dof_per_env):
        aii = a_env[env, i, i]
        aii = max(aii, scalar(1.0e-20))
        di = scalar(1.0) / wp.sqrt(aii)
        d_scale[env, i] = di
        a_inv_diag[env, i] = di * di
        ri = r_env[env, i]  # r precomputed by inverse dynamics; no matvec.
        norm_sq += di * ri * di * ri
    scale = wp.sqrt(norm_sq)
    scale = max(scale, scalar(1.0))
    scaled_tolerance[env] = tolerance * scale


@wp.kernel(module="unique")
def init_newton_state(
    newton_active: wp.array(dtype=int),
    converged_env: wp.array(dtype=int),
    iterations_env: wp.array(dtype=int),
    ls_iterations_total: wp.array(dtype=int),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
):
    # Per-env Newton state at the top of a solve. Every env starts active,
    # including one with no constraints at all: its ell is the plain
    # quadratic 1/2 v'A v - r'v, so the first Newton direction is the exact
    # step to A^-1 r and it converges after that one iteration -- the same
    # answer a direct linear solve gives, by the same factorization.
    env = wp.tid()
    iterations_env[env] = 0
    ls_iterations_total[env] = 0
    newton_active[env] = 1
    converged_env[env] = 0
    momentum_cost[env] = scalar(0.0)
    cost_c[env] = scalar(0.0)


@wp.kernel(module="unique")
def deactivate_masked_worlds(
    world_active: wp.array(dtype=int),
    newton_active: wp.array(dtype=int),
    converged_env: wp.array(dtype=int),
):
    # March-level dropout: a world that has already reached its control
    # boundary (world_active == 0) does no useful solve -- the march's commit
    # mask discards its eval either way -- so start it converged and inactive
    # and let every masked kernel in the Newton loop skip it. Active worlds
    # are untouched, so their solve is bit-for-bit what it was.
    env = wp.tid()
    if world_active[env] == 0:
        newton_active[env] = 0
        converged_env[env] = 1


# -- Gradient assembly, all three per-dof passes in one launch ------------


@wp.kernel(module="unique")
def assemble_gradient_terms(
    active: wp.array(dtype=int),
    num_patches: int,
    dof_per_env: int,
    bodies_per_env: int,
    dof_constraints_enabled: int,
    dt_world: wp.array(dtype=scalar),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    body_is_floating: wp.array(dtype=int),
    patch_Gamma_Bcm_W: wp.array(dtype=spatial, ndim=2),
    patch_minus_Gamma_Acm_W: wp.array(dtype=spatial, ndim=2),
    gain_active: wp.array(dtype=int, ndim=2),
    gain_K: wp.array(dtype=scalar, ndim=2),
    gain_b: wp.array(dtype=scalar, ndim=2),
    gain_e: wp.array(dtype=scalar, ndim=2),
    limit_lower_active: wp.array(dtype=int, ndim=2),
    limit_upper_active: wp.array(dtype=int, ndim=2),
    limit_vhat_lower: wp.array(dtype=scalar, ndim=2),
    limit_vhat_upper: wp.array(dtype=scalar, ndim=2),
    limit_Rinv: wp.array(dtype=scalar, ndim=2),
    a_env: wp.array(dtype=scalar, ndim=3),
    v_env: wp.array(dtype=scalar, ndim=2),
    r_env: wp.array(dtype=scalar, ndim=2),
    constraint_impulse: wp.array(dtype=scalar, ndim=2),
    dof_impulse: wp.array(dtype=scalar, ndim=2),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
):
    """Patch impulse JᵀΓ, per-dof gain/limit terms and the gradient, fused.

    All three are one thread per (env, dof i), and each reads only what the
    previous one wrote *at the same (env, i)*. As three launches that meant two
    round trips through global memory and two extra graph nodes per state
    evaluation, of which there are two per Newton iteration.

    Both atomic accumulators must be zeroed before this kernel. It adds the
    per-dof cost terms into `cost_c` *before* `reduce_patch_cost` adds the patch
    terms -- the same order the unfused version used, and worth keeping: the
    Newton convergence test compares successive costs, so reordering this f32
    reduction measurably changes the iteration count.
    """
    env, i = wp.tid()
    if i >= dof_per_env:
        return
    if active[env] == 0:
        return

    # 1. Patch impulse JᵀΓ for this dof.
    impulse = scalar(0.0)
    for p in range(num_patches):
        if patch_pair_count_eff[env, p] == 0:
            continue

        lbB = patch_body_b_local[env, p]
        bB = env * bodies_per_env + lbB
        startB = body_local_dof_start[bB]
        colsB = body_cols[bB]
        if i >= startB and i < startB + colsB:
            Gamma = patch_Gamma_Bcm_W[env, p]
            if body_is_floating[bB] == 1:
                impulse += Gamma[i - startB]
            else:
                base = body_src_row_start[bB] + (i - startB) * body_col_stride[bB]
                acc = scalar(0.0)
                for r in range(6):
                    acc += body_jac[base + r] * Gamma[r]
                impulse += acc

        lbA = patch_body_a_local[env, p]
        if lbA >= 0:
            bA = env * bodies_per_env + lbA
            startA = body_local_dof_start[bA]
            colsA = body_cols[bA]
            if i >= startA and i < startA + colsA:
                Gs = patch_minus_Gamma_Acm_W[env, p]
                if body_is_floating[bA] == 1:
                    impulse -= Gs[i - startA]
                else:
                    base = body_src_row_start[bA] + (i - startA) * body_col_stride[bA]
                    acc = scalar(0.0)
                    for r in range(6):
                        acc += body_jac[base + r] * Gs[r]
                    impulse -= acc
    constraint_impulse[env, i] = impulse

    # 2. Per-dof gain / limit constraint terms.
    dof_imp = scalar(0.0)
    if dof_constraints_enabled != 0:
        terms = dof_constraint_terms(
            dt_world[env],
            v_env[env, i],
            gain_active[env, i],
            gain_K[env, i],
            gain_b[env, i],
            gain_e[env, i],
            limit_lower_active[env, i],
            limit_upper_active[env, i],
            limit_vhat_lower[env, i],
            limit_vhat_upper[env, i],
            limit_Rinv[env, i],
        )
        dof_imp = terms[0]
        dof_hdiag[env, i] = terms[1]
        if terms[2] != scalar(0.0):
            wp.atomic_add(cost_c, env, terms[2])
    else:
        dof_hdiag[env, i] = scalar(0.0)
    dof_impulse[env, i] = dof_imp

    # 3. Gradient and momentum cost.
    #   gradient      = A v - r - impulse_patches - impulse_dof
    #   momentum cost = ½ vᵀA v - rᵀv
    av = scalar(0.0)
    for j in range(dof_per_env):
        av += a_env[env, i, j] * v_env[env, j]
    ri = r_env[env, i]
    grad[env, i] = av - ri - impulse - dof_imp
    wp.atomic_add(momentum_cost, env, scalar(0.5) * v_env[env, i] * av - ri * v_env[env, i])


@wp.kernel(module="unique")
def update_active_conditional(
    dof_per_env: int,
    max_iterations: int,
    closing_an_iteration: int,
    d_scale: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    scaled_tolerance: wp.array(dtype=scalar),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
    cost_prev: wp.array(dtype=scalar),
    step_norm_sq: wp.array(dtype=scalar),
    ls_iterations: wp.array(dtype=int),
    ls_iterations_total: wp.array(dtype=int),
    iterations_env: wp.array(dtype=int),
    newton_active: wp.array(dtype=int),
    converged_env: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
):
    # Closes the Newton iteration that just ran, then tests convergence. Both
    # halves are one thread per env over the same arrays, and nothing between
    # the step commit and here reads the step-norm history or the iteration
    # count, so they ride in one launch. `closing_an_iteration` is 0 for the
    # evaluation *before* the loop, where no iteration has run to close.
    #
    # Newton convergence, one thread per env. Deactivates the env and
    # sets converged_env when any of three residuals falls to the single
    # threshold tol = scaled_tolerance[e] = newton_tolerance * max(1, ||D r||):
    #
    #   1. gradient:  ||D g||                 <= tol
    #   2. cost:      sqrt(2 (l_{k-1} - l_k)) <= tol          (k > 0)
    #   3. step size: ||D^-1 dv||             <= tol          (k > 0)
    #
    # All three are the same quantity in the same units -- a D-weighted
    # gradient norm -- which is what lets one tol serve all three. For (2)
    # that is the square root, not the raw cost decrease: a Newton step
    # with exact line search drops the cost by about half the Newton
    # decrement squared, l_{k-1} - l_k ~ ½ gᵀH^-1 g, so sqrt(2 dl) is an
    # H-weighted gradient norm against (1)'s diag(A)-weighted one.
    # Comparing the energy dl to tol directly would be a unit mismatch.
    #
    # (2) and (3) are what stop a solve that has hit the f32 floor, where
    # ||D g|| bottoms out near f32 epsilon times the problem scale and (1)
    # never trips. See `IcfParams.newton_tolerance`.
    #
    # Written as dl <= tol²/2 to avoid the square root. Requiring dl >= 0
    # keeps a line search that went slightly uphill (possible at f32) from
    # reading as convergence.
    env = wp.tid()
    if newton_active[env] == 0:
        return

    if closing_an_iteration != 0:
        iterations_env[env] = iterations_env[env] + 1
        ls_iterations_total[env] = ls_iterations_total[env] + ls_iterations[env]

    k = iterations_env[env]
    if k >= max_iterations:
        # Iteration budget exhausted; converged_env[env] stays 0.
        newton_active[env] = 0
        wp.printf(
            "[WARNING] ICF: env %d hit newton_max_iterations (%d) without converging\n",
            env,
            max_iterations,
        )
        return

    tol = scaled_tolerance[env]

    # We've converged if the gradient is small enough (criterion 1).
    gnorm_sq = scalar(0.0)
    for i in range(dof_per_env):
        t = d_scale[env, i] * grad[env, i]
        gnorm_sq += t * t
    if wp.sqrt(gnorm_sq) <= tol:
        newton_active[env] = 0
        converged_env[env] = 1
        return

    # We've converged if the cost has stopped decreasing (criterion 2).
    cost_cur = momentum_cost[env] + cost_c[env]
    if k > 0:
        improvement = cost_prev[env] - cost_cur
        if improvement >= scalar(0.0) and improvement <= scalar(0.5) * tol * tol:
            cost_prev[env] = cost_cur
            newton_active[env] = 0
            converged_env[env] = 1
            return
    cost_prev[env] = cost_cur

    # We've converged if the step just taken was small enough (criterion 3).
    # `step_norm_sq` holds ||D^-1 dv||^2 of that step, so it is only
    # meaningful once an iteration has run.
    if k > 0 and wp.sqrt(step_norm_sq[env]) <= tol:
        newton_active[env] = 0
        converged_env[env] = 1
        return

    wp.atomic_add(active_count, 0, 1)


@wp.kernel(module="unique")
def pack_patch_hessian_products(
    active: wp.array(dtype=int),
    num_patches: int,
    dof_per_env: int,
    bodies_per_env: int,
    env_active_patch_count: wp.array(dtype=int),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    J_pack: wp.array(dtype=scalar, ndim=3),
    GJ_pack: wp.array(dtype=scalar, ndim=3),
):
    # Hessian GEMM pack. For each patch p and dof column c, computes the
    # implicit patch-Jacobian column X[:,c] = J_B[:,c] - Phi(p_AB) J_A[:,c]
    # and G_Bp X[:,c], stored at rows 6p..6p+5 of [E, 6P, N] arrays so the
    # constraint Hessian is the row-contraction
    #   H_c[i,j] = sum_rows J_pack[:, i] * GJ_pack[:, j]
    env, p, c = wp.tid()
    if p >= num_patches or c >= dof_per_env:
        return
    if active[env] == 0:
        return
    # `hessian_from_products` contracts only rows [0, 6*n_active), so slots
    # past the active count need neither values nor a zero fill. Slots
    # *inside* it still do: one can have patch_pair_count_eff == 0 after a
    # pair-capacity overflow, and its rows are contracted regardless.
    if p >= env_active_patch_count[env]:
        return

    zero3 = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
    row0 = 6 * p

    xw = zero3
    xv = zero3
    has = 0
    if patch_pair_count_eff[env, p] > 0:
        lbB = patch_body_b_local[env, p]
        bB = env * bodies_per_env + lbB
        startB = body_local_dof_start[bB]
        colsB = body_cols[bB]
        if c >= startB and c < startB + colsB:
            srcB = body_src_row_start[bB]
            strideB = body_col_stride[bB]
            xw = jac_rows3(body_jac, srcB, strideB, JAC_ROW_ANG, c - startB)
            xv = jac_rows3(body_jac, srcB, strideB, JAC_ROW_LIN, c - startB)
            has = 1
        lbA = patch_body_a_local[env, p]
        if lbA >= 0:
            bA = env * bodies_per_env + lbA
            startA = body_local_dof_start[bA]
            colsA = body_cols[bA]
            if c >= startA and c < startA + colsA:
                srcA = body_src_row_start[bA]
                strideA = body_col_stride[bA]
                aw = jac_rows3(body_jac, srcA, strideA, JAC_ROW_ANG, c - startA)
                av = jac_rows3(body_jac, srcA, strideA, JAC_ROW_LIN, c - startA)
                p_AB = patch_p_AB_W[env, p]
                xw = xw - aw
                xv = xv - (av + wp.cross(aw, p_AB))
                has = 1

    if has == 0:
        for r in range(6):
            J_pack[env, row0 + r, c] = scalar(0.0)
            GJ_pack[env, row0 + r, c] = scalar(0.0)
        return

    Gww = patch_G_ww[env, p]
    Gwv = patch_G_wv[env, p]
    Gvv = patch_G_vv[env, p]
    gw = Gww * xw + Gwv * xv
    gv = wp.transpose(Gwv) * xw + Gvv * xv

    J_pack[env, row0 + 0, c] = xv[0]
    J_pack[env, row0 + 1, c] = xv[1]
    J_pack[env, row0 + 2, c] = xv[2]
    J_pack[env, row0 + 3, c] = xw[0]
    J_pack[env, row0 + 4, c] = xw[1]
    J_pack[env, row0 + 5, c] = xw[2]
    GJ_pack[env, row0 + 0, c] = gv[0]
    GJ_pack[env, row0 + 1, c] = gv[1]
    GJ_pack[env, row0 + 2, c] = gv[2]
    GJ_pack[env, row0 + 3, c] = gw[0]
    GJ_pack[env, row0 + 4, c] = gw[1]
    GJ_pack[env, row0 + 5, c] = gw[2]


@wp.kernel(module="unique")
def hessian_from_products(
    active: wp.array(dtype=int),
    env_active_patch_count: wp.array(dtype=int),
    dof_per_env: int,
    a_env: wp.array(dtype=scalar, ndim=3),
    J_pack: wp.array(dtype=scalar, ndim=3),
    GJ_pack: wp.array(dtype=scalar, ndim=3),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    rel_shift: scalar,
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # H = A + J_pack' GJ_pack + diag(dof_hdiag) from the gain/limit
    # constraints. Active patches are compacted into slots [0, n_active), so
    # only rows [0, 6*n_active) are nonzero — contract just those per env.
    #
    # The flat row walk is deliberate. Most of a slot's columns are outside
    # its two bodies' dof span and contribute exact zeros, but skipping them
    # per slot measured *worse* (187 -> 249 us): threads covering consecutive
    # j read consecutive addresses, so a partly-masked warp moves the same
    # bytes and only pays for the branch.
    #
    # Emits the entry twice: unscaled into `hessian`, which is the solve's
    # reported Hessian, and Jacobi-scaled into the factorization's `chol_a`.
    # The scaled copy is written here rather than by a following pass
    # because `h` is already in a register — a separate pack would have to
    # read three entries of `hessian` back out of memory per thread, and
    # that read was measured at 5% of the whole step. `chol_scale` comes
    # from `_hessian_scale_and_rhs`, which ran the diagonal of this same
    # contraction first. The padding block of `chol_a` is filled once at
    # allocation and never touched here.
    env, i, j = wp.tid()
    if i >= dof_per_env or j >= dof_per_env:
        return
    if active[env] == 0:
        return
    h = a_env[env, i, j]
    num_rows = 6 * env_active_patch_count[env]
    for r in range(num_rows):
        h += J_pack[env, r, i] * GJ_pack[env, r, j]
    if i == j:
        h += dof_hdiag[env, i]
    hessian[env, i, j] = h

    scaled = h * chol_scale[env, i] * chol_scale[env, j]
    if i == j:
        # `rel_shift` is defined on the scaled matrix, whose diagonal is 1,
        # so it lifts every eigenvalue by exactly that much.
        scaled += rel_shift
    chol_a[env, i, j] = scaled


@wp.kernel(module="unique")
def reset_pair_patch(pair_patch: wp.array(dtype=int, ndim=3)):
    # Clear the body-pair -> patch map in parallel (B*B entries per env);
    # the serial per-env scan in `build_body_patch_maps` then fills it.
    env, b, b2 = wp.tid()
    pair_patch[env, b, b2] = -1


@wp.kernel(module="unique")
def build_body_patch_maps(
    bodies_per_env: int,
    env_active_patch_count: wp.array(dtype=int),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    pair_patch: wp.array(dtype=int, ndim=3),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
):
    # Patch adjacency for the block-structured assembly, one thread per
    # (env, body): the body's ascending-slot list of touching patches, and
    # its row of the body-pair -> patch map (`pair_patch` is cleared by
    # `reset_pair_patch` first). Each body's list and row are written by its
    # own thread only, so the scan is deterministic and race-free; ascending
    # slot order keeps the blocked contraction's f32 summation order identical
    # to the flat row walk it replaces. Constant across the Newton loop.
    env, b = wp.tid()
    n = env_active_patch_count[env]
    c = int(0)
    for p in range(n):
        if patch_pair_count_eff[env, p] > 0:
            bB = patch_body_b_local[env, p]
            bA = patch_body_a_local[env, p]
            if bB == b:
                body_patches[env, b, c] = p
                c = c + 1
                if bA >= 0:
                    pair_patch[env, b, bA] = p
            elif bA == b:
                body_patches[env, b, c] = p
                c = c + 1
                pair_patch[env, b, bB] = p
    body_patch_count[env, b] = c

@wp.kernel(module="unique")
def pack_patch_hessian_blocks(
    active: wp.array(dtype=int),
    num_patches: int,
    bodies_per_env: int,
    env_active_patch_count: wp.array(dtype=int),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    GJc_pack: wp.array(dtype=scalar, ndim=3),
):
    # `pack_patch_hessian_products` on the patch's own 12 columns only:
    # local columns 0..5 are body B's dof span, 6..11 body A's (zero when the
    # patch has no dynamic A). Same per-column math and same [v; w] row
    # order, packed [E, 6P, 12] instead of padded to every env dof.
    env, p, k = wp.tid()
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    if p >= env_active_patch_count[env]:
        return

    zero3 = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
    row0 = 6 * p
    xw = zero3
    xv = zero3
    has = 0
    if patch_pair_count_eff[env, p] > 0:
        if k < 6:
            lbB = patch_body_b_local[env, p]
            bB = env * bodies_per_env + lbB
            if k < body_cols[bB]:
                srcB = body_src_row_start[bB]
                strideB = body_col_stride[bB]
                xw = jac_rows3(body_jac, srcB, strideB, JAC_ROW_ANG, k)
                xv = jac_rows3(body_jac, srcB, strideB, JAC_ROW_LIN, k)
                has = 1
        else:
            lbA = patch_body_a_local[env, p]
            if lbA >= 0:
                bA = env * bodies_per_env + lbA
                if k - 6 < body_cols[bA]:
                    srcA = body_src_row_start[bA]
                    strideA = body_col_stride[bA]
                    aw = jac_rows3(body_jac, srcA, strideA, JAC_ROW_ANG, k - 6)
                    av = jac_rows3(body_jac, srcA, strideA, JAC_ROW_LIN, k - 6)
                    xw = zero3 - aw
                    xv = zero3 - (av + wp.cross(aw, patch_p_AB_W[env, p]))
                    has = 1

    if has == 0:
        for r in range(6):
            Jc_pack[env, row0 + r, k] = scalar(0.0)
            GJc_pack[env, row0 + r, k] = scalar(0.0)
        return

    Gww = patch_G_ww[env, p]
    Gwv = patch_G_wv[env, p]
    Gvv = patch_G_vv[env, p]
    gw = Gww * xw + Gwv * xv
    gv = wp.transpose(Gwv) * xw + Gvv * xv

    Jc_pack[env, row0 + 0, k] = xv[0]
    Jc_pack[env, row0 + 1, k] = xv[1]
    Jc_pack[env, row0 + 2, k] = xv[2]
    Jc_pack[env, row0 + 3, k] = xw[0]
    Jc_pack[env, row0 + 4, k] = xw[1]
    Jc_pack[env, row0 + 5, k] = xw[2]
    GJc_pack[env, row0 + 0, k] = gv[0]
    GJc_pack[env, row0 + 1, k] = gv[1]
    GJc_pack[env, row0 + 2, k] = gv[2]
    GJc_pack[env, row0 + 3, k] = gw[0]
    GJc_pack[env, row0 + 4, k] = gw[1]
    GJc_pack[env, row0 + 5, k] = gw[2]


@wp.func
def _blocked_entry(
    env: int,
    i: int,
    j: int,
    bi: int,
    bj: int,
    li: int,
    lj: int,
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    pair_patch: wp.array(dtype=int, ndim=3),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    GJc_pack: wp.array(dtype=scalar, ndim=3),
) -> scalar:
    """Constraint-Hessian entry (i, j) from the compact patch blocks.

    Only patches touching both dofs' bodies contribute: the body's own
    patch list when bi == bj (ascending slot order, matching the flat
    row walk's summation order), the unique connecting patch otherwise.
    Every term skipped relative to the flat walk is an exact-zero
    product, so the f32 sum is unchanged.
    """
    h = scalar(0.0)
    if bi == bj:
        n = body_patch_count[env, bi]
        for c in range(n):
            p = body_patches[env, bi, c]
            off = 6
            if patch_body_b_local[env, p] == bi:
                off = 0
            row0 = 6 * p
            oi = off + li
            oj = off + lj
            for r in range(6):
                h += Jc_pack[env, row0 + r, oi] * GJc_pack[env, row0 + r, oj]
    else:
        p = pair_patch[env, bi, bj]
        if p >= 0:
            bB = patch_body_b_local[env, p]
            oi = 6 + li
            if bB == bi:
                oi = li
            oj = 6 + lj
            if bB == bj:
                oj = lj
            row0 = 6 * p
            for r in range(6):
                h += Jc_pack[env, row0 + r, oi] * GJc_pack[env, row0 + r, oj]
    return h


@wp.kernel(module="unique")
def hessian_from_blocks(
    active: wp.array(dtype=int),
    dof_per_env: int,
    a_env: wp.array(dtype=scalar, ndim=3),
    dof_body: wp.array(dtype=int),
    dof_local: wp.array(dtype=int),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    pair_patch: wp.array(dtype=int, ndim=3),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    GJc_pack: wp.array(dtype=scalar, ndim=3),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    rel_shift: scalar,
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # `hessian_from_products` with the flat 6P-row walk replaced by the
    # block lookup: entries in an empty body-pair block do no contraction
    # work at all, which is most of the matrix on a many-body scene. Same
    # outputs, same scaled copy, same shift.
    env, i, j = wp.tid()
    if i >= dof_per_env or j >= dof_per_env:
        return
    if active[env] == 0:
        return
    h = a_env[env, i, j]
    h += _blocked_entry(
        env, i, j, dof_body[i], dof_body[j], dof_local[i], dof_local[j],
        patch_body_b_local, pair_patch, body_patch_count, body_patches,
        Jc_pack, GJc_pack,
    )
    if i == j:
        h += dof_hdiag[env, i]
    hessian[env, i, j] = h

    scaled = h * chol_scale[env, i] * chol_scale[env, j]
    if i == j:
        scaled += rel_shift
    chol_a[env, i, j] = scaled


@wp.kernel(module="unique")
def hessian_base_blocked(
    active: wp.array(dtype=int),
    emit_hessian: int,
    dof_per_env: int,
    a_env: wp.array(dtype=scalar, ndim=3),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # Streaming base of the block-structured Hessian: every entry starts as
    # the dynamics matrix. Entries inside a body's diagonal block or an
    # active body-pair block are overwritten by the two block kernels that
    # follow; everything else (most of the matrix) is final here. No scan.
    env, i, j = wp.tid()
    if i >= dof_per_env or j >= dof_per_env:
        return
    if active[env] == 0:
        return
    h = a_env[env, i, j]
    if emit_hessian != 0:
        hessian[env, i, j] = h
    chol_a[env, i, j] = h * chol_scale[env, i] * chol_scale[env, j]


@wp.kernel(module="unique")
def hessian_offdiag_blocks(
    active: wp.array(dtype=int),
    emit_hessian: int,
    bodies_per_env: int,
    env_active_patch_count: wp.array(dtype=int),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_local_dof_start: wp.array(dtype=int),
    a_env: wp.array(dtype=scalar, ndim=3),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # Twelve threads per patch: thread t owns one column lj of one of the
    # patch's two off-diagonal blocks -- (B,A) for t < 6, (A,B) otherwise --
    # and walks its six rows, so the six threads of a block write each row
    # contiguously. Each entry is computed in the orientation
    # `hessian_from_blocks` used, so values match it. Six times fewer
    # threads than one-per-entry, which matters because most of the P slots
    # are idle and their scheduling floor dominated that launch.
    env, p, t = wp.tid()
    if active[env] == 0:
        return
    if p >= env_active_patch_count[env]:
        return
    if patch_pair_count_eff[env, p] == 0:
        return
    lbA = patch_body_a_local[env, p]
    if lbA < 0:
        return
    lbB = patch_body_b_local[env, p]
    sB = body_local_dof_start[env * bodies_per_env + lbB]
    sA = body_local_dof_start[env * bodies_per_env + lbA]
    row0 = 6 * p
    side = t / 6
    lj = t - 6 * side
    for li in range(6):
        if side == 0:
            i = sB + li
            j = sA + lj
            oi = li
            oj = 6 + lj
        else:
            i = sA + li
            j = sB + lj
            oi = 6 + li
            oj = lj
        h = a_env[env, i, j]
        h = _accumulate_patch_entry(
            h, Jc_pack, env, row0, oi, oj,
            patch_G_ww[env, p], patch_G_wv[env, p], patch_G_vv[env, p],
        )
        if emit_hessian != 0:
            hessian[env, i, j] = h
        chol_a[env, i, j] = h * chol_scale[env, i] * chol_scale[env, j]

@wp.func
def _patch_jacobian_column(
    env: int,
    p: int,
    c: int,
    bodies_per_env: int,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
) -> spatial:
    """Column c of the implicit patch Jacobian `X_p = J_B - Phi(p_AB) J_A`.

    `Phi(p) V = [v + p x w; w]` is the rigid shift from A's COM to B's. Returns
    it in Newton's `[linear; angular]` order, or exactly zero where the column
    is outside both bodies' dof spans -- which is most of them, since a patch's
    two bodies support a fraction of the articulation's dofs.
    """
    zero3 = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
    xw = zero3
    xv = zero3
    if patch_pair_count_eff[env, p] == 0:
        return _spatial(xw, xv)

    bB = env * bodies_per_env + patch_body_b_local[env, p]
    startB = body_local_dof_start[bB]
    if c >= startB and c < startB + body_cols[bB]:
        srcB = body_src_row_start[bB]
        strideB = body_col_stride[bB]
        xw = jac_rows3(body_jac, srcB, strideB, JAC_ROW_ANG, c - startB)
        xv = jac_rows3(body_jac, srcB, strideB, JAC_ROW_LIN, c - startB)

    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        startA = body_local_dof_start[bA]
        if c >= startA and c < startA + body_cols[bA]:
            srcA = body_src_row_start[bA]
            strideA = body_col_stride[bA]
            aw = jac_rows3(body_jac, srcA, strideA, JAC_ROW_ANG, c - startA)
            av = jac_rows3(body_jac, srcA, strideA, JAC_ROW_LIN, c - startA)
            xw = xw - aw
            xv = xv - (av + wp.cross(aw, patch_p_AB_W[env, p]))

    return _spatial(xw, xv)


@cache
def make_tiled_hessian_assembly(
    n: int, k_block: int, block_threads: int, dtype=wp.float32
):
    """`H = A + Sum_p X_p' G_Bp X_p + diag`, one environment per tile.

    The contact Hessian is a plain `(n x 6P)·(6P x n)` product per environment,
    and one thread per output entry is the wrong shape for it: each of the n^2
    threads would stream the full 6P-row column pair, so the same operands get
    re-read n times over. `wp.tile_matmul` stages them in shared memory once and
    uses TensorCore where available -- the same thing mujoco_warp does for its
    `J'DAJ`.

    The operands are *built* in shared memory rather than read from it. An
    earlier version had `pack_patch_hessian_products` write `X_p` and `G_Bp X_p`
    into two `[E, 6P, n]` global arrays for this kernel to `tile_load` back:
    at 2048 worlds those were 21 MB each, written and re-read once per Newton
    iteration, and the pack alone measured 12% of the frame. Here each block
    fills its own `k_block x n` staging tiles straight from the body Jacobian
    and the 6x6 patch Hessian, so the round trip and both arrays are gone.
    Slots past `env_active_patch_count`, and columns outside a patch's two dof
    spans, are simply never written and stay at the tile's zero.

    The block also reads back the diagonal of the Hessian it just stored and
    emits the Jacobi row scales and the scaled rhs, which the factorization
    needs before it can scale anything and which would otherwise be a launch.

    Args:
      n:       DOFs per environment (the tile is n x n).
      k_block: rows staged per contraction step, a multiple of 6 so a step never
               splits a patch; bounds shared memory to `2*k_block*n + n*n`
               scalars regardless of the patch count.
      block_threads: threads per block, i.e. the `block_dim` it is launched with.

    Cached on the shapes, so each distinct model compiles one module.
    """
    tiny = dtype(1.0e-30)
    patches_per_block = k_block // 6
    fill_slots = patches_per_block * n
    fill_trips = (fill_slots + block_threads - 1) // block_threads

    @wp.func
    def _row_scale(d: dtype) -> dtype:
        if d > tiny:
            return dtype(1.0) / wp.sqrt(d)
        return dtype(1.0)

    @wp.kernel(module="unique")
    def hessian_assemble_tiled(
        active: wp.array(dtype=int),
        dof_per_env: int,
        bodies_per_env: int,
        env_active_patch_count: wp.array(dtype=int),
        patch_pair_count_eff: wp.array(dtype=int, ndim=2),
        patch_body_b_local: wp.array(dtype=int, ndim=2),
        patch_body_a_local: wp.array(dtype=int, ndim=2),
        patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
        body_jac: wp.array(dtype=scalar),
        body_src_row_start: wp.array(dtype=int),
        body_local_dof_start: wp.array(dtype=int),
        body_cols: wp.array(dtype=int),
        body_col_stride: wp.array(dtype=int),
        patch_G_ww: wp.array(dtype=mat33, ndim=2),
        patch_G_wv: wp.array(dtype=mat33, ndim=2),
        patch_G_vv: wp.array(dtype=mat33, ndim=2),
        a_env: wp.array(dtype=dtype, ndim=3),
        dof_hdiag: wp.array(dtype=dtype, ndim=2),
        grad: wp.array(dtype=dtype, ndim=2),
        hessian: wp.array(dtype=dtype, ndim=3),
        scale: wp.array(dtype=dtype, ndim=2),
        rhs: wp.array(dtype=dtype, ndim=3),
    ):
        env, lane = wp.tid()
        if active[env] == 0:
            # Same reasoning as the thread-per-entry pack: a converged env's row
            # is left holding the scale that matches the Hessian still in memory.
            return

        n_active = env_active_patch_count[env]
        H = wp.tile_load(a_env[env], shape=(n, n))

        # Block-uniform trip count: `n_active` is per environment.
        for p0 in range(0, n_active, patches_per_block):
            Jk = wp.tile_zeros((k_block, n), dtype=dtype, storage="shared")
            Gk = wp.tile_zeros((k_block, n), dtype=dtype, storage="shared")
            # Every thread writes the tile on every trip, with no branch around
            # the write and none inside it. A write into a shared tile is a
            # block-collective op in Warp, so a lane that skips one waits at a
            # barrier its peers never reach and the kernel hangs -- masking the
            # *store* is not an option, only the value. Lanes past the last slot
            # fold onto it and recompute the identical value, which is a
            # duplicate store of the same bytes; slots whose patch is past
            # `n_active` store the zero the tile already holds.
            for trip in range(fill_trips):
                idx = lane + trip * block_threads
                if idx >= fill_slots:
                    idx = fill_slots - 1
                pp = idx / n
                c = idx - pp * n
                p = p0 + pp
                live = scalar(1.0)
                if p >= n_active:
                    # Clamped so the reads below stay in bounds; multiplied out.
                    p = n_active - 1
                    live = scalar(0.0)
                X = _patch_jacobian_column(
                    env, p, c, bodies_per_env, patch_pair_count_eff,
                    patch_body_b_local, patch_body_a_local, patch_p_AB_W,
                    body_jac, body_src_row_start, body_local_dof_start,
                    body_cols, body_col_stride,
                )
                xv = _lin(X) * live
                xw = _ang(X) * live
                Gwv = patch_G_wv[env, p]
                gw = patch_G_ww[env, p] * xw + Gwv * xv
                gv = wp.transpose(Gwv) * xw + patch_G_vv[env, p] * xv
                r0 = 6 * pp
                for t in range(3):
                    Jk[r0 + t, c] = xv[t]
                    Jk[r0 + 3 + t, c] = xw[t]
                    Gk[r0 + t, c] = gv[t]
                    Gk[r0 + 3 + t, c] = gw[t]
            H += wp.tile_matmul(wp.tile_transpose(Jk), Gk)

        H = wp.tile_diag_add(H, wp.tile_load(dof_hdiag[env], shape=n))
        wp.tile_store(hessian[env], H)

        # Jacobi row scales off the diagonal just stored. `tile_store` is a
        # block-wide op, so every thread has passed it before any reads back.
        for i in range(lane, n, block_threads):
            si = _row_scale(hessian[env, i, i])
            scale[env, i] = si
            rhs[env, i, 0] = -grad[env, i] * si

    return hessian_assemble_tiled



# ---- march-compaction variants (active_map indirection) ----
# Copies of the blocked-assembly kernels above, launched over a
# compacted active-world list of fixed width in the narrow march tail:
# `env = active_map[raw]`, exiting past `active_count[0]`. Kept separate
# so the full-width (default / training) kernels stay byte-for-byte.

@wp.kernel(module="unique")
def pack_patch_hessian_blocks_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    num_patches: int,
    bodies_per_env: int,
    env_active_patch_count: wp.array(dtype=int),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    GJc_pack: wp.array(dtype=scalar, ndim=3),
):
    # `pack_patch_hessian_products` on the patch's own 12 columns only:
    # local columns 0..5 are body B's dof span, 6..11 body A's (zero when the
    # patch has no dynamic A). Same per-column math and same [v; w] row
    # order, packed [E, 6P, 12] instead of padded to every env dof.
    raw, p, k = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    if p >= env_active_patch_count[env]:
        return

    zero3 = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
    row0 = 6 * p
    xw = zero3
    xv = zero3
    has = 0
    if patch_pair_count_eff[env, p] > 0:
        if k < 6:
            lbB = patch_body_b_local[env, p]
            bB = env * bodies_per_env + lbB
            if k < body_cols[bB]:
                srcB = body_src_row_start[bB]
                strideB = body_col_stride[bB]
                xw = jac_rows3(body_jac, srcB, strideB, JAC_ROW_ANG, k)
                xv = jac_rows3(body_jac, srcB, strideB, JAC_ROW_LIN, k)
                has = 1
        else:
            lbA = patch_body_a_local[env, p]
            if lbA >= 0:
                bA = env * bodies_per_env + lbA
                if k - 6 < body_cols[bA]:
                    srcA = body_src_row_start[bA]
                    strideA = body_col_stride[bA]
                    aw = jac_rows3(body_jac, srcA, strideA, JAC_ROW_ANG, k - 6)
                    av = jac_rows3(body_jac, srcA, strideA, JAC_ROW_LIN, k - 6)
                    xw = zero3 - aw
                    xv = zero3 - (av + wp.cross(aw, patch_p_AB_W[env, p]))
                    has = 1

    if has == 0:
        for r in range(6):
            Jc_pack[env, row0 + r, k] = scalar(0.0)
            GJc_pack[env, row0 + r, k] = scalar(0.0)
        return

    Gww = patch_G_ww[env, p]
    Gwv = patch_G_wv[env, p]
    Gvv = patch_G_vv[env, p]
    gw = Gww * xw + Gwv * xv
    gv = wp.transpose(Gwv) * xw + Gvv * xv

    Jc_pack[env, row0 + 0, k] = xv[0]
    Jc_pack[env, row0 + 1, k] = xv[1]
    Jc_pack[env, row0 + 2, k] = xv[2]
    Jc_pack[env, row0 + 3, k] = xw[0]
    Jc_pack[env, row0 + 4, k] = xw[1]
    Jc_pack[env, row0 + 5, k] = xw[2]
    GJc_pack[env, row0 + 0, k] = gv[0]
    GJc_pack[env, row0 + 1, k] = gv[1]
    GJc_pack[env, row0 + 2, k] = gv[2]
    GJc_pack[env, row0 + 3, k] = gw[0]
    GJc_pack[env, row0 + 4, k] = gw[1]
    GJc_pack[env, row0 + 5, k] = gw[2]
@wp.kernel(module="unique")
def hessian_from_blocks_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    dof_per_env: int,
    a_env: wp.array(dtype=scalar, ndim=3),
    dof_body: wp.array(dtype=int),
    dof_local: wp.array(dtype=int),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    pair_patch: wp.array(dtype=int, ndim=3),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    GJc_pack: wp.array(dtype=scalar, ndim=3),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    rel_shift: scalar,
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # `hessian_from_products` with the flat 6P-row walk replaced by the
    # block lookup: entries in an empty body-pair block do no contraction
    # work at all, which is most of the matrix on a many-body scene. Same
    # outputs, same scaled copy, same shift.
    raw, i, j = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if i >= dof_per_env or j >= dof_per_env:
        return
    if active[env] == 0:
        return
    h = a_env[env, i, j]
    h += _blocked_entry(
        env, i, j, dof_body[i], dof_body[j], dof_local[i], dof_local[j],
        patch_body_b_local, pair_patch, body_patch_count, body_patches,
        Jc_pack, GJc_pack,
    )
    if i == j:
        h += dof_hdiag[env, i]
    hessian[env, i, j] = h

    scaled = h * chol_scale[env, i] * chol_scale[env, j]
    if i == j:
        scaled += rel_shift
    chol_a[env, i, j] = scaled
# ---- march-compaction variants (active_map indirection) ----

@wp.kernel(module="unique")
def assemble_gradient_terms_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    num_patches: int,
    dof_per_env: int,
    bodies_per_env: int,
    dof_constraints_enabled: int,
    dt_world: wp.array(dtype=scalar),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    body_is_floating: wp.array(dtype=int),
    patch_Gamma_Bcm_W: wp.array(dtype=spatial, ndim=2),
    patch_minus_Gamma_Acm_W: wp.array(dtype=spatial, ndim=2),
    gain_active: wp.array(dtype=int, ndim=2),
    gain_K: wp.array(dtype=scalar, ndim=2),
    gain_b: wp.array(dtype=scalar, ndim=2),
    gain_e: wp.array(dtype=scalar, ndim=2),
    limit_lower_active: wp.array(dtype=int, ndim=2),
    limit_upper_active: wp.array(dtype=int, ndim=2),
    limit_vhat_lower: wp.array(dtype=scalar, ndim=2),
    limit_vhat_upper: wp.array(dtype=scalar, ndim=2),
    limit_Rinv: wp.array(dtype=scalar, ndim=2),
    a_env: wp.array(dtype=scalar, ndim=3),
    v_env: wp.array(dtype=scalar, ndim=2),
    r_env: wp.array(dtype=scalar, ndim=2),
    constraint_impulse: wp.array(dtype=scalar, ndim=2),
    dof_impulse: wp.array(dtype=scalar, ndim=2),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
):
    """Patch impulse JᵀΓ, per-dof gain/limit terms and the gradient, fused.

    All three are one thread per (env, dof i), and each reads only what the
    previous one wrote *at the same (env, i)*. As three launches that meant two
    round trips through global memory and two extra graph nodes per state
    evaluation, of which there are two per Newton iteration.

    Both atomic accumulators must be zeroed before this kernel. It adds the
    per-dof cost terms into `cost_c` *before* `reduce_patch_cost` adds the patch
    terms -- the same order the unfused version used, and worth keeping: the
    Newton convergence test compares successive costs, so reordering this f32
    reduction measurably changes the iteration count.
    """
    raw, i = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if i >= dof_per_env:
        return
    if active[env] == 0:
        return

    # 1. Patch impulse JᵀΓ for this dof.
    impulse = scalar(0.0)
    for p in range(num_patches):
        if patch_pair_count_eff[env, p] == 0:
            continue

        lbB = patch_body_b_local[env, p]
        bB = env * bodies_per_env + lbB
        startB = body_local_dof_start[bB]
        colsB = body_cols[bB]
        if i >= startB and i < startB + colsB:
            Gamma = patch_Gamma_Bcm_W[env, p]
            if body_is_floating[bB] == 1:
                impulse += Gamma[i - startB]
            else:
                base = body_src_row_start[bB] + (i - startB) * body_col_stride[bB]
                acc = scalar(0.0)
                for r in range(6):
                    acc += body_jac[base + r] * Gamma[r]
                impulse += acc

        lbA = patch_body_a_local[env, p]
        if lbA >= 0:
            bA = env * bodies_per_env + lbA
            startA = body_local_dof_start[bA]
            colsA = body_cols[bA]
            if i >= startA and i < startA + colsA:
                Gs = patch_minus_Gamma_Acm_W[env, p]
                if body_is_floating[bA] == 1:
                    impulse -= Gs[i - startA]
                else:
                    base = body_src_row_start[bA] + (i - startA) * body_col_stride[bA]
                    acc = scalar(0.0)
                    for r in range(6):
                        acc += body_jac[base + r] * Gs[r]
                    impulse -= acc
    constraint_impulse[env, i] = impulse

    # 2. Per-dof gain / limit constraint terms.
    dof_imp = scalar(0.0)
    if dof_constraints_enabled != 0:
        terms = dof_constraint_terms(
            dt_world[env],
            v_env[env, i],
            gain_active[env, i],
            gain_K[env, i],
            gain_b[env, i],
            gain_e[env, i],
            limit_lower_active[env, i],
            limit_upper_active[env, i],
            limit_vhat_lower[env, i],
            limit_vhat_upper[env, i],
            limit_Rinv[env, i],
        )
        dof_imp = terms[0]
        dof_hdiag[env, i] = terms[1]
        if terms[2] != scalar(0.0):
            wp.atomic_add(cost_c, env, terms[2])
    else:
        dof_hdiag[env, i] = scalar(0.0)
    dof_impulse[env, i] = dof_imp

    # 3. Gradient and momentum cost.
    #   gradient      = A v - r - impulse_patches - impulse_dof
    #   momentum cost = ½ vᵀA v - rᵀv
    av = scalar(0.0)
    for j in range(dof_per_env):
        av += a_env[env, i, j] * v_env[env, j]
    ri = r_env[env, i]
    grad[env, i] = av - ri - impulse - dof_imp
    wp.atomic_add(momentum_cost, env, scalar(0.5) * v_env[env, i] * av - ri * v_env[env, i])



# ---- march-compaction variants of the block-shaped assembly ----

@wp.kernel(module="unique")
def hessian_base_blocked_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    emit_hessian: int,
    dof_per_env: int,
    a_env: wp.array(dtype=scalar, ndim=3),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # Streaming base of the block-structured Hessian: every entry starts as
    # the dynamics matrix. Entries inside a body's diagonal block or an
    # active body-pair block are overwritten by the two block kernels that
    # follow; everything else (most of the matrix) is final here. No scan.
    raw, i, j = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if i >= dof_per_env or j >= dof_per_env:
        return
    if active[env] == 0:
        return
    h = a_env[env, i, j]
    if emit_hessian != 0:
        hessian[env, i, j] = h
    chol_a[env, i, j] = h * chol_scale[env, i] * chol_scale[env, j]

@wp.kernel(module="unique")
def hessian_offdiag_blocks_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    emit_hessian: int,
    bodies_per_env: int,
    env_active_patch_count: wp.array(dtype=int),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_local_dof_start: wp.array(dtype=int),
    a_env: wp.array(dtype=scalar, ndim=3),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # Twelve threads per patch: thread t owns one column lj of one of the
    # patch's two off-diagonal blocks -- (B,A) for t < 6, (A,B) otherwise --
    # and walks its six rows, so the six threads of a block write each row
    # contiguously. Each entry is computed in the orientation
    # `hessian_from_blocks` used, so values match it. Six times fewer
    # threads than one-per-entry, which matters because most of the P slots
    # are idle and their scheduling floor dominated that launch.
    raw, p, t = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if active[env] == 0:
        return
    if p >= env_active_patch_count[env]:
        return
    if patch_pair_count_eff[env, p] == 0:
        return
    lbA = patch_body_a_local[env, p]
    if lbA < 0:
        return
    lbB = patch_body_b_local[env, p]
    sB = body_local_dof_start[env * bodies_per_env + lbB]
    sA = body_local_dof_start[env * bodies_per_env + lbA]
    row0 = 6 * p
    side = t / 6
    lj = t - 6 * side
    for li in range(6):
        if side == 0:
            i = sB + li
            j = sA + lj
            oi = li
            oj = 6 + lj
        else:
            i = sA + li
            j = sB + lj
            oi = 6 + li
            oj = lj
        h = a_env[env, i, j]
        h = _accumulate_patch_entry(
            h, Jc_pack, env, row0, oi, oj,
            patch_G_ww[env, p], patch_G_wv[env, p], patch_G_vv[env, p],
        )
        if emit_hessian != 0:
            hessian[env, i, j] = h
        chol_a[env, i, j] = h * chol_scale[env, i] * chol_scale[env, j]

# ---- block-layout gradient (adjacency-scan impulse, block matvec) ----
@wp.kernel(module="unique")
def assemble_gradient_blocked(
    active: wp.array(dtype=int),
    num_patches: int,
    dof_body: wp.array(dtype=int),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
    dof_per_env: int,
    bodies_per_env: int,
    dof_constraints_enabled: int,
    dt_world: wp.array(dtype=scalar),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    body_is_floating: wp.array(dtype=int),
    patch_Gamma_Bcm_W: wp.array(dtype=spatial, ndim=2),
    patch_minus_Gamma_Acm_W: wp.array(dtype=spatial, ndim=2),
    gain_active: wp.array(dtype=int, ndim=2),
    gain_K: wp.array(dtype=scalar, ndim=2),
    gain_b: wp.array(dtype=scalar, ndim=2),
    gain_e: wp.array(dtype=scalar, ndim=2),
    limit_lower_active: wp.array(dtype=int, ndim=2),
    limit_upper_active: wp.array(dtype=int, ndim=2),
    limit_vhat_lower: wp.array(dtype=scalar, ndim=2),
    limit_vhat_upper: wp.array(dtype=scalar, ndim=2),
    limit_Rinv: wp.array(dtype=scalar, ndim=2),
    a_env: wp.array(dtype=scalar, ndim=3),
    v_env: wp.array(dtype=scalar, ndim=2),
    r_env: wp.array(dtype=scalar, ndim=2),
    constraint_impulse: wp.array(dtype=scalar, ndim=2),
    dof_impulse: wp.array(dtype=scalar, ndim=2),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
):
    """Patch impulse JᵀΓ, per-dof gain/limit terms and the gradient, fused.

    All three are one thread per (env, dof i), and each reads only what the
    previous one wrote *at the same (env, i)*. As three launches that meant two
    round trips through global memory and two extra graph nodes per state
    evaluation, of which there are two per Newton iteration.

    Both atomic accumulators must be zeroed before this kernel. It adds the
    per-dof cost terms into `cost_c` *before* `reduce_patch_cost` adds the patch
    terms -- the same order the unfused version used, and worth keeping: the
    Newton convergence test compares successive costs, so reordering this f32
    reduction measurably changes the iteration count.
    """
    env, i = wp.tid()
    if i >= dof_per_env:
        return
    if active[env] == 0:
        return

    # 1. Patch impulse JᵀΓ for this dof.
    # Block layout: only the patches touching this dof's body can carry
    # an impulse for it, and they are listed in ascending slot order --
    # the same nonzero terms in the same order as the full patch scan.
    impulse = scalar(0.0)
    b_i = dof_body[i]
    n_b = body_patch_count[env, b_i]
    for c in range(n_b):
        p = body_patches[env, b_i, c]

        lbB = patch_body_b_local[env, p]
        bB = env * bodies_per_env + lbB
        startB = body_local_dof_start[bB]
        colsB = body_cols[bB]
        if i >= startB and i < startB + colsB:
            Gamma = patch_Gamma_Bcm_W[env, p]
            if body_is_floating[bB] == 1:
                impulse += Gamma[i - startB]
            else:
                base = body_src_row_start[bB] + (i - startB) * body_col_stride[bB]
                acc = scalar(0.0)
                for r in range(6):
                    acc += body_jac[base + r] * Gamma[r]
                impulse += acc

        lbA = patch_body_a_local[env, p]
        if lbA >= 0:
            bA = env * bodies_per_env + lbA
            startA = body_local_dof_start[bA]
            colsA = body_cols[bA]
            if i >= startA and i < startA + colsA:
                Gs = patch_minus_Gamma_Acm_W[env, p]
                if body_is_floating[bA] == 1:
                    impulse -= Gs[i - startA]
                else:
                    base = body_src_row_start[bA] + (i - startA) * body_col_stride[bA]
                    acc = scalar(0.0)
                    for r in range(6):
                        acc += body_jac[base + r] * Gs[r]
                    impulse -= acc
    constraint_impulse[env, i] = impulse

    # 2. Per-dof gain / limit constraint terms.
    dof_imp = scalar(0.0)
    if dof_constraints_enabled != 0:
        terms = dof_constraint_terms(
            dt_world[env],
            v_env[env, i],
            gain_active[env, i],
            gain_K[env, i],
            gain_b[env, i],
            gain_e[env, i],
            limit_lower_active[env, i],
            limit_upper_active[env, i],
            limit_vhat_lower[env, i],
            limit_vhat_upper[env, i],
            limit_Rinv[env, i],
        )
        dof_imp = terms[0]
        dof_hdiag[env, i] = terms[1]
        if terms[2] != scalar(0.0):
            wp.atomic_add(cost_c, env, terms[2])
    else:
        dof_hdiag[env, i] = scalar(0.0)
    dof_impulse[env, i] = dof_imp

    # 3. Gradient and momentum cost.
    #   gradient      = A v - r - impulse_patches - impulse_dof
    #   momentum cost = ½ vᵀA v - rᵀv
    # A is block diagonal here: only this body's 6 columns are nonzero,
    # and they are contiguous, so the same nonzero terms sum in order.
    av = scalar(0.0)
    gb_i = env * bodies_per_env + b_i
    js = body_local_dof_start[gb_i]
    for j in range(js, js + body_cols[gb_i]):
        av += a_env[env, i, j] * v_env[env, j]
    ri = r_env[env, i]
    grad[env, i] = av - ri - impulse - dof_imp
    wp.atomic_add(momentum_cost, env, scalar(0.5) * v_env[env, i] * av - ri * v_env[env, i])


@wp.kernel(module="unique")
def assemble_gradient_blocked_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    num_patches: int,
    dof_body: wp.array(dtype=int),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
    dof_per_env: int,
    bodies_per_env: int,
    dof_constraints_enabled: int,
    dt_world: wp.array(dtype=scalar),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    body_is_floating: wp.array(dtype=int),
    patch_Gamma_Bcm_W: wp.array(dtype=spatial, ndim=2),
    patch_minus_Gamma_Acm_W: wp.array(dtype=spatial, ndim=2),
    gain_active: wp.array(dtype=int, ndim=2),
    gain_K: wp.array(dtype=scalar, ndim=2),
    gain_b: wp.array(dtype=scalar, ndim=2),
    gain_e: wp.array(dtype=scalar, ndim=2),
    limit_lower_active: wp.array(dtype=int, ndim=2),
    limit_upper_active: wp.array(dtype=int, ndim=2),
    limit_vhat_lower: wp.array(dtype=scalar, ndim=2),
    limit_vhat_upper: wp.array(dtype=scalar, ndim=2),
    limit_Rinv: wp.array(dtype=scalar, ndim=2),
    a_env: wp.array(dtype=scalar, ndim=3),
    v_env: wp.array(dtype=scalar, ndim=2),
    r_env: wp.array(dtype=scalar, ndim=2),
    constraint_impulse: wp.array(dtype=scalar, ndim=2),
    dof_impulse: wp.array(dtype=scalar, ndim=2),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
):
    """Patch impulse JᵀΓ, per-dof gain/limit terms and the gradient, fused.

    All three are one thread per (env, dof i), and each reads only what the
    previous one wrote *at the same (env, i)*. As three launches that meant two
    round trips through global memory and two extra graph nodes per state
    evaluation, of which there are two per Newton iteration.

    Both atomic accumulators must be zeroed before this kernel. It adds the
    per-dof cost terms into `cost_c` *before* `reduce_patch_cost` adds the patch
    terms -- the same order the unfused version used, and worth keeping: the
    Newton convergence test compares successive costs, so reordering this f32
    reduction measurably changes the iteration count.
    """
    raw, i = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if i >= dof_per_env:
        return
    if active[env] == 0:
        return

    # 1. Patch impulse JᵀΓ for this dof.
    # Block layout: only the patches touching this dof's body can carry
    # an impulse for it, and they are listed in ascending slot order --
    # the same nonzero terms in the same order as the full patch scan.
    impulse = scalar(0.0)
    b_i = dof_body[i]
    n_b = body_patch_count[env, b_i]
    for c in range(n_b):
        p = body_patches[env, b_i, c]

        lbB = patch_body_b_local[env, p]
        bB = env * bodies_per_env + lbB
        startB = body_local_dof_start[bB]
        colsB = body_cols[bB]
        if i >= startB and i < startB + colsB:
            Gamma = patch_Gamma_Bcm_W[env, p]
            if body_is_floating[bB] == 1:
                impulse += Gamma[i - startB]
            else:
                base = body_src_row_start[bB] + (i - startB) * body_col_stride[bB]
                acc = scalar(0.0)
                for r in range(6):
                    acc += body_jac[base + r] * Gamma[r]
                impulse += acc

        lbA = patch_body_a_local[env, p]
        if lbA >= 0:
            bA = env * bodies_per_env + lbA
            startA = body_local_dof_start[bA]
            colsA = body_cols[bA]
            if i >= startA and i < startA + colsA:
                Gs = patch_minus_Gamma_Acm_W[env, p]
                if body_is_floating[bA] == 1:
                    impulse -= Gs[i - startA]
                else:
                    base = body_src_row_start[bA] + (i - startA) * body_col_stride[bA]
                    acc = scalar(0.0)
                    for r in range(6):
                        acc += body_jac[base + r] * Gs[r]
                    impulse -= acc
    constraint_impulse[env, i] = impulse

    # 2. Per-dof gain / limit constraint terms.
    dof_imp = scalar(0.0)
    if dof_constraints_enabled != 0:
        terms = dof_constraint_terms(
            dt_world[env],
            v_env[env, i],
            gain_active[env, i],
            gain_K[env, i],
            gain_b[env, i],
            gain_e[env, i],
            limit_lower_active[env, i],
            limit_upper_active[env, i],
            limit_vhat_lower[env, i],
            limit_vhat_upper[env, i],
            limit_Rinv[env, i],
        )
        dof_imp = terms[0]
        dof_hdiag[env, i] = terms[1]
        if terms[2] != scalar(0.0):
            wp.atomic_add(cost_c, env, terms[2])
    else:
        dof_hdiag[env, i] = scalar(0.0)
    dof_impulse[env, i] = dof_imp

    # 3. Gradient and momentum cost.
    #   gradient      = A v - r - impulse_patches - impulse_dof
    #   momentum cost = ½ vᵀA v - rᵀv
    # A is block diagonal here: only this body's 6 columns are nonzero,
    # and they are contiguous, so the same nonzero terms sum in order.
    av = scalar(0.0)
    gb_i = env * bodies_per_env + b_i
    js = body_local_dof_start[gb_i]
    for j in range(js, js + body_cols[gb_i]):
        av += a_env[env, i, j] * v_env[env, j]
    ri = r_env[env, i]
    grad[env, i] = av - ri - impulse - dof_imp
    wp.atomic_add(momentum_cost, env, scalar(0.5) * v_env[env, i] * av - ri * v_env[env, i])



# ---- block-layout diagonal assembly with folded scale/rhs, and split reductions ----
@wp.func
def _accumulate_patch_entry(
    h: scalar,
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    env: int,
    row0: int,
    oi: int,
    oj: int,
    Gww: mat33,
    Gwv: mat33,
    Gvv: mat33,
) -> scalar:
    """`h + sum_r Jc[r, oi] * (G Jc)[r, oj]` for one patch.

    The product column `G Jc[:, oj]` is formed here from the patch Hessian
    and the packed Jacobian column with exactly the expressions
    `pack_patch_hessian_blocks` used to materialize it, and the six terms are
    accumulated into `h` in the same row order, so the entry is the number
    the packed product gave -- without the [E, 6P, 12] product buffer being
    written and read back on every Newton iteration.
    """
    xv = vec3(Jc_pack[env, row0 + 0, oj], Jc_pack[env, row0 + 1, oj], Jc_pack[env, row0 + 2, oj])
    xw = vec3(Jc_pack[env, row0 + 3, oj], Jc_pack[env, row0 + 4, oj], Jc_pack[env, row0 + 5, oj])
    gw = Gww * xw + Gwv * xv
    gv = wp.transpose(Gwv) * xw + Gvv * xv
    h += Jc_pack[env, row0 + 0, oi] * gv[0]
    h += Jc_pack[env, row0 + 1, oi] * gv[1]
    h += Jc_pack[env, row0 + 2, oi] * gv[2]
    h += Jc_pack[env, row0 + 3, oi] * gw[0]
    h += Jc_pack[env, row0 + 4, oi] * gw[1]
    h += Jc_pack[env, row0 + 5, oi] * gw[2]
    return h


@wp.kernel(module="unique")
def pack_patch_jc(
    active: wp.array(dtype=int),
    num_patches: int,
    bodies_per_env: int,
    env_active_patch_count: wp.array(dtype=int),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
):
    # The Jacobian half of `pack_patch_hessian_blocks`, once per solve: the
    # patch Jacobian is a constant of the Newton loop (geometry is frozen
    # inside a solve), only the patch Hessian it is contracted with changes,
    # and that contraction now happens where the entry is formed.
    env, p, k = wp.tid()
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    if p >= env_active_patch_count[env]:
        return
    zero3 = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
    row0 = 6 * p
    xw = zero3
    xv = zero3
    has = 0
    if patch_pair_count_eff[env, p] > 0:
        if k < 6:
            lbB = patch_body_b_local[env, p]
            bB = env * bodies_per_env + lbB
            if k < body_cols[bB]:
                srcB = body_src_row_start[bB]
                strideB = body_col_stride[bB]
                xw = jac_rows3(body_jac, srcB, strideB, JAC_ROW_ANG, k)
                xv = jac_rows3(body_jac, srcB, strideB, JAC_ROW_LIN, k)
                has = 1
        else:
            lbA = patch_body_a_local[env, p]
            if lbA >= 0:
                bA = env * bodies_per_env + lbA
                if k - 6 < body_cols[bA]:
                    srcA = body_src_row_start[bA]
                    strideA = body_col_stride[bA]
                    aw = jac_rows3(body_jac, srcA, strideA, JAC_ROW_ANG, k - 6)
                    av = jac_rows3(body_jac, srcA, strideA, JAC_ROW_LIN, k - 6)
                    xw = zero3 - aw
                    xv = zero3 - (av + wp.cross(aw, patch_p_AB_W[env, p]))
                    has = 1
    if has == 0:
        for r in range(6):
            Jc_pack[env, row0 + r, k] = scalar(0.0)
        return
    Jc_pack[env, row0 + 0, k] = xv[0]
    Jc_pack[env, row0 + 1, k] = xv[1]
    Jc_pack[env, row0 + 2, k] = xv[2]
    Jc_pack[env, row0 + 3, k] = xw[0]
    Jc_pack[env, row0 + 4, k] = xw[1]
    Jc_pack[env, row0 + 5, k] = xw[2]


@wp.kernel(module="unique")
def hessian_diag_pass1(
    active: wp.array(dtype=int),
    bodies_per_env: int,
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    a_env: wp.array(dtype=scalar, ndim=3),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    diag_blk: wp.array(dtype=scalar, ndim=3),
    scale: wp.array(dtype=scalar, ndim=2),
    rhs: wp.array(dtype=scalar, ndim=3),
):
    # Unscaled 6x6 diagonal block per body (the body's patches in slot order,
    # then the per-dof diagonal term), parked in `diag_blk`; the diagonal
    # threads also emit the Jacobi row scale and scaled rhs, so the separate
    # scale/rhs pass -- which recomputed exactly these diagonal sums -- is
    # gone. `_row_scale` semantics from linalg.py.
    env, b, e = wp.tid()
    if active[env] == 0:
        return
    gb = env * bodies_per_env + b
    if body_cols[gb] == 0:
        return
    li = e / 6
    lj = e - 6 * li
    start = body_local_dof_start[gb]
    i = start + li
    j = start + lj
    h = a_env[env, i, j]
    n = body_patch_count[env, b]
    for c in range(n):
        p = body_patches[env, b, c]
        off = 6
        if patch_body_b_local[env, p] == b:
            off = 0
        row0 = 6 * p
        oi = off + li
        oj = off + lj
        h = _accumulate_patch_entry(
            h, Jc_pack, env, row0, oi, oj,
            patch_G_ww[env, p], patch_G_wv[env, p], patch_G_vv[env, p],
        )
    if i == j:
        h += dof_hdiag[env, i]
        si = scalar(1.0)
        if h > scalar(1.0e-30):
            si = scalar(1.0) / wp.sqrt(h)
        scale[env, i] = si
        rhs[env, i, 0] = -grad[env, i] * si
    diag_blk[env, b, e] = h


@wp.kernel(module="unique")
def hessian_diag_pass2(
    active: wp.array(dtype=int),
    emit_hessian: int,
    bodies_per_env: int,
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    diag_blk: wp.array(dtype=scalar, ndim=3),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    rel_shift: scalar,
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # Scaled copy of the parked diagonal blocks (all row scales now exist),
    # with the shift on the diagonal -- what `hessian_diag_blocks` wrote.
    env, b, e = wp.tid()
    if active[env] == 0:
        return
    gb = env * bodies_per_env + b
    if body_cols[gb] == 0:
        return
    li = e / 6
    lj = e - 6 * li
    start = body_local_dof_start[gb]
    i = start + li
    j = start + lj
    h = diag_blk[env, b, e]
    if emit_hessian != 0:
        hessian[env, i, j] = h
    scaled = h * chol_scale[env, i] * chol_scale[env, j]
    if i == j:
        scaled += rel_shift
    chol_a[env, i, j] = scaled


@wp.kernel(module="unique")
def scale_tol_partial(
    bodies_per_env: int,
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    a_env: wp.array(dtype=scalar, ndim=3),
    r_env: wp.array(dtype=scalar, ndim=2),
    d_scale: wp.array(dtype=scalar, ndim=2),
    a_inv_diag: wp.array(dtype=scalar, ndim=2),
    partial: wp.array(dtype=scalar, ndim=2),
):
    # `compute_scale_and_tolerance` split over (env, body): the per-dof
    # outputs in parallel, and each body's share of ||D r||^2 parked for a
    # deterministic in-order finish -- the one-thread-per-env original walked
    # all N dofs serially, which at thousands of worlds is a few warps' worth
    # of latency-bound threads.
    env, b = wp.tid()
    gb = env * bodies_per_env + b
    start = body_local_dof_start[gb]
    acc = scalar(0.0)
    for k in range(body_cols[gb]):
        i = start + k
        aii = a_env[env, i, i]
        aii = max(aii, scalar(1.0e-20))
        di = scalar(1.0) / wp.sqrt(aii)
        d_scale[env, i] = di
        a_inv_diag[env, i] = di * di
        ri = r_env[env, i]
        acc += di * ri * di * ri
    partial[env, b] = acc


@wp.kernel(module="unique")
def scale_tol_finalize(
    bodies_per_env: int,
    tolerance: scalar,
    partial: wp.array(dtype=scalar, ndim=2),
    scaled_tolerance: wp.array(dtype=scalar),
):
    env = wp.tid()
    norm_sq = scalar(0.0)
    for b in range(bodies_per_env):
        norm_sq += partial[env, b]
    sc = wp.sqrt(norm_sq)
    sc = max(sc, scalar(1.0))
    scaled_tolerance[env] = tolerance * sc


@wp.kernel(module="unique")
def gnorm_partial(
    bodies_per_env: int,
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    newton_active: wp.array(dtype=int),
    d_scale: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    partial: wp.array(dtype=scalar, ndim=2),
):
    # Each body's share of ||D grad||^2 for `update_active_finalize`.
    env, b = wp.tid()
    if newton_active[env] == 0:
        return
    gb = env * bodies_per_env + b
    start = body_local_dof_start[gb]
    acc = scalar(0.0)
    for k in range(body_cols[gb]):
        t = d_scale[env, start + k] * grad[env, start + k]
        acc += t * t
    partial[env, b] = acc


@wp.kernel(module="unique")
def update_active_finalize(
    bodies_per_env: int,
    max_iterations: int,
    closing_an_iteration: int,
    partial: wp.array(dtype=scalar, ndim=2),
    scaled_tolerance: wp.array(dtype=scalar),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
    cost_prev: wp.array(dtype=scalar),
    step_norm_sq: wp.array(dtype=scalar),
    ls_iterations: wp.array(dtype=int),
    ls_iterations_total: wp.array(dtype=int),
    iterations_env: wp.array(dtype=int),
    newton_active: wp.array(dtype=int),
    converged_env: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
):
    # Closes the Newton iteration that just ran, then tests convergence. Both
    # halves are one thread per env over the same arrays, and nothing between
    # the step commit and here reads the step-norm history or the iteration
    # count, so they ride in one launch. `closing_an_iteration` is 0 for the
    # evaluation *before* the loop, where no iteration has run to close.
    #
    # Newton convergence, one thread per env. Deactivates the env and
    # sets converged_env when any of three residuals falls to the single
    # threshold tol = scaled_tolerance[e] = newton_tolerance * max(1, ||D r||):
    #
    #   1. gradient:  ||D g||                 <= tol
    #   2. cost:      sqrt(2 (l_{k-1} - l_k)) <= tol          (k > 0)
    #   3. step size: ||D^-1 dv||             <= tol          (k > 0)
    #
    # All three are the same quantity in the same units -- a D-weighted
    # gradient norm -- which is what lets one tol serve all three. For (2)
    # that is the square root, not the raw cost decrease: a Newton step
    # with exact line search drops the cost by about half the Newton
    # decrement squared, l_{k-1} - l_k ~ ½ gᵀH^-1 g, so sqrt(2 dl) is an
    # H-weighted gradient norm against (1)'s diag(A)-weighted one.
    # Comparing the energy dl to tol directly would be a unit mismatch.
    #
    # (2) and (3) are what stop a solve that has hit the f32 floor, where
    # ||D g|| bottoms out near f32 epsilon times the problem scale and (1)
    # never trips. See `IcfParams.newton_tolerance`.
    #
    # Written as dl <= tol²/2 to avoid the square root. Requiring dl >= 0
    # keeps a line search that went slightly uphill (possible at f32) from
    # reading as convergence.
    env = wp.tid()
    if newton_active[env] == 0:
        return

    if closing_an_iteration != 0:
        iterations_env[env] = iterations_env[env] + 1
        ls_iterations_total[env] = ls_iterations_total[env] + ls_iterations[env]

    k = iterations_env[env]
    if k >= max_iterations:
        # Iteration budget exhausted; converged_env[env] stays 0.
        newton_active[env] = 0
        wp.printf(
            "[WARNING] ICF: env %d hit newton_max_iterations (%d) without converging\n",
            env,
            max_iterations,
        )
        return

    tol = scaled_tolerance[env]

    # We've converged if the gradient is small enough (criterion 1).
    # ||D grad||^2 from the per-body partials of `gnorm_partial`, summed
    # in body order (deterministic).
    gnorm_sq = scalar(0.0)
    for b in range(bodies_per_env):
        gnorm_sq += partial[env, b]
    if wp.sqrt(gnorm_sq) <= tol:
        newton_active[env] = 0
        converged_env[env] = 1
        return

    # We've converged if the cost has stopped decreasing (criterion 2).
    cost_cur = momentum_cost[env] + cost_c[env]
    if k > 0:
        improvement = cost_prev[env] - cost_cur
        if improvement >= scalar(0.0) and improvement <= scalar(0.5) * tol * tol:
            cost_prev[env] = cost_cur
            newton_active[env] = 0
            converged_env[env] = 1
            return
    cost_prev[env] = cost_cur

    # We've converged if the step just taken was small enough (criterion 3).
    # `step_norm_sq` holds ||D^-1 dv||^2 of that step, so it is only
    # meaningful once an iteration has run.
    if k > 0 and wp.sqrt(step_norm_sq[env]) <= tol:
        newton_active[env] = 0
        converged_env[env] = 1
        return

    wp.atomic_add(active_count, 0, 1)


@wp.kernel(module="unique")
def hessian_diag_pass1_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    bodies_per_env: int,
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    a_env: wp.array(dtype=scalar, ndim=3),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    body_patch_count: wp.array(dtype=int, ndim=2),
    body_patches: wp.array(dtype=int, ndim=3),
    Jc_pack: wp.array(dtype=scalar, ndim=3),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    dof_hdiag: wp.array(dtype=scalar, ndim=2),
    grad: wp.array(dtype=scalar, ndim=2),
    diag_blk: wp.array(dtype=scalar, ndim=3),
    scale: wp.array(dtype=scalar, ndim=2),
    rhs: wp.array(dtype=scalar, ndim=3),
):
    # Unscaled 6x6 diagonal block per body (the body's patches in slot order,
    # then the per-dof diagonal term), parked in `diag_blk`; the diagonal
    # threads also emit the Jacobi row scale and scaled rhs, so the separate
    # scale/rhs pass -- which recomputed exactly these diagonal sums -- is
    # gone. `_row_scale` semantics from linalg.py.
    raw, b, e = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if active[env] == 0:
        return
    gb = env * bodies_per_env + b
    if body_cols[gb] == 0:
        return
    li = e / 6
    lj = e - 6 * li
    start = body_local_dof_start[gb]
    i = start + li
    j = start + lj
    h = a_env[env, i, j]
    n = body_patch_count[env, b]
    for c in range(n):
        p = body_patches[env, b, c]
        off = 6
        if patch_body_b_local[env, p] == b:
            off = 0
        row0 = 6 * p
        oi = off + li
        oj = off + lj
        h = _accumulate_patch_entry(
            h, Jc_pack, env, row0, oi, oj,
            patch_G_ww[env, p], patch_G_wv[env, p], patch_G_vv[env, p],
        )
    if i == j:
        h += dof_hdiag[env, i]
        si = scalar(1.0)
        if h > scalar(1.0e-30):
            si = scalar(1.0) / wp.sqrt(h)
        scale[env, i] = si
        rhs[env, i, 0] = -grad[env, i] * si
    diag_blk[env, b, e] = h


@wp.kernel(module="unique")
def hessian_diag_pass2_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    emit_hessian: int,
    bodies_per_env: int,
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    diag_blk: wp.array(dtype=scalar, ndim=3),
    chol_scale: wp.array(dtype=scalar, ndim=2),
    rel_shift: scalar,
    hessian: wp.array(dtype=scalar, ndim=3),
    chol_a: wp.array(dtype=scalar, ndim=3),
):
    # Scaled copy of the parked diagonal blocks (all row scales now exist),
    # with the shift on the diagonal -- what `hessian_diag_blocks` wrote.
    raw, b, e = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if active[env] == 0:
        return
    gb = env * bodies_per_env + b
    if body_cols[gb] == 0:
        return
    li = e / 6
    lj = e - 6 * li
    start = body_local_dof_start[gb]
    i = start + li
    j = start + lj
    h = diag_blk[env, b, e]
    if emit_hessian != 0:
        hessian[env, i, j] = h
    scaled = h * chol_scale[env, i] * chol_scale[env, j]
    if i == j:
        scaled += rel_shift
    chol_a[env, i, j] = scaled

