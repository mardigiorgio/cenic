"""Exact line search along the Newton direction.

One-dimensional root finding on dl/dalpha, with a Newton-with-bisection step
inside a bracket. `ls_solve_tiled` runs the whole search for an environment in
a single cooperative-tile block: its threads stride over the env's contact
pairs and dofs to evaluate the trial derivatives at `v + alpha*dv`, reduce them
across the block, take the step, and loop -- so the bracket state never leaves
registers and a converged environment simply exits.

Independent of what the objective *is* -- it consumes only the scalar
derivatives the contact and dof kernels produce.
"""

# NOTE: no `from __future__ import annotations` -- see contact_law.py.
from functools import cache

import warp as wp

from icf_warp.contact_law import hc_antiderivative, hc_impulse_and_derivative
from icf_warp.kernels_dof import dof_constraint_terms
from icf_warp.spatial import _ang, _lin

wp.config.enable_backward = False

scalar = wp.float32
vec3 = wp.vec3
vec2 = wp.vec2
mat33 = wp.mat33
spatial = wp.spatial_vector

@wp.kernel(module="unique")
def reduce_patch_cost(
    active: wp.array(dtype=int),
    num_patches: int,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_cost: wp.array(dtype=scalar, ndim=2),
    cost: wp.array(dtype=scalar),
):
    env, p = wp.tid()
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    if patch_pair_count_eff[env, p] == 0:
        return
    wp.atomic_add(cost, env, patch_cost[env, p])

# =====================================================================
# Solver loop.
# =====================================================================

@wp.func
def solve_quadratic_in_unit_interval(a: scalar, b: scalar, c: scalar) -> scalar:
    # Root of a x² + b x + c in [0, 1]. Returns a negative value on
    # numerical failure -- callers fall back to a bisection-style guess,
    # since a kernel cannot raise.
    eps = scalar(2.220446049250313e-16)
    s = scalar(0.0)
    if wp.abs(a) < eps:
        if b == scalar(0.0):
            return scalar(-1.0)
        s = -c / b
    else:
        disc = b * b - scalar(4.0) * a * c
        if disc < scalar(0.0):
            return scalar(-1.0)
        sign = scalar(1.0)
        if b < scalar(0.0):
            sign = scalar(-1.0)
        s = (-b - sign * wp.sqrt(disc)) / (scalar(2.0) * a)
        if s < scalar(0.0) or s > scalar(1.0):
            s = c / (a * s)
    slop = scalar(1.0e-8)
    if s < -slop or s > scalar(1.0) + slop:
        return scalar(-1.0)
    return wp.clamp(s, scalar(0.0), scalar(1.0))

# -- Exact line search ---------------------------------------------------


@wp.kernel(module="unique")
def ls_momentum_coeffs(
    active: wp.array(dtype=int),
    dof_per_env: int,
    a_env: wp.array(dtype=scalar, ndim=3),
    grad: wp.array(dtype=scalar, ndim=2),
    constraint_impulse: wp.array(dtype=scalar, ndim=2),
    dof_impulse: wp.array(dtype=scalar, ndim=2),
    dv: wp.array(dtype=scalar, ndim=2),
    mom_a: wp.array(dtype=scalar),
    mom_b: wp.array(dtype=scalar),
    dell0: wp.array(dtype=scalar),
):
    # Quadratic momentum coefficients along the search direction:
    #   d ell_m / d alpha = mom_b + alpha * mom_a,
    #   mom_a = dv' A dv,  mom_b = (A v - r)' dv,
    # plus the total directional derivative at 0, dell0 = grad . dv,
    # which must be negative for the direction to be a descent direction.
    #
    # A v - r is *not* recomputed here: `assemble_gradient_terms` already
    # formed it at this same v, as grad = A v - r - impulse (patches) -
    # dof_impulse (gain/limit). Reusing it costs one O(N) read instead of a
    # second O(N^2) matvec, so the only quadratic work left is A*dv.
    #
    # One thread per (env, dof) rather than per env: each row of A*dv is
    # independent, and the three per-env scalars come out of an atomic
    # reduction. The accumulators must be zeroed by the caller.
    env, i = wp.tid()
    if i >= dof_per_env:
        return
    if active[env] == 0:
        return
    dvi = dv[env, i]
    adv = scalar(0.0)
    for j in range(dof_per_env):
        adv += a_env[env, i, j] * dv[env, j]
    gi = grad[env, i]
    avr = gi + constraint_impulse[env, i] + dof_impulse[env, i]
    wp.atomic_add(mom_a, env, dvi * adv)
    wp.atomic_add(mom_b, env, dvi * avr)
    wp.atomic_add(dell0, env, gi * dvi)

@wp.kernel(module="unique")
def ls_commit(
    dof_per_env: int,
    newton_active: wp.array(dtype=int),
    alpha: wp.array(dtype=scalar),
    dv: wp.array(dtype=scalar, ndim=2),
    d_scale: wp.array(dtype=scalar, ndim=2),
    v_env: wp.array(dtype=scalar, ndim=2),
    v_flat: wp.array(dtype=scalar),
    step_norm_sq: wp.array(dtype=scalar),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
):
    # v += alpha*dv and accumulate the scaled step norm
    # ||D^-1 dv||^2 = sum (sqrt(A_ii) * alpha * dv_i)^2 used by the
    # step-size convergence criterion. step_norm_sq must be zeroed
    # beforehand.
    env, i = wp.tid()
    if i >= dof_per_env:
        return
    if newton_active[env] == 0:
        return
    if i == 0:
        # The state evaluation that follows accumulates into these by
        # atomics; clearing them here saves it a launch.
        momentum_cost[env] = scalar(0.0)
        cost_c[env] = scalar(0.0)
    step = alpha[env] * dv[env, i]
    v_new = v_env[env, i] + step
    v_env[env, i] = v_new
    v_flat[env * dof_per_env + i] = v_new
    t = step / d_scale[env, i]
    wp.atomic_add(step_norm_sq, env, t * t)

# -- Exact line search: the whole root find, one block per environment -----


@wp.func
def _pair_trial_terms(
    dt: scalar,
    stiction_tolerance: scalar,
    a: scalar,
    env: int,
    slot: int,
    bodies_per_env: int,
    pair_patch: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    patch_Rt: wp.array(dtype=scalar, ndim=2),
    pair_p_BcmC_W: wp.array(dtype=vec3, ndim=2),
    pair_nhat_AB_W: wp.array(dtype=vec3, ndim=2),
    pair_stiffness: wp.array(dtype=scalar, ndim=2),
    pair_fe0: wp.array(dtype=scalar, ndim=2),
    pair_fn0: wp.array(dtype=scalar, ndim=2),
    pair_dissipation: wp.array(dtype=scalar, ndim=2),
    pair_mu_net: wp.array(dtype=scalar, ndim=2),
    V_WB: wp.array(dtype=spatial),
    U_WB: wp.array(dtype=spatial),
    U_AbB_W: wp.array(dtype=spatial, ndim=2),
) -> vec3:
    """One contact pair's (dl/da, d2l/da2, lc) at the trial point v + a*w.

    `eval_patch_quantities` contracted against the search direction, which is
    why the line search never calls that kernel. Writing out the 6x6 patch
    Hessian G_Bp and then forming Uᵀ G_Bp U is the same number as accumulating
    a scalar per contact, because with u_c = Uv + Uw x p_BcmC (the contact
    point's relative velocity along the search direction),

      Uᵀ G_Bp U  = Σ_c u_cᵀ G_c u_c,        -U·Γ_Bcm = -Σ_c u_c·γ_c,

    and G_c = c1(I - t̂t̂ᵀ) - (c1 + dγn/dvn) n̂n̂ᵀ needs only the three scalars
    u_c·u_c, t̂·u_c and n̂·u_c. The identity is exact: shifting the per-contact
    quantities to B's COM and contracting there is the same contraction
    reassociated. The whole 3x3 apparatus -- two skew-matrix products per
    contact, three mat33 per patch stored and reloaded -- and with it the
    entire trial patch pool, exists only to serve the state evaluation, which
    does need G_Bp assembled for the Newton Hessian.

    Returns vec3(dl, d2l, lc); the caller decides whether it wants `lc`.
    """
    p = pair_patch[env, slot]

    bB = env * bodies_per_env + patch_body_b_local[env, p]
    VB = V_WB[bB] + a * U_WB[bB]

    p_BC = pair_p_BcmC_W[env, slot]
    v_rel = _lin(VB) + wp.cross(_ang(VB), p_BC)

    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        VA = V_WB[bA] + a * U_WB[bA]
        p_AC = patch_p_AB_W[env, p] + p_BC
        v_rel -= _lin(VA) + wp.cross(_ang(VA), p_AC)

    U = U_AbB_W[env, p]
    u_c = _lin(U) + wp.cross(_ang(U), p_BC)

    n = pair_nhat_AB_W[env, slot]
    mu = pair_mu_net[env, slot]
    d = pair_dissipation[env, slot]
    k_s = pair_stiffness[env, slot]
    fe0 = pair_fe0[env, slot]
    n0 = pair_fn0[env, slot] * dt

    vs = wp.max(stiction_tolerance, mu * patch_Rt[env, p] * n0)
    vn = wp.dot(v_rel, n)
    vt = v_rel - vn * n
    vt_soft = wp.sqrt(wp.dot(vt, vt) + vs * vs) - vs
    t_hat = vt / (vt_soft + vs)

    gn_pair = hc_impulse_and_derivative(dt, vn, fe0, k_s, d)
    gn = gn_pair[0]
    dgn = gn_pair[1]
    c1 = mu * n0 / (vt_soft + vs)

    tu = wp.dot(t_hat, u_c)
    nu = wp.dot(n, u_c)
    uu = wp.dot(u_c, u_c)

    # -u_c·γ_c with γ_c = -mu·t̂·n0 + γn·n̂.
    return vec3(
        mu * n0 * tu - gn * nu,
        c1 * (uu - tu * tu) - (c1 + dgn) * nu * nu,
        mu * vt_soft * n0 - hc_antiderivative(dt, vn, fe0, k_s, d),
    )


@cache
def make_ls_solve_tiled(block_dim: int):
    """The exact line search as one cooperative-tile kernel per environment.

    One block per env runs the *whole* root find: it evaluates dl/da, d2l/da2
    (and l_c) at a trial alpha with its threads striding over the env's contact
    pairs and dofs, reduces them across the block, and takes the
    Newton-with-bisection step -- then loops, all inside the launch.

    That is the point. Driven as separate launches under `wp.capture_while` the
    loop had to run until the *slowest* environment finished, and every trip
    launched over all of them: at 512 worlds only 3.3% of environments were
    still bracketing at the first trip, and the loop paid 1533 env-iterations
    for the 82.5 it needed -- 18.6x, growing with world count (1.0x at 1 world,
    2.7x at 20). Here a converged block simply exits and frees its SM, so the
    cost is what the environments actually need. It also collapses the ~4 + 2
    launches per trip to one, which is what matters at the other end of the
    range, where the step is launch-latency bound.

    The bracket state (`x_lower`/`x_upper`/`f_upper`, the step history) lives in
    registers rather than in per-env arrays, and the three trial accumulators
    are block reductions rather than atomics into global memory, so none of
    them needs a buffer.

    Every `wp.tile_*` call must be reached by the whole block, so every branch
    around one is on a block-uniform quantity: the env's masks, or a scalar the
    block just reduced. Cached on `block_dim`, which sizes the reduction tile.
    """
    T = int(block_dim)

    @wp.func
    def _block_sum3(tid: int, v: vec3) -> vec3:
        # Three block reductions in one shared tile of vec3, so the block
        # crosses one barrier per trial evaluation instead of three.
        t = wp.tile_zeros((T,), dtype=vec3, storage="shared")
        t[tid] = v
        s = wp.tile_sum(t)
        return wp.tile_extract(s, 0)

    @wp.kernel(module="unique")
    def ls_solve_tiled(
        dof_per_env: int,
        bodies_per_env: int,
        dof_constraints_enabled: int,
        dt_world: wp.array(dtype=scalar),
        stiction_tolerance: scalar,
        alpha_max: scalar,
        ls_tolerance: scalar,
        max_ls_iterations: int,
        newton_active: wp.array(dtype=int),
        mom_a: wp.array(dtype=scalar),
        mom_b: wp.array(dtype=scalar),
        dell0: wp.array(dtype=scalar),
        momentum_cost: wp.array(dtype=scalar),
        cost_c: wp.array(dtype=scalar),
        env_pair_total: wp.array(dtype=int),
        pair_patch: wp.array(dtype=int, ndim=2),
        patch_body_b_local: wp.array(dtype=int, ndim=2),
        patch_body_a_local: wp.array(dtype=int, ndim=2),
        patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
        patch_Rt: wp.array(dtype=scalar, ndim=2),
        pair_p_BcmC_W: wp.array(dtype=vec3, ndim=2),
        pair_nhat_AB_W: wp.array(dtype=vec3, ndim=2),
        pair_stiffness: wp.array(dtype=scalar, ndim=2),
        pair_fe0: wp.array(dtype=scalar, ndim=2),
        pair_fn0: wp.array(dtype=scalar, ndim=2),
        pair_dissipation: wp.array(dtype=scalar, ndim=2),
        pair_mu_net: wp.array(dtype=scalar, ndim=2),
        V_WB: wp.array(dtype=spatial),
        U_WB: wp.array(dtype=spatial),
        U_AbB_W: wp.array(dtype=spatial, ndim=2),
        gain_active: wp.array(dtype=int, ndim=2),
        gain_K: wp.array(dtype=scalar, ndim=2),
        gain_b: wp.array(dtype=scalar, ndim=2),
        gain_e: wp.array(dtype=scalar, ndim=2),
        limit_lower_active: wp.array(dtype=int, ndim=2),
        limit_upper_active: wp.array(dtype=int, ndim=2),
        limit_vhat_lower: wp.array(dtype=scalar, ndim=2),
        limit_vhat_upper: wp.array(dtype=scalar, ndim=2),
        limit_Rinv: wp.array(dtype=scalar, ndim=2),
        v_env: wp.array(dtype=scalar, ndim=2),
        dv_env: wp.array(dtype=scalar, ndim=2),
        alpha: wp.array(dtype=scalar),
        ls_status: wp.array(dtype=int),
        ls_iterations: wp.array(dtype=int),
    ):
        env, tid = wp.tid()

        # Block-uniform: the whole block leaves together, so no tile op is
        # skipped by only part of it.
        if newton_active[env] == 0:
            if tid == 0:
                ls_iterations[env] = 0
            return

        # Block-uniform: every thread of the block shares one env.
        dt = dt_world[env]
        n_pairs = env_pair_total[env]

        # --- trial evaluation at alpha_max, with the cost (Hermite guess) ---
        acc = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
        for slot in range(tid, n_pairs, T):
            acc += _pair_trial_terms(
                dt, stiction_tolerance, alpha_max, env, slot, bodies_per_env,
                pair_patch, patch_body_b_local, patch_body_a_local, patch_p_AB_W,
                patch_Rt, pair_p_BcmC_W, pair_nhat_AB_W, pair_stiffness, pair_fe0,
                pair_fn0, pair_dissipation, pair_mu_net, V_WB, U_WB, U_AbB_W,
            )
        if dof_constraints_enabled != 0:
            for j in range(tid, dof_per_env, T):
                v_a = v_env[env, j] + alpha_max * dv_env[env, j]
                terms = dof_constraint_terms(
                    dt, v_a,
                    gain_active[env, j], gain_K[env, j], gain_b[env, j], gain_e[env, j],
                    limit_lower_active[env, j], limit_upper_active[env, j],
                    limit_vhat_lower[env, j], limit_vhat_upper[env, j],
                    limit_Rinv[env, j],
                )
                w = dv_env[env, j]
                acc += vec3(-w * terms[0], w * w * terms[1], terms[2])
        red = _block_sum3(tid, acc)

        # --- open the search (was ls_init) ---------------------------------
        # Every thread reruns this off the reduced scalars: it is a handful of
        # flops on values the whole block already holds, where electing one
        # thread would cost a second barrier to broadcast the result.
        iteration = int(0)
        status = int(0)
        root = alpha_max
        done = int(0)

        d0 = dell0[env]
        if d0 >= scalar(0.0):
            # dl/dalpha(0) must be negative (H is SPD); flag and skip.
            status = -2
            root = scalar(0.0)
            done = 1

        dell_amax = mom_b[env] + mom_a[env] * alpha_max + red[0]
        if done == 0 and dell_amax <= scalar(2.220446049250313e-16):
            # Still descending at alpha_max: accept it outright.
            done = 1

        scale = -d0
        x_lower = scalar(0.0)
        x_upper = alpha_max
        f_upper = scalar(0.0)
        minus_dx = -alpha_max
        minus_dx_prev = -alpha_max

        if done == 0:
            # Cubic Hermite initial guess between 0 and alpha_max.
            ell0 = momentum_cost[env] + cost_c[env]
            ell = (
                momentum_cost[env]
                + mom_b[env] * alpha_max
                + scalar(0.5) * mom_a[env] * alpha_max * alpha_max
                + red[2]
            )
            ca = scalar(2.0) * (ell0 - ell) + d0 * alpha_max + dell_amax * alpha_max
            cb = (
                -scalar(3.0) * (ell0 - ell)
                - scalar(2.0) * d0 * alpha_max
                - dell_amax * alpha_max
            )
            cc = d0 * alpha_max
            t = solve_quadratic_in_unit_interval(
                scalar(3.0) * ca, scalar(2.0) * cb, cc
            )
            if t < scalar(0.0):
                t = scalar(0.5)  # Defensive fallback: bisection start.
            root = alpha_max * t
            if root <= scalar(0.0):
                root = scalar(0.5) * alpha_max
            f_upper = dell_amax / scale

        # --- Newton-with-bisection on f(a) = dl/da(a) / (-dl(0)) ------------
        # `done` is block-uniform (it is a function of block-reduced scalars
        # only), so the whole block runs the same number of trips and every
        # `_block_sum3` below is reached by all of it.
        for _it in range(max_ls_iterations):
            if done != 0:
                break
            tacc = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
            for slot in range(tid, n_pairs, T):
                tacc += _pair_trial_terms(
                    dt, stiction_tolerance, root, env, slot, bodies_per_env,
                    pair_patch, patch_body_b_local, patch_body_a_local,
                    patch_p_AB_W, patch_Rt, pair_p_BcmC_W, pair_nhat_AB_W,
                    pair_stiffness, pair_fe0, pair_fn0, pair_dissipation,
                    pair_mu_net, V_WB, U_WB, U_AbB_W,
                )
            if dof_constraints_enabled != 0:
                for j in range(tid, dof_per_env, T):
                    v_a = v_env[env, j] + root * dv_env[env, j]
                    terms = dof_constraint_terms(
                        dt, v_a,
                        gain_active[env, j], gain_K[env, j], gain_b[env, j],
                        gain_e[env, j], limit_lower_active[env, j],
                        limit_upper_active[env, j], limit_vhat_lower[env, j],
                        limit_vhat_upper[env, j], limit_Rinv[env, j],
                    )
                    w = dv_env[env, j]
                    tacc += vec3(-w * terms[0], w * w * terms[1], scalar(0.0))
            tred = _block_sum3(tid, tacc)

            iteration += 1
            f = (mom_b[env] + mom_a[env] * root + tred[0]) / scale
            df = (mom_a[env] + tred[1]) / scale

            # Maintain the bracket: replace the side whose sign f matches.
            if (f < scalar(0.0)) == (f_upper >= scalar(0.0)):
                x_lower = root
            else:
                x_upper = root
                f_upper = f

            if wp.abs(f) < ls_tolerance:
                done = 1
            elif iteration >= max_ls_iterations:
                status = -5
                done = 1
            else:
                newton_is_slow = scalar(2.0) * wp.abs(f) > wp.abs(minus_dx_prev * df)
                minus_dx_prev = minus_dx

                bisect_minus_dx = scalar(0.5) * (x_lower - x_upper)
                next_minus_dx = bisect_minus_dx
                next_root = x_lower - bisect_minus_dx
                if not newton_is_slow and wp.abs(df) > scalar(0.0):
                    newton_minus_dx = f / df
                    newton_root = root - newton_minus_dx
                    if (
                        wp.isfinite(newton_root)
                        and newton_root >= x_lower
                        and newton_root <= x_upper
                    ):
                        next_minus_dx = newton_minus_dx
                        next_root = newton_root

                minus_dx = next_minus_dx
                root = next_root
                if wp.abs(next_minus_dx) < ls_tolerance:
                    done = 1

        if tid == 0:
            alpha[env] = root
            ls_status[env] = status
            ls_iterations[env] = iteration

    return ls_solve_tiled


# ---- march-compaction variants (active_map indirection) ----

@wp.kernel(module="unique")
def reduce_patch_cost_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    num_patches: int,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_cost: wp.array(dtype=scalar, ndim=2),
    cost: wp.array(dtype=scalar),
):
    raw, p = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    if patch_pair_count_eff[env, p] == 0:
        return
    wp.atomic_add(cost, env, patch_cost[env, p])

# =====================================================================
# Solver loop.
# =====================================================================

@wp.kernel(module="unique")
def ls_momentum_coeffs_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    dof_per_env: int,
    a_env: wp.array(dtype=scalar, ndim=3),
    grad: wp.array(dtype=scalar, ndim=2),
    constraint_impulse: wp.array(dtype=scalar, ndim=2),
    dof_impulse: wp.array(dtype=scalar, ndim=2),
    dv: wp.array(dtype=scalar, ndim=2),
    mom_a: wp.array(dtype=scalar),
    mom_b: wp.array(dtype=scalar),
    dell0: wp.array(dtype=scalar),
):
    # Quadratic momentum coefficients along the search direction:
    #   d ell_m / d alpha = mom_b + alpha * mom_a,
    #   mom_a = dv' A dv,  mom_b = (A v - r)' dv,
    # plus the total directional derivative at 0, dell0 = grad . dv,
    # which must be negative for the direction to be a descent direction.
    #
    # A v - r is *not* recomputed here: `assemble_gradient_terms` already
    # formed it at this same v, as grad = A v - r - impulse (patches) -
    # dof_impulse (gain/limit). Reusing it costs one O(N) read instead of a
    # second O(N^2) matvec, so the only quadratic work left is A*dv.
    #
    # One thread per (env, dof) rather than per env: each row of A*dv is
    # independent, and the three per-env scalars come out of an atomic
    # reduction. The accumulators must be zeroed by the caller.
    raw, i = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if i >= dof_per_env:
        return
    if active[env] == 0:
        return
    dvi = dv[env, i]
    adv = scalar(0.0)
    for j in range(dof_per_env):
        adv += a_env[env, i, j] * dv[env, j]
    gi = grad[env, i]
    avr = gi + constraint_impulse[env, i] + dof_impulse[env, i]
    wp.atomic_add(mom_a, env, dvi * adv)
    wp.atomic_add(mom_b, env, dvi * avr)
    wp.atomic_add(dell0, env, gi * dvi)

@wp.kernel(module="unique")
def ls_commit_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    dof_per_env: int,
    newton_active: wp.array(dtype=int),
    alpha: wp.array(dtype=scalar),
    dv: wp.array(dtype=scalar, ndim=2),
    d_scale: wp.array(dtype=scalar, ndim=2),
    v_env: wp.array(dtype=scalar, ndim=2),
    v_flat: wp.array(dtype=scalar),
    step_norm_sq: wp.array(dtype=scalar),
    momentum_cost: wp.array(dtype=scalar),
    cost_c: wp.array(dtype=scalar),
):
    # v += alpha*dv and accumulate the scaled step norm
    # ||D^-1 dv||^2 = sum (sqrt(A_ii) * alpha * dv_i)^2 used by the
    # step-size convergence criterion. step_norm_sq must be zeroed
    # beforehand.
    raw, i = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if i >= dof_per_env:
        return
    if newton_active[env] == 0:
        return
    if i == 0:
        # The state evaluation that follows accumulates into these by
        # atomics; clearing them here saves it a launch.
        momentum_cost[env] = scalar(0.0)
        cost_c[env] = scalar(0.0)
    step = alpha[env] * dv[env, i]
    v_new = v_env[env, i] + step
    v_env[env, i] = v_new
    v_flat[env * dof_per_env + i] = v_new
    t = step / d_scale[env, i]
    wp.atomic_add(step_norm_sq, env, t * t)

# -- Exact line search: the whole root find, one block per environment -----

