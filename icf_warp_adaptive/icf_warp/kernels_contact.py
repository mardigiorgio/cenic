"""Contact kernels: body velocities, per-patch constraint quantities, and the
per-pair impulses/Hessian blocks.

`eval_patch_quantities` is the heart of the objective: for each patch it
accumulates the cost, the spatial impulse Gamma_Bcm and the 6x6 contact Hessian
G_Bp (stored as the three blocks G_ww / G_wv / G_vv, which name the
angular/linear blocks; in Newton's linear-first layout G_vv is the top-left one
and the off-diagonal G_wv^T follows by symmetry).

`jac_rows3` lives here as the packed-Jacobian row accessor; the Newton-loop
kernels import it, since they read the same `body_jac` layout.

`accumulate_patch_hessian_dense` is the O(nv^2 P) reference contraction, kept
as the cross-check `tests/test_icf_math.py` runs the packed path against.
"""

# NOTE: no `from __future__ import annotations` -- see contact_law.py.
import warp as wp

from icf_warp.contact_law import hc_antiderivative, hc_impulse_and_derivative
from icf_warp.spatial import _ang, _lin, _spatial

wp.config.enable_backward = False

scalar = wp.float32
vec3 = wp.vec3
vec2 = wp.vec2
mat33 = wp.mat33
spatial = wp.spatial_vector

# Row offsets of the linear and angular triples inside a 6-row Jacobian block,
# matching Newton's linear-first spatial layout. Named rather than spelled 0/3
# at the call sites so the two are impossible to transpose by accident.
JAC_ROW_LIN = 0
JAC_ROW_ANG = 3


# -- Body Jacobian access ------------------------------------------------


@wp.func
def jac_rows3(
    J: wp.array(dtype=scalar), src: int, stride: int, r0: int, k: int
) -> vec3:
    """Read three consecutive rows of body b's Jacobian column k.

    The COM-referenced Jacobian is read straight out of free motion's
    articulation-packed `J` rather than from an expanded [body, 6, N] copy.
    Body b owns 6 rows starting at `body_src_row_start[b]` of a **column-major**
    articulation block, so those 6 rows are 6 consecutive elements of each
    column and successive columns are `body_col_stride[b]` apart. The block's
    columns cover env-local dofs [start, start + cols) — the dofs that actually
    support the body, its own joint's and its ancestors'. Every other column of
    the articulation is structurally zero, and every caller below guards on the
    range, so nothing is lost by neither materializing nor visiting them.

    `body_src_row_start[b] < 0` marks a body with no J block at all; those carry
    `body_cols[b] == 0`, so the callers' range guards exclude them and no
    separate check is needed here.

    Args:
        J:      free motion's articulation-packed Jacobian, flat
        src:    body_src_row_start[b], first element of b's row range
        stride: body_col_stride[b], elements between consecutive columns
        r0:     first of the three consecutive rows to read
                (JAC_ROW_LIN or JAC_ROW_ANG)
        k:      column *within the block*, i.e. env-local dof - start

    Returns:
        vec3(J[r0, k], J[r0+1, k], J[r0+2, k]) -- one 12-byte contiguous read
    """
    base = src + k * stride + r0
    return vec3(J[base], J[base + 1], J[base + 2])


# -- Body spatial velocities ------------------------------------------


@wp.kernel(module="unique")
def advance_body_velocities(
    active: wp.array(dtype=int),
    body_active: wp.array(dtype=int),
    alpha: wp.array(dtype=scalar),
    U_WB: wp.array(dtype=spatial),
    bodies_per_env: int,
    V_WB: wp.array(dtype=spatial),
):
    """V_WB += alpha * U_WB, the line search's accepted step applied to J v.

    `J` is assembled once per substep and is not touched inside the Newton
    loop, so it is a constant of that loop and `J (v + alpha dv) = J v +
    alpha (J dv)` exactly. The line search has already produced both terms --
    `V_WB = J v` from the previous state evaluation and `U_WB = J dv` from its
    own setup -- so the state evaluation that follows `ls_commit` can advance
    `V_WB` in place instead of recomputing the product.

    That matters because the product is the expensive one: `J`'s support span
    is ~7.4 KB per environment on robot_h1 against 480 bytes for a `V_WB`, so
    this reads ~5x less than `body_spatial_velocities` and touches `J` not at
    all. Two of the five `J` passes a substep made were this product.

    The identity is the same one the line search itself evaluates its trial
    iterates with, so this makes the committed state consistent with the
    search that chose it rather than introducing a new approximation.

    The guards mirror `body_spatial_velocities` exactly -- an inactive env or
    body leaves `V_WB` stale under both, and `U_WB` was masked identically --
    so the two are interchangeable.

    Args:
        active:         1 if env is still being solved, else skip          [-]
        body_active:    1 if body is in an active patch, else skip         [-]
        alpha:          per-env accepted step length from the line search  [-]
        U_WB:           J dv, the search direction's body velocities  [m/s, rad/s]
        bodies_per_env: layout stride

    Outputs:
        V_WB[b]: updated spatial velocity of body b, about its COM in W.
    """
    body = wp.tid()
    env = body // bodies_per_env
    if active[env] == 0:
        return
    if body_active[body] == 0:
        return
    V_WB[body] = V_WB[body] + alpha[env] * U_WB[body]


@wp.kernel(module="unique")
def body_spatial_velocities(
    active: wp.array(dtype=int),
    body_active: wp.array(dtype=int),
    body_jac: wp.array(dtype=scalar),
    body_src_row_start: wp.array(dtype=int),
    body_local_dof_start: wp.array(dtype=int),
    body_cols: wp.array(dtype=int),
    body_col_stride: wp.array(dtype=int),
    body_is_floating: wp.array(dtype=int),
    v_flat: wp.array(dtype=scalar),
    dof_per_env: int,
    bodies_per_env: int,
    V_WB: wp.array(dtype=spatial),
):
    """V_WB = J_WB v, the per-body spatial velocity about the COM in W.

    `J_WB` is the COM-referenced spatial-velocity Jacobian assembled by free
    motion. Columns outside the body's articulation dof range are structurally
    zero, so only the active range is iterated. A floating body (one free joint)
    has J_WB = I and takes a fast path that skips the product entirely.

    One thread per body (global index `body` in [0, E*B); env =
    body // bodies_per_env). The same kernel computes V_WB0 = J*v0 and
    U_WB = J*w, by passing v0 / the search direction as `v_flat`.

    Args:
        active:               1 if env is still being solved, else skip    [-]
        body_jac:             free motion's packed Jacobian; body b's 6 x cols
                              block starts at body_src_row_start[b], rows
                              [lin(3); ang(3)], maps v -> V_WB             [-]
        body_src_row_start:   first element of b's block, or -1 if it has none
        body_local_dof_start: first env-local velocity index owned by b
        body_cols:            # of velocities in b's articulation (J columns)
        body_col_stride:      elements between consecutive J columns
        body_is_floating:     1 -> J_WB is identity (free body), use fast path
        v_flat:               generalized velocities v [E*dof_per_env], Newton
                              dof order, flat over envs            [m/s, rad/s]
        dof_per_env, bodies_per_env: layout strides

    Outputs:
        V_WB[b]: spatial velocity of body b measured & expressed in W, about its
                 COM, 6-vector [v(3) m/s; omega(3) rad/s].
    """
    body = wp.tid()
    env = body // bodies_per_env
    if active[env] == 0:
        return
    # Only bodies in an active contact patch need a spatial velocity; every
    # V_WB reader guards on patch_pair_count_eff==0, so skipping inactive
    # bodies is correctness-preserving and avoids the J*v work for ~all
    # bodies on sparsely-contacting high-DOF robots.
    if body_active[body] == 0:
        return
    base = env * dof_per_env
    dof_start = body_local_dof_start[body]

    if body_is_floating[body] == 1:
        V_WB[body] = spatial(
            v_flat[base + dof_start + 0],
            v_flat[base + dof_start + 1],
            v_flat[base + dof_start + 2],
            v_flat[base + dof_start + 3],
            v_flat[base + dof_start + 4],
            v_flat[base + dof_start + 5],
        )
        return

    # Row-indexed rather than named lin/ang: this loop copies J's six rows
    # into the spatial vector's six slots in order, and the two share a layout.
    r0 = scalar(0.0)
    r1 = scalar(0.0)
    r2 = scalar(0.0)
    r3 = scalar(0.0)
    r4 = scalar(0.0)
    r5 = scalar(0.0)
    cols = body_cols[body]
    stride = body_col_stride[body]
    src = body_src_row_start[body]
    # Column j's six rows are six consecutive elements, so each iteration is
    # one 24-byte burst rather than six loads a row-stride apart. That is
    # what makes this kernel -- the single most expensive one in the step on
    # a contact-saturated humanoid -- memory-efficient at all.
    for j in range(cols):
        vj = v_flat[base + dof_start + j]
        k = src + j * stride
        r0 += body_jac[k + 0] * vj
        r1 += body_jac[k + 1] * vj
        r2 += body_jac[k + 2] * vj
        r3 += body_jac[k + 3] * vj
        r4 += body_jac[k + 4] * vj
        r5 += body_jac[k + 5] * vj
    V_WB[body] = spatial(r0, r1, r2, r3, r4, r5)


# -- Patch quantities: cost, spatial impulse, patch Hessian -------------


@wp.kernel(module="unique")
def eval_patch_quantities(
    active: wp.array(dtype=int),
    num_patches: int,
    bodies_per_env: int,
    dt_world: wp.array(dtype=scalar),
    stiction_tolerance: scalar,
    patch_pair_start: wp.array(dtype=int, ndim=2),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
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
    patch_cost: wp.array(dtype=scalar, ndim=2),
    patch_Gamma_Bcm_W: wp.array(dtype=spatial, ndim=2),
    patch_minus_Gamma_Acm_W: wp.array(dtype=spatial, ndim=2),
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    pair_gamma_W: wp.array(dtype=vec3, ndim=2),
):
    """Per-patch cost, spatial impulse and 6x6 Hessian, at the current v.

    One thread per (env, patch slot p), looping the patch's pair segment
    serially and accumulating in registers: the patch cost, the spatial impulse
    Gamma_Bcm_W, and the 6x6 patch Hessian G_Bp (blocks Gww/Gwv/Gvv). Serial
    accumulation is deterministic given the slot contents and avoids 27 atomics
    per pair.

    All of it is in the world frame: the normal enters only through the
    projections n nᵀ, so no contact-frame rotation is ever formed.

    `patch_minus_Gamma_Acm_W` holds the shifted impulse
    ShiftSpatialForce(Gamma_Bcm_W, p_AB_W), used by both the gradient's A side
    and the Hessian pack. A patch with patch_pair_count_eff == 0 is inactive and
    its outputs are zeroed.

    Args (model/topology):
        active:               1 if env still being solved                 [-]
        num_patches, bodies_per_env: layout
        dt_world:             per-world time step delta-t, indexed by env [s]
        stiction_tolerance:   vs, regularized-friction slip scale         [m/s]
        patch_pair_start:     first pair-slot index of patch p's segment
        patch_pair_count_eff: # active contact pairs in patch p           [-]
        patch_body_b_local:   env-local index of body B (always dynamic)
        patch_body_a_local:   env-local index of body A, or -1 if anchored
        patch_p_AB_W:         position from A's COM to B's COM, in W      [m]
        patch_Rt:             SAP friction regularization Rt = sigma*w    [1/kg]

    Args (per pair, indexed [e, patch_pair_start+k]):
        pair_p_BcmC_W:    position from B's COM to contact point C, in W  [m]
        pair_nhat_AB_W:   unit contact normal A->B, in W                  [-]
        pair_stiffness:   linear contact stiffness k                      [N/m]
        pair_fe0:         previous-step elastic normal force fe0          [N]
        pair_fn0:         previous-step normal force fn0 (n0 = dt*fn0)    [N]
        pair_dissipation: Hunt & Crossley dissipation d                   [s/m]
        pair_mu_net:      Streibeck-interpolated friction coeff mu        [-]

    Args (state):
        V_WB: body spatial velocities at the current v, about each body's COM
              in W                                             [m/s; rad/s]

    Outputs (per [e, p]):
        patch_cost:            patch contribution to the contact cost ℓc  [J]
        patch_Gamma_Bcm_W:     spatial impulse on B about its COM, in W
                               [N*s(3); N*m*s(3)]
        patch_minus_Gamma_Acm_W: Shift(Gamma_Bcm_W, p_AB_W); A-side term, in W
        patch_G_{ww,wv,vv}:    3x3 blocks of the 6x6 patch Hessian G_Bp about
                               B's COM, in W (d(impulse)/d(vel))
    """
    # Env outer, patch slot inner. Making `env` the fastest-varying index
    # instead removes the warp divergence between active and idle slots, but
    # measured 4% *slower* end to end (robot_h1, 1024 worlds): the pair
    # arrays are [env, slot], so a thread's inner loop walks them
    # contiguously and neighbouring threads stay within a couple of cache
    # lines. Transposing them to [slot, env] as well is what it would take.
    env, p = wp.tid()
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    dt = dt_world[env]

    zero3 = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
    zero33 = mat33(
        scalar(0.0), scalar(0.0), scalar(0.0),
        scalar(0.0), scalar(0.0), scalar(0.0),
        scalar(0.0), scalar(0.0), scalar(0.0),
    )

    count = patch_pair_count_eff[env, p]
    if count == 0:
        # No zero-fill: every consumer of these pools (reduce_patch_cost,
        # assemble_gradient_terms, pack_patch_hessian_products,
        # cost_along_line_contraction) skips a slot with
        # patch_pair_count_eff == 0, so writing zeros here was ~40 floats per
        # idle slot per launch and nothing ever read them.
        return

    # Only the Newton iterate is evaluated here: the line search has its own
    # `ls_trial_terms`, which re-derives these per-contact quantities at the
    # trial point and contracts them on the spot rather than storing a
    # second patch pool.
    bB = env * bodies_per_env + patch_body_b_local[env, p]
    VB = V_WB[bB]
    w_WB = _ang(VB)
    v_WB = _lin(VB)

    lbA = patch_body_a_local[env, p]
    p_AB = patch_p_AB_W[env, p]
    w_WA = zero3
    v_WA = zero3
    if lbA >= 0:
        VA = V_WB[env * bodies_per_env + lbA]
        w_WA = _ang(VA)
        v_WA = _lin(VA)

    Rt = patch_Rt[env, p]
    start = patch_pair_start[env, p]

    cost = scalar(0.0)
    Gamma_t = zero3
    Gamma_f = zero3
    G_ww = zero33
    G_wv = zero33
    G_vv = zero33

    for j in range(count):
        slot = start + j
        p_BC = pair_p_BcmC_W[env, slot]

        # Relative contact-point velocity v_AcBc_W
        # (CalcContactVelocities).
        v_rel = v_WB + wp.cross(w_WB, p_BC)
        if lbA >= 0:
            p_AC = p_AB + p_BC
            v_rel = v_rel - (v_WA + wp.cross(w_WA, p_AC))

        # Lagged Hunt & Crossley model (CalcLaggedHuntCrossleyModel).
        n = pair_nhat_AB_W[env, slot]
        mu = pair_mu_net[env, slot]
        d = pair_dissipation[env, slot]
        k_s = pair_stiffness[env, slot]
        fe0 = pair_fe0[env, slot]
        n0 = pair_fn0[env, slot] * dt

        # Friction regularization eps = max(vs, mu*Rt*n0); paper Eq. 26.
        vs = wp.max(stiction_tolerance, mu * Rt * n0)

        vn = wp.dot(v_rel, n)
        vt = v_rel - vn * n
        vt_soft = wp.sqrt(wp.dot(vt, vt) + vs * vs) - vs
        t_hat = vt / (vt_soft + vs)

        gn_pair = hc_impulse_and_derivative(dt, vn, fe0, k_s, d)
        gn = gn_pair[0]
        dgn = gn_pair[1]
        N = hc_antiderivative(dt, vn, fe0, k_s, d)

        cost += mu * vt_soft * n0 - N
        gamma = -mu * t_hat * n0 + gn * n
        pair_gamma_W[env, slot] = gamma  # impulse at C, world, A->B [N·s]

        # Pair Hessian G = c1*(I - t_hat t_hat' - n n') - dgn * n n'
        #               = c1*I - c1*Pt - (c1 + dgn)*Pn.
        c1 = mu * n0 / (vt_soft + vs)
        Gk = (
            mat33(
                c1, scalar(0.0), scalar(0.0),
                scalar(0.0), c1, scalar(0.0),
                scalar(0.0), scalar(0.0), c1,
            )
            - c1 * wp.outer(t_hat, t_hat)
            - (c1 + dgn) * wp.outer(n, n)
        )

        # Shift impulse and Hessian from the contact point C to B's COM
        # (CalcPatchQuantities + ShiftSecondOrderTensor).
        Gamma_t += wp.cross(p_BC, gamma)
        Gamma_f += gamma
        px = wp.skew(p_BC)
        pxG = px * Gk
        G_ww += -pxG * px
        G_wv += pxG
        G_vv += Gk

    patch_cost[env, p] = cost
    patch_Gamma_Bcm_W[env, p] = _spatial(Gamma_t, Gamma_f)
    # ShiftSpatialForce(Gamma_Bcm_W, p_AB): the same impulse about A's COM.
    patch_minus_Gamma_Acm_W[env, p] = _spatial(Gamma_t + wp.cross(p_AB, Gamma_f), Gamma_f)
    patch_G_ww[env, p] = G_ww
    patch_G_wv[env, p] = G_wv
    patch_G_vv[env, p] = G_vv


# -- Constraint Hessian (dense reference version) -----------------------


@wp.kernel(module="unique")
def accumulate_patch_hessian_dense(
    num_patches: int,
    dof_per_env: int,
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
    patch_G_ww: wp.array(dtype=mat33, ndim=2),
    patch_G_wv: wp.array(dtype=mat33, ndim=2),
    patch_G_vv: wp.array(dtype=mat33, ndim=2),
    hessian_c: wp.array(dtype=scalar, ndim=3),
):
    """Dense reference build of the contact Hessian.

        H_c = Σ_p X_pᵀ G_Bp X_p,   X_p[:,i] = J_B[:,i] - Phi(p_AB) J_A[:,i]

    with X_p the implicit patch Jacobian and Phi(p) the rigid shift that maps a
    spatial velocity about A's COM to one about B's: Phi(p)·V = [v + p×w; w].

    One thread per (env, dof i, dof j), so this is O(nv² P). It is the reference
    the tests check against; the solve builds the same H_c as the row
    contraction pack_patch_hessian_products + hessian_from_products.

    Args:
        patch_*:             patch topology / p_AB_W [m] / G_Bp blocks (see
                             `eval_patch_quantities` outputs)
        body_jac_local, ...: body Jacobian J_WB and layout

    Outputs:
        hessian_c[e,i,j]: contact contribution to the Hessian,
                          H_c = sum_p X_pᵀ G_Bp X_p (added to A by the solver).
                          Symmetric. Units d(impulse)/d(vel).
    """
    env, i, j = wp.tid()
    if i >= dof_per_env or j >= dof_per_env:
        return

    zero3 = vec3(scalar(0.0), scalar(0.0), scalar(0.0))
    h = scalar(0.0)
    for p in range(num_patches):
        if patch_pair_count_eff[env, p] == 0:
            continue

        lbB = patch_body_b_local[env, p]
        bB = env * bodies_per_env + lbB
        startB = body_local_dof_start[bB]
        colsB = body_cols[bB]
        strideB = body_col_stride[bB]
        srcB = body_src_row_start[bB]
        lbA = patch_body_a_local[env, p]
        bA = env * bodies_per_env + lbA  # only used when lbA >= 0
        startA = 0
        colsA = 0
        strideA = 0
        srcA = 0
        if lbA >= 0:
            startA = body_local_dof_start[bA]
            colsA = body_cols[bA]
            strideA = body_col_stride[bA]
            srcA = body_src_row_start[bA]

        in_B_i = i >= startB and i < startB + colsB
        in_A_i = lbA >= 0 and i >= startA and i < startA + colsA
        in_B_j = j >= startB and j < startB + colsB
        in_A_j = lbA >= 0 and j >= startA and j < startA + colsA
        if not ((in_B_i or in_A_i) and (in_B_j or in_A_j)):
            continue

        p_AB = patch_p_AB_W[env, p]

        # X[:,i] = J_B[:,i] - Phi(p_AB) J_A[:,i],
        # Phi(p) V = [v + p x w; w].
        xw_i = zero3
        xv_i = zero3
        if in_B_i:
            xw_i = jac_rows3(body_jac, srcB, strideB, JAC_ROW_ANG, i - startB)
            xv_i = jac_rows3(body_jac, srcB, strideB, JAC_ROW_LIN, i - startB)
        if in_A_i:
            aw = jac_rows3(body_jac, srcA, strideA, JAC_ROW_ANG, i - startA)
            av = jac_rows3(body_jac, srcA, strideA, JAC_ROW_LIN, i - startA)
            xw_i = xw_i - aw
            xv_i = xv_i - (av + wp.cross(aw, p_AB))

        xw_j = zero3
        xv_j = zero3
        if in_B_j:
            xw_j = jac_rows3(body_jac, srcB, strideB, JAC_ROW_ANG, j - startB)
            xv_j = jac_rows3(body_jac, srcB, strideB, JAC_ROW_LIN, j - startB)
        if in_A_j:
            aw = jac_rows3(body_jac, srcA, strideA, JAC_ROW_ANG, j - startA)
            av = jac_rows3(body_jac, srcA, strideA, JAC_ROW_LIN, j - startA)
            xw_j = xw_j - aw
            xv_j = xv_j - (av + wp.cross(aw, p_AB))

        # X_i' G_Bp X_j with G_Bp = [Gww, Gwv; Gwv', Gvv].
        Gww = patch_G_ww[env, p]
        Gwv = patch_G_wv[env, p]
        Gvv = patch_G_vv[env, p]
        top = Gww * xw_j + Gwv * xv_j
        bottom = wp.transpose(Gwv) * xw_j + Gvv * xv_j
        h += wp.dot(xw_i, top) + wp.dot(xv_i, bottom)

    hessian_c[env, i, j] = h


# -- Line search support -------------------------------------------------


@wp.kernel(module="unique")
def patch_relative_velocities(
    active: wp.array(dtype=int),
    num_patches: int,
    bodies_per_env: int,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    V_WB: wp.array(dtype=spatial),
    V_AbB_W: wp.array(dtype=spatial, ndim=2),
):
    """Per-patch relative spatial velocity of B w.r.t. A, shifted to B's COM.

    Called with the body velocities produced from the search direction w
    (i.e. U_WB = J·w), the output is the search-direction image U_AbB_W used by
    the line search; called with V_WB it is V_AbB_W.

    Args:
        V_WB:         per-body spatial velocity about the COM, in W [m/s; rad/s]
        patch_p_AB_W: position from A's COM to B's COM, in W                 [m]
        (topology args as above)

    Outputs:
        V_AbB_W[e,p]: spatial velocity of B relative to the A-shifted-to-B's-COM
                      frame, about that COM, in W; zeroed for inactive patches.
    """
    env, p = wp.tid()
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    if patch_pair_count_eff[env, p] == 0:
        # Left stale rather than zeroed: cost_along_line_contraction, the
        # only reader, skips these slots on the same test.
        return
    bB = env * bodies_per_env + patch_body_b_local[env, p]
    VB = V_WB[bB]
    w = _ang(VB)
    v = _lin(VB)
    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        VA = V_WB[env * bodies_per_env + lbA]
        wA = _ang(VA)
        vA = _lin(VA)
        p_AB = patch_p_AB_W[env, p]
        w = w - wA
        v = v - (vA + wp.cross(wA, p_AB))
    V_AbB_W[env, p] = _spatial(w, v)


# ---- march-compaction variants (active_map indirection) ----

@wp.kernel(module="unique")
def patch_relative_velocities_compact(
    active_map: wp.array(dtype=int),
    active_count: wp.array(dtype=int),
    active: wp.array(dtype=int),
    num_patches: int,
    bodies_per_env: int,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=vec3, ndim=2),
    V_WB: wp.array(dtype=spatial),
    V_AbB_W: wp.array(dtype=spatial, ndim=2),
):
    """Per-patch relative spatial velocity of B w.r.t. A, shifted to B's COM.

    Called with the body velocities produced from the search direction w
    (i.e. U_WB = J·w), the output is the search-direction image U_AbB_W used by
    the line search; called with V_WB it is V_AbB_W.

    Args:
        V_WB:         per-body spatial velocity about the COM, in W [m/s; rad/s]
        patch_p_AB_W: position from A's COM to B's COM, in W                 [m]
        (topology args as above)

    Outputs:
        V_AbB_W[e,p]: spatial velocity of B relative to the A-shifted-to-B's-COM
                      frame, about that COM, in W; zeroed for inactive patches.
    """
    raw, p = wp.tid()
    if raw >= active_count[0]:
        return
    env = active_map[raw]
    if p >= num_patches:
        return
    if active[env] == 0:
        return
    if patch_pair_count_eff[env, p] == 0:
        # Left stale rather than zeroed: cost_along_line_contraction, the
        # only reader, skips these slots on the same test.
        return
    bB = env * bodies_per_env + patch_body_b_local[env, p]
    VB = V_WB[bB]
    w = _ang(VB)
    v = _lin(VB)
    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        VA = V_WB[env * bodies_per_env + lbA]
        wA = _ang(VA)
        vA = _lin(VA)
        p_AB = patch_p_AB_W[env, p]
        w = w - wA
        v = v - (vA + wp.cross(wA, p_AB))
    V_AbB_W[env, p] = _spatial(w, v)

