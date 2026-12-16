# ICF: conventions, objective, and solve

The reference for the notation, frames and units used throughout `icf_warp/`,
followed by a statement of what the solver actually minimizes and how.

## 1. Notation, units, and frames

A variable name carries the full physical reference of the quantity it holds, so
a frame or units mismatch is visible at the call site. This section is the single
source of truth; the docstrings throughout `icf_warp/` assume it.

**The convention is Newton's own, unchanged.** Spatial vectors are ordered
`[linear(3); angular(3)]` and referenced at each body's **centre of mass**, with
world-frame axes — exactly what `newton.State.body_qd`, `body_f` and a FREE
joint's `joint_qd` carry. Nothing is converted at the step boundary, and there is
no ICF-internal state or control type; `SolverICF` reads and writes Newton's
arrays in place.

### Frames

| Symbol | Frame |
|---|---|
| `W` | The world (inertial) frame. All spatial contact quantities are expressed here — ICF does no per-contact frame rotation. |
| `B` | A body, referenced at its centre of mass `Bcm`. Generalized velocities map to body spatial velocities by `V_WB = J_WB · v`. Body *poses* (`body_q`, a free joint's `joint_q`) remain body-**origin** transforms, as Newton stores them. |
| `A`, `B` (in a patch) | The two bodies of a contact patch. **B is always dynamic**; **A may be anchored** (welded or world, signalled by `body_a_local = -1`). The ordering is fixed once, when the patch table is built. |
| `C` | A contact point, one per contact pair. `Ac`/`Bc` are the material points of A and B instantaneously coincident with C. |
| `Ab` | Body A's frame *shifted to B's COM* `Bcm`. The patch constraint velocity `V_AbB_W` is B's spatial velocity relative to this shifted frame. |

The contact normal `nhat_AB_W` is the unit normal pointing **from A into B**,
expressed in W. The normal velocity `vn = v_AcBc_W · nhat_AB_W` is **positive
when the bodies separate**.

### Naming

| Pattern | Meaning |
|---|---|
| `p_PQ_F` | Position vector from point `P` to point `Q`, in frame `F`. `p_BcmC_W`: body-B COM to contact point C, in W. `p_AB_W`: A's COM to B's COM, in W. |
| `V_WB` (≡ `V_WB_W`) | Spatial velocity of body B measured in W, expressed in W, about B's COM. A 6-vector ordered `[v(3); ω(3)]` — **linear first**, Newton's layout. |
| `V_AbB_W` | Spatial velocity of B relative to the shifted A frame `Ab`, in W: the patch constraint velocity, `= J_AbB · v`. |
| `v_AcBc_W` | Translational relative velocity of the contact points, `= v(Bc) − v(Ac)`, in W (a 3-vector). |
| `Gamma_Bcm_W` | Spatial impulse on body B about its COM, in W. A 6-vector `[f·δt(3); τ·δt(3)]`. |
| `minus_Gamma_Acm_W` | `Shift(Gamma_Bcm_W, p_AB_W)`, the term entering A's gradient and Hessian. The impulse actually applied to A about `Acm` is its negative. |
| `G_Bp` | The 6×6 second-order constraint tensor (per-patch contact Hessian) about `Bcm`, in W. Stored as three 3×3 blocks `G_ww`, `G_wv`, `G_vv` — the names identify the *angular* and *linear* blocks, not slot positions, so in the linear-first layout `G_vv` is the top-left one and the off-diagonal `G_wvᵀ` follows by symmetry. |
| `J_WB` | COM-referenced spatial-velocity Jacobian, 6×nv, mapping `v ↦ V_WB`. One per body. Equal, block for block, to `newton.eval_jacobian`'s. |
| `nhat_…` | A unit vector. |

A `_wp` suffix denotes a Warp device array; a `pair_`/`patch_` prefix denotes the
pooling level. Array axes are documented per symbol: `[env, patch]` indexes
environment `e` and patch slot `p`; a flat `[E·B]` body index is
`env·bodies_per_env + local_body`.

### Units (SI, always stated)

| Quantity | Units |
|---|---|
| time step `δt` | s |
| length, signed distance `φ₀`, position | m |
| translational velocity | m/s |
| angular velocity | rad/s |
| mass | kg |
| linear contact stiffness `k` | N/m |
| Hunt & Crossley dissipation `d` | s/m |
| friction coefficient `μ` | `[-]` |
| force (`fe0`, `fn0`) | N |
| impulse (`n0 = δt·fn0`) | N·s |
| spatial impulse `Gamma_Bcm_W` | `[N·s]` (linear 3) ⊕ `[N·m·s]` (angular 3) |
| friction regularization `Rt = σ·w` | 1/kg (`w` ≈ RMS Delassus ≈ inverse mass, which makes `μ·Rt·n0` a velocity) |
| limit regularization `R = ε·diag(A)⁻¹` | 1/kg (prismatic) or 1/(kg·m²) (revolute) |
| PD gain `K = δt·kp + kd` | N·s/m (prismatic) or N·m·s/rad (revolute) |
| PD bias `b`, effort limit `e` | N (prismatic) or N·m (revolute) |

Quantities whose units depend on joint type — the per-dof gain and limit terms —
are flagged with both cases at their definition.

### The one place the body origin still appears

Newton stores a FREE joint's *pose* as the body-origin transform while its
*velocity* is the COM twist, so integrating `q ← q + δt·v` needs one COM→origin
step. It lives in `_integrate_generalized_positions_semi_implicit`
(`icf_warp/integrate.py`), which advances the COM and then maps back through the
new rotation — the same two-step as upstream's `integrate_rigid_body`. That is
the only reference-point conversion left anywhere in the package; it is forced by
Newton's representation, not by ICF, and every other stage stays at the COM.

## 2. The objective

Each step solves, per environment and independently,

```
v_{n+1} = argmin_v  ℓ(v),    ℓ(v) = ½vᵀ A v - rᵀv + ℓc(v)
```

with `A = M + diag(armature)` the per-environment dynamics matrix (SPD) and `r = A v₀ + δt·τ` is the inverse dynamics residual. `ℓc` is convex, so `ℓ` is convex and the minimizer is
unique.

This produces
```
gradient  ∇ℓ = A v − r − impulse,    momentum cost = ½ vᵀA v − rᵀv
```

The residual `r = A v₀ + δt·τ` follows from inverse dynamics with no linear
solve. In the absence of constraints, `ℓ(v) = ½vᵀ A v - rᵀv` is quadratic, with
the solution `v_{n+1} = A⁻¹r` obtained by a single linear solve — which is what
one iteration of the Newton loop below already does, so nothing special-cases
it (§3).

### Patches, not contacts

Every contact pair between the same two bodies is grouped into one **patch**.
A patch carries no Jacobian: the constraint math references the two bodies'
6×nv COM-referenced Jacobians `J_WB` and per-pair scalars, all in the world
frame. Per-pair impulses and Hessians are shift-accumulated about body B's COM
into one 6-vector `Gamma_Bcm_W` and one 6×6 `G_Bp`.

Two consequences: the Jacobian is applied once per *patch* rather than once per
contact (not at all for a floating body, whose `J_WB` is the identity), and the
Hessian contraction works on `6P` rows instead of `3C`, with `P ≪ C` whenever
contacts form manifolds.

### Contact law

The normal direction uses a lagged, compliant Hunt & Crossley model:

```
γ_n(vn) = δt · (fe0 − δt·k·vn)₊ · (1 − d·vn)₊
```

with `fe0 = −k·φ₀` the signed elastic force from the current configuration.
`fe0` stays signed — a contact reported inside the collision margin while still
separated has `fe0 < 0` and acts only if the gap closes within the step.

Friction is the regularized cone: tangential speeds below the stiction scale
`max(vs, μ·Rt·n0)` are treated as sticking, via a soft-norm regularization and a
Stribeck interpolation between the static and dynamic coefficients. Newton
carries a single per-shape coefficient, so that one is the *static* `mu` (as
Isaac Lab treats it) and the dynamic one is `contact_mu_dynamic_ratio` times
it — globally, since there is no second per-shape field to read. At the default
ratio of 1 the interpolation is a no-op and friction is plain Coulomb. It runs
on the *lagged* tangential speed, so `mu` is a constant within a step and the
objective stays convex; the transition is centred at `10*vs`. Both the normal
law and the friction cone are compliant, so bodies rest slightly penetrated —
`load / k` per contact at the global stiffness.

Per-DOF PD-actuation gains, joint limits and joint *velocity* limits enter `ℓc`
as diagonal terms; see `build_dof_constraints` in `icf_warp/kernels_dof.py`.

### Velocity limits

A velocity limit `|v| ≤ vmax` is the *same* pair of half-spaces the position
limit uses — `v ≥ vhat_l` and `vc = −v ≥ vhat_u` — with the constant
`vhat_l = vhat_u = −vmax`. There is no bias denominator, because there is no
position error to drive out, and no coordinate is read: `dt` and β's
`dt(1+β)` do not enter it, only the shared regularization `R = ε·diag(A)⁻¹`.
So the two limits share one clique, `dof_constraint_terms` needs no third
branch, and the line search does no extra work.

Where a dof carries both kinds, each side takes the **larger** vhat.
`vhat_l` and `−vmax` are both lower bounds on the same scalar, so their max is
exactly the intersection of the two half-spaces — one near-rigid penalty on the
binding bound rather than two stacked ones. Far from a stop the velocity bound
wins; on the stop the position bound takes the side back.

Newton spells "no velocity limit" **differently** from a position limit:
`JointDofConfig.velocity_limit` defaults to `1e6`, not to `±MAXVAL`, and the
USD importer maps an authored `inf` back onto that default. That is why
`model_types.VELOCITY_LIMIT_SENTINEL` exists separately from `LIMIT_SENTINEL` —
reusing the position sentinel would arm a limit on every unlimited dof in the
model. `vmax == 0` is authored and enforceable (it locks the dof); a *negative*
`vmax` has an empty feasible set and is refused.

No upstream Newton solver except kamino consumes `joint_velocity_limit`, so
there is no cross-solver baseline for it, and none of the bundled example assets
author one — every one sits at the 1e6 default, where the gate stays off and
nothing is launched.

### Which joints carry an enforceable limit

A diagonal limit term is exact for a dof exactly when that dof is the *rate of
its own scalar coordinate*, so the limit `q ∈ [ql, qu]` becomes the one-dof
velocity condition `vhat = (ql − q0)/(dt(1+β))`. That holds for PRISMATIC,
REVOLUTE, and **every axis of a D6** — including 2- and 3-axis angular sets,
because Newton's `transform_{2d,3d}_rotational_axes` return the axes for which
`ω = Σᵢ axisᵢ(q)·q̇ᵢ`. `model_maps.dof_index_maps` gates on that property
(`coord_count == axis_count`) rather than on a joint-type list.

It does not hold for the multi-coordinate joints, and there ICF refuses the
model rather than dropping the limit:

| joint | why a diagonal term cannot express its limit |
|---|---|
| BALL | the coordinate is a quaternion and `joint_qd` is ω, so a per-axis limit needs an Euler decomposition; its Hessian block would be a dense 3×3 |
| DISTANCE | the limit is on `‖p‖` between the anchors — one scalar spanning three linear dofs, so a rank-1 3×3 block |
| FREE | carries limit fields that have never had a meaning |

The same three refuse an authored **velocity** limit, and FREE has a reason of
its own on top: Newton documents a FREE joint's `joint_qd` in the *joint parent*
frame, while ICF's generalized velocity for a floating base is the COM twist in
*world* axes, so bounding component `i` would constrain a different direction
than the one written.

`icf_warp/model_support.py` raises `NotImplementedError` at construction for
each of these, and for kinematic loop closures, which minimal coordinates cannot
represent at all. Newton spells "unlimited" as `±MAXVAL = ±1e10` rather than
`±inf`, so `isfinite` cannot detect an unlimited dof; `model_types.LIMIT_SENTINEL`
is the threshold every caller tests against. A DISTANCE joint is the exception
that needs a second rule — `add_joint_distance` documents "no limit if negative",
so its default `(-1.0, 1.0)` is a real 1 m ceiling.

A position target on a FREE, BALL or DISTANCE dof is *not* refused. Those dofs
have no scalar coordinate, so `build_dof_constraints` gates the gain off — but
SolverMuJoCo drops it too (no actuator is emitted for `mjJNT_FREE`), and real
models set it as authoring noise: `robot_h1` and `robot_anymal_d` both write
`target_ke` onto their floating base with a blanket loop over every dof.

## 3. The Newton loop

`IcfContactSolve.solve` runs Newton with an exact line search, entirely inside a
CUDA graph: the Newton loop under `wp.capture_while(active_count)`, with every
kernel masked by per-env active flags, so converged environments drop out
without changing a launch dimension. The line search needs no conditional — it
is one cooperative-tile launch (`ls_solve_tiled`) in which each environment's
block runs its own root find to completion and then exits.

Every environment goes through this loop; there is no special case for one
without constraints. There, `ℓc ≡ 0` leaves the plain quadratic, so the first
Newton direction `−H⁻¹g = A⁻¹r − v` is the exact step to the minimizer, the
line search accepts `α_max = 1` without root-finding, and the environment
converges in one iteration having done exactly the work of a direct linear
solve — by the same Cholesky, on the same matrix.

**Newton direction.** `H = A + Σ_p X_pᵀ G_Bp X_p + diag(dof)`, with
`X_p = J_B − Φ(p_AB) J_A` the implicit patch Jacobian (`Φ(p)·V = [v + p×ω; ω]`,
the rigid shift from A's COM to B's), is the row contraction of `X_p` against
`G_Bp X_p`. `make_tiled_hessian_assembly` gives each environment a block, stages
those two operands in shared memory a few patches at a time and contracts them
with `wp.tile_matmul`, so neither is ever written to global memory; environments
too wide for that tile fall back to `pack_patch_hessian_products` then
`hessian_from_products`, which do materialize them. Either way the result is
factored by the batched blocked Cholesky. The factorization sees the
symmetrically Jacobi-rescaled `S H S`, `S = diag(1/√H_ii)`, which is an exact
change of variables and is what lets an f32 Cholesky survive a diagonal spanning
many orders of magnitude. If a factorization still comes back unusable the
unpack substitutes the preconditioned steepest-descent direction `−diag(H)⁻¹g`,
so the solve degrades in convergence rate rather than emitting NaN.

**Convergence.** One threshold `scaled_tol = ε·max(1, ‖D·r‖)` with
`D = diag(A)^(-1/2)`, and three residuals against it:

```
gradient:   ‖D g‖                <= scaled_tol
cost:       √(2(ℓ_{k−1} − ℓ_k))  <= scaled_tol
step size:  ‖D⁻¹Δv‖              <= scaled_tol
```

All three are D-weighted gradient norms in the same units, which is why one `ε`
serves them all. The cost criterion tests the *square root* of the decrease
because an exact-line-search Newton step drops the cost by about `½gᵀH⁻¹g`, so
`√(2Δℓ)` is a norm rather than an energy; comparing `Δℓ` itself would be a unit
mismatch and a far looser test.

**Exact line search.** Finds the root of the directional derivative, not an
Armijo point: `α_max` is accepted early while `dℓ/dα(α_max) ≤ 0`, otherwise a
cubic-Hermite initial guess seeds a per-env Newton-with-bisection on
`f(α) = ℓ'(α)/(−ℓ'(0))`. Each iterate costs O(bodies + pairs): body velocities
advance as `V(α) = V_WB + α·U_WB` with `U_WB = J·Δv` precomputed once, the patch
quantities are re-evaluated, and the momentum part of `ℓ'(α)` is the exact affine
`b + a·α` from two scalars per env (`a = ΔvᵀAΔv`, `b = (A v − r)ᵀΔv`).

The whole search for one environment runs in one block: its threads stride over
the environment's pairs and dofs, reduce the three trial scalars across the
block, and step the bracket, which stays in registers. Driven as separate
launches under a conditional instead, the loop ran until the *slowest*
environment finished and every trip launched over all of them — at 512 worlds
only 3.3% of environments were still bracketing on the first trip, and the loop
paid 18.6x the iterations it needed.

## 4. Single precision

Every buffer and kernel is f32 — free motion, patch building, constraint math,
the Newton loop, the linear solve and position integration. There are no
precision options and no cast boundaries.

Two consequences that can look like bugs:

- The D-scaled gradient floors near f32 epsilon relative to the problem scale,
  so on stiff problems the loop terminates on the cost or step-size criterion
  rather than the gradient one. `converged` is still 1 and the velocity is good
  to ~1e-6 relative. `newton_tolerance` defaults to `1e-5` for this reason;
  asking for less only costs iterations.
- Reductions are order-nondeterministic, and at f32 that noise (~1e-7 per step)
  is large enough to show up when comparing two variants over many frames. Test
  bounds on such comparisons are set from measured divergence, not round-off.
