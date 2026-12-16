"""ICF contact-patch construction.

Every contact pair between the same two bodies — a 4-point box-on-plane
manifold, a hydroelastic surface — is grouped into one *patch*. A patch stores
no Jacobian of its own: its constraint math indexes the two bodies' 6 x nv
COM-referenced Jacobian blocks directly out of free motion's packed `J`, and
carries only small per-patch and per-pair scalars and vectors, all in the world
frame. Per-pair impulses and Hessians are shift-accumulated about body B's
origin.

GPU data layout (E envs, P patch slots/env, C pair capacity/env):
  - A *static* patch table is built at construction from the collision-eligible
    body pairs of one environment (envs are replicas); `body_pair_to_patch`
    maps an ordered local body pair to its slot. P sizes every patch buffer, so
    the table must honour the model's collision filtering.
  - Each step, the reported contacts are grouped in two passes: count pairs per
    patch, then prefix-sum the patch segments and scatter pair data into
    contiguous per-patch segments of flat [E, C] arrays. Each patch then reads
    its pairs as one coherent run.

Frames, units and the spatial-vector ordering follow `docs/icf.md`.
"""

# NOTE: no `from __future__ import annotations` -- kernel factories
# annotate parameters with closure-captured Warp types (e.g. `cpoint`), and
# Warp must evaluate those annotations in the factory's scope, not as
# strings in module scope.
from dataclasses import dataclass
from functools import cache

import newton
import numpy as np
import warp as wp

from icf_warp.contact_material import (
    _contact_env_from_shapes,
    _contact_mu_pair,
    _infer_contact_mu_fallback,
    _resolve_contact_shape_mu,
)
from icf_warp.copy_kernels import zero_many
from icf_warp.dynamics_matrix import (
    _assemble_dynamics_matrix_blocks,
    _assemble_dynamics_matrix_multi_env,
)
from icf_warp.free_motion import FreeMotion
from icf_warp.model_maps import Layout, body_dof_maps
from icf_warp.model_types import (
    shape_collision_filter_pairs,
)
from icf_warp.params import IcfParams
from icf_warp.spatial import _ang, _lin

wp.config.enable_backward = False

_COLLIDE_SHAPES_FLAG = int(newton.ShapeFlags.COLLIDE_SHAPES)


def _normalize_filter_pairs(source) -> set[tuple[int, int]]:
    """Excluded shape pairs as a symmetric set, from any form Newton offers.

    Newton hands these over as an (N, 2) array from
    `shape_collision_filter_pairs_array()`, or as a set-like of index tuples
    from the deprecated attribute; a hand-built model may carry a list or a
    `wp.array`. All four normalize to the same symmetric set of int pairs so
    the membership test below is a plain `in`.
    """
    if source is None:
        return set()
    if isinstance(source, wp.array):
        source = source.numpy()
    if isinstance(source, np.ndarray):
        rows = source.reshape(-1, 2) if source.size else np.empty((0, 2), dtype=np.int64)
    else:
        rows = [tuple(p) for p in source]
        if not rows:
            return set()
    out: set[tuple[int, int]] = set()
    for a, b in rows:
        ia, ib = int(a), int(b)
        out.add((ia, ib))
        out.add((ib, ia))
    return out


@wp.kernel
def _icf_mark_active_pairs(
    active_count: int,
    rigid_contact_count: wp.array(dtype=int),
    bodies_per_env: int,
    table_dim: int,
    shape_body: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    rigid_contact_shape1: wp.array(dtype=int),
    body_pair_to_patch: wp.array(dtype=int),
    pairid_active: wp.array(dtype=int, ndim=2),
):
    # Pass 0a: flag which candidate body-pairs (pair-ids) have at least one
    # contact this step, per env. One thread per contact slot.
    tid = wp.tid()
    if tid >= active_count:
        return
    live_count = rigid_contact_count[0]
    live_count = min(live_count, active_count)
    if tid >= live_count:
        return

    sh0 = rigid_contact_shape0[tid]
    sh1 = rigid_contact_shape1[tid]
    env = _contact_env_from_shapes(bodies_per_env, shape_body, sh0, sh1)
    if env < 0:
        return

    b0 = -1
    b1 = -1
    if sh0 >= 0:
        b0 = shape_body[sh0]
    if sh1 >= 0:
        b1 = shape_body[sh1]
    lb0 = -1
    lb1 = -1
    if b0 >= 0:
        lb0 = b0 - env * bodies_per_env
    if b1 >= 0:
        lb1 = b1 - env * bodies_per_env

    pairid = body_pair_to_patch[(lb0 + 1) * table_dim + (lb1 + 1)]
    if pairid < 0:
        return
    pairid_active[env, pairid] = 1  # idempotent


@wp.kernel
def _mark_active_patch_bodies(
    bodies_per_env: int,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_active: wp.array(dtype=int),
):
    # Mark bodies referenced by an active patch (count_eff>0). This is the mask
    # that gates every per-body Jacobian pass (assembly and the spatial-velocity
    # kernels), so it must be built before the Jacobian is assembled and it must
    # cover every body those passes' consumers read. One thread per (env, patch
    # slot); idempotent stores of 1. `body_active` must be zeroed beforehand.
    env, p = wp.tid()
    if patch_pair_count_eff[env, p] == 0:
        return
    body_active[env * bodies_per_env + patch_body_b_local[env, p]] = 1
    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        body_active[env * bodies_per_env + lbA] = 1


@wp.kernel
def _icf_assign_patch_slots(
    num_pairs: int,
    num_patches: int,
    pairid_active: wp.array(dtype=int, ndim=2),
    pair_body_b_local: wp.array(dtype=int),
    pair_body_a_local: wp.array(dtype=int),
    pairid_to_slot: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    env_active_patch_count: wp.array(dtype=int),
):
    # Pass 0b: deterministically compact active pair-ids into patch slots
    # [0, num_patches) by ascending pair-id (reproducible, capture-safe), and
    # copy each active pair's static body roles into its assigned slot.
    # Overflow beyond num_patches is dropped — impossible when
    # num_patches == max_rigid_contact (active pairs <= active contacts <= cap).
    # One thread per env.
    env = wp.tid()
    count = int(0)
    for pairid in range(num_pairs):
        if pairid_active[env, pairid] != 0 and count < num_patches:
            pairid_to_slot[env, pairid] = count
            patch_body_b_local[env, count] = pair_body_b_local[pairid]
            patch_body_a_local[env, count] = pair_body_a_local[pairid]
            count += 1
    env_active_patch_count[env] = count


@wp.kernel
def _icf_count_pairs_per_patch(
    active_count: int,
    rigid_contact_count: wp.array(dtype=int),
    bodies_per_env: int,
    table_dim: int,
    shape_body: wp.array(dtype=int),
    rigid_contact_shape0: wp.array(dtype=int),
    rigid_contact_shape1: wp.array(dtype=int),
    body_pair_to_patch: wp.array(dtype=int),
    pairid_to_slot: wp.array(dtype=int, ndim=2),
    patch_pair_count: wp.array(dtype=int, ndim=2),
):
    # Pass 1 of patch grouping: count incoming contacts per (env, patch slot).
    tid = wp.tid()
    if tid >= active_count:
        return
    live_count = rigid_contact_count[0]
    live_count = min(live_count, active_count)
    if tid >= live_count:
        return

    sh0 = rigid_contact_shape0[tid]
    sh1 = rigid_contact_shape1[tid]
    env = _contact_env_from_shapes(bodies_per_env, shape_body, sh0, sh1)
    if env < 0:
        return

    b0 = -1
    b1 = -1
    if sh0 >= 0:
        b0 = shape_body[sh0]
    if sh1 >= 0:
        b1 = shape_body[sh1]
    lb0 = -1
    lb1 = -1
    if b0 >= 0:
        lb0 = b0 - env * bodies_per_env
    if b1 >= 0:
        lb1 = b1 - env * bodies_per_env

    pairid = body_pair_to_patch[(lb0 + 1) * table_dim + (lb1 + 1)]
    if pairid < 0:
        return
    patch = pairid_to_slot[env, pairid]
    if patch < 0:
        return  # pair active but overflowed the slot budget; contacts dropped.
    wp.atomic_add(patch_pair_count, env, patch, 1)


@wp.kernel
def _icf_compute_patch_segments(
    num_patches: int,
    pair_capacity: int,
    scannable_contacts: int,
    rigid_contact_count: wp.array(dtype=int),
    patch_pair_count: wp.array(dtype=int, ndim=2),
    patch_pair_start: wp.array(dtype=int, ndim=2),
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    env_pair_total: wp.array(dtype=int),
):
    # Pass 2a: per-env exclusive prefix sum over patches -> contiguous pair
    # segments. Counts past the pair capacity are clamped: pass-2b scatter
    # drops writes at slot >= capacity, so the clamped count is what every
    # downstream kernel must use.
    #
    # This is also where the contact budget is checked, because it is the one
    # kernel that sees both totals: `rigid_contact_count[0]` is what Newton
    # generated across all worlds (it keeps counting past its own buffer
    # precisely so the overflow stays visible), and `run` below is this world's
    # uncapped total. Both warnings are on-device for the same reason the
    # Newton-iteration one is: reading either count on the host would break
    # CUDA graph capture.
    env = wp.tid()

    # Global: more contacts than can be scanned. `scannable_contacts` is the
    # smaller of our own budget (max_rigid_contact * worlds) and the length of
    # Newton's contact arrays, so the excess is either past what the patch pools
    # can absorb or past what Newton actually wrote -- dropped either way.
    if env == 0:
        live = rigid_contact_count[0]
        if live > scannable_contacts:
            wp.printf(
                "[WARNING] ICF: Newton generated %d rigid contacts, over the "
                "scannable budget of %d (the smaller of max_rigid_contact * worlds "
                "and the CollisionPipeline's rigid_contact_max); dropping the excess\n",
                live,
                scannable_contacts,
            )

    run = int(0)
    for p in range(num_patches):
        c = patch_pair_count[env, p]
        patch_pair_start[env, p] = run
        avail = pair_capacity - run
        avail = max(avail, 0)
        eff = c
        eff = min(eff, avail)
        patch_pair_count_eff[env, p] = eff
        run += c
    total = run
    total = min(total, pair_capacity)
    env_pair_total[env] = total

    # Per-world: `max_rigid_contact` is a per-world budget, so one dense world
    # overflows it while the global count above stays well under capacity.
    if run > pair_capacity:
        wp.printf(
            "[WARNING] ICF: env %d has %d rigid contacts, over max_rigid_contact "
            "(%d); dropping the excess\n",
            env,
            run,
            pair_capacity,
        )


@cache
def _make_icf_scatter_pairs_kernel():
    """Pass 2b: scatter contact data into per-patch pair segments.

    Each contact writes ~12 scalars, no Jacobian:
      - contact point: the midpoint of the two witness points,
      - phi0: signed distance, negative in contact,
      - fe0 = -k phi0: the signed elastic normal force,
      - the normal, oriented from A into B for this patch's fixed B/A roles.
    """
    cpoint = wp.vec3
    cscalar = wp.float32

    @wp.kernel(module="unique")
    def scatter_pairs(
        active_count: int,
        rigid_contact_count: wp.array(dtype=int),
        bodies_per_env: int,
        table_dim: int,
        pair_capacity: int,
        shape_body: wp.array(dtype=int),
        body_pair_to_patch: wp.array(dtype=int),
        pairid_to_slot: wp.array(dtype=int, ndim=2),
        pair_body_b_local: wp.array(dtype=int),
        rigid_contact_shape0: wp.array(dtype=int),
        rigid_contact_shape1: wp.array(dtype=int),
        rigid_contact_point0: wp.array(dtype=cpoint),
        rigid_contact_point1: wp.array(dtype=cpoint),
        rigid_contact_normal: wp.array(dtype=cpoint),
        rigid_contact_margin0: wp.array(dtype=cscalar),
        rigid_contact_margin1: wp.array(dtype=cscalar),
        rigid_contact_stiffness: wp.array(dtype=wp.float32),
        body_q: wp.array(dtype=wp.transform),
        body_com: wp.array(dtype=wp.vec3),
        patch_pair_start: wp.array(dtype=int, ndim=2),
        patch_fill: wp.array(dtype=int, ndim=2),
        shape_material_mu: wp.array(dtype=wp.float32),
        fallback_mu: float,
        contact_stiffness: wp.float32,
        max_hydroelastic_stiffness: wp.float32,
        contact_hc_dissipation: wp.float32,
        pair_patch: wp.array(dtype=int, ndim=2),
        pair_p_BcmC_W: wp.array(dtype=wp.vec3, ndim=2),
        pair_nhat_AB_W: wp.array(dtype=wp.vec3, ndim=2),
        pair_stiffness: wp.array(dtype=wp.float32, ndim=2),
        pair_fe0: wp.array(dtype=wp.float32, ndim=2),
        pair_dissipation: wp.array(dtype=wp.float32, ndim=2),
        pair_mu: wp.array(dtype=wp.float32, ndim=2),
        pair_phi0: wp.array(dtype=wp.float32, ndim=2),
        pair_source_contact: wp.array(dtype=int, ndim=2),
    ):
        tid = wp.tid()
        if tid >= active_count:
            return
        live_count = rigid_contact_count[0]
        live_count = min(live_count, active_count)
        if tid >= live_count:
            return

        sh0 = rigid_contact_shape0[tid]
        sh1 = rigid_contact_shape1[tid]
        env = _contact_env_from_shapes(bodies_per_env, shape_body, sh0, sh1)
        if env < 0:
            return

        b0 = -1
        b1 = -1
        if sh0 >= 0:
            b0 = shape_body[sh0]
        if sh1 >= 0:
            b1 = shape_body[sh1]
        lb0 = -1
        lb1 = -1
        if b0 >= 0:
            lb0 = b0 - env * bodies_per_env
        if b1 >= 0:
            lb1 = b1 - env * bodies_per_env

        pairid = body_pair_to_patch[(lb0 + 1) * table_dim + (lb1 + 1)]
        if pairid < 0:
            return
        patch = pairid_to_slot[env, pairid]
        if patch < 0:
            return  # pair active but overflowed the slot budget; contact dropped.
        k = wp.atomic_add(patch_fill, env, patch, 1)
        slot = patch_pair_start[env, patch] + k
        if slot >= pair_capacity:
            return  # Truncated; patch_pair_count_eff already accounts for it.

        # World-frame witness points (contact inputs are body-local).
        p0in = rigid_contact_point0[tid]
        p1in = rigid_contact_point1[tid]
        x0 = wp.vec3(wp.float32(p0in[0]), wp.float32(p0in[1]), wp.float32(p0in[2]))
        x1 = wp.vec3(wp.float32(p1in[0]), wp.float32(p1in[1]), wp.float32(p1in[2]))
        if b0 >= 0:
            x0 = wp.transform_point(body_q[b0], x0)
        if b1 >= 0:
            x1 = wp.transform_point(body_q[b1], x1)

        nin = rigid_contact_normal[tid]
        n = wp.normalize(
            wp.vec3(wp.float32(nin[0]), wp.float32(nin[1]), wp.float32(nin[2]))
        )

        # Contact point: the witness midpoint. (The general form weights the
        # two witnesses by their shapes' stiffnesses; one global stiffness
        # makes both weights 1/2.)
        pC = wp.float32(0.5) * (x0 + x1)

        phi0 = (
            wp.dot(x1 - x0, n)
            - wp.float32(rigid_contact_margin0[tid])
            - wp.float32(rigid_contact_margin1[tid])
        )
        k_comb = contact_stiffness
        # Hydroelastic: Newton writes a SECANT stiffness area*p/(2*depth), but
        # the compliant model needs the TANGENT k = area*dp/ddepth. For the
        # linear law p = g*depth the tangent is exactly twice the secant, and
        # then fe0 = k*depth = area*p is the full standing force rather than
        # half of it. (Exact when one body is rigid.)
        #
        # k scales with patch area and modulus, so a large patch on a stiff
        # material can dwarf the global stiffness and wreck the Newton system's
        # conditioning; params.max_hydroelastic_stiffness caps it.
        kc = wp.float32(rigid_contact_stiffness[tid])
        if kc > wp.float32(0.0):
            k_comb = min(wp.float32(2.0) * kc, max_hydroelastic_stiffness)

        # Signed elastic normal force fe0 = k * phi_icf, with phi_icf = -phi0
        # the penetration (>0 in contact, <0 when the surfaces are separated).
        # It stays signed: the HC model clamps the elastic *impulse* as
        # (fe0 - dt*k*vn)_+, and _icf_finalize_pairs separately clamps the
        # friction normal force to (fe0)_+ * (1 - d*vn0)_+. Clamping fe0 here
        # would apply spurious repulsion to contacts that Newton reports inside
        # its margin band while they are still approaching.
        fe0 = -k_comb * phi0

        d = contact_hc_dissipation

        mu = _contact_mu_pair(shape_material_mu, sh0, sh1, fallback_mu)

        # Fixed patch roles: the collision normal points from body0 into
        # body1 (phi0 = dot(x1 - x0, n)); ICF needs it from A into B.
        # Role is a property of the body-pair, so read it by pair-id.
        bB_local = pair_body_b_local[pairid]
        n_AB = n
        if lb0 == bB_local:
            n_AB = -n
        bB = env * bodies_per_env + bB_local
        p_WBcm = wp.transform_point(body_q[bB], body_com[bB])

        pair_patch[env, slot] = patch
        pair_source_contact[env, slot] = tid  # original Newton contact index
        pair_p_BcmC_W[env, slot] = pC - p_WBcm
        pair_nhat_AB_W[env, slot] = n_AB
        pair_stiffness[env, slot] = k_comb
        pair_fe0[env, slot] = fe0
        pair_dissipation[env, slot] = d
        pair_mu[env, slot] = mu
        pair_phi0[env, slot] = phi0

    return scatter_pairs


@wp.kernel
def _icf_finalize_patches(
    num_patches: int,
    bodies_per_env: int,
    sigma: wp.float32,
    patch_pair_count_eff: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_mass: wp.array(dtype=wp.float32),
    patch_p_AB_W: wp.array(dtype=wp.vec3, ndim=2),
    patch_Rt: wp.array(dtype=wp.float32, ndim=2),
):
    # Per-patch COM-to-COM relative position p_AB_W and the friction
    # regularization
    # Rt = sigma * w, with w the RMS norm of a spherical-body approximation of
    # the patch's Delassus operator (an inverse mass, so Rt scales with the
    # contact's effective inertia rather than being fixed in absolute units).
    env, p = wp.tid()
    if p >= num_patches:
        return
    if patch_pair_count_eff[env, p] == 0:
        return

    bB = env * bodies_per_env + patch_body_b_local[env, p]
    p_WBcm = wp.transform_point(body_q[bB], body_com[bB])

    mB = body_mass[bB]
    mB = max(mB, wp.float32(1.0e-12))
    w = wp.float32(2.65) / mB

    p_AB = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        p_WAcm = wp.transform_point(body_q[bA], body_com[bA])
        p_AB = p_WBcm - p_WAcm
        mA = body_mass[bA]
        mA = max(mA, wp.float32(1.0e-12))
        w += wp.float32(2.65) / mA

    patch_p_AB_W[env, p] = p_AB
    patch_Rt[env, p] = sigma * w


@wp.kernel
def _icf_finalize_pairs(
    bodies_per_env: int,
    stiction_tolerance: wp.float32,
    env_pair_total: wp.array(dtype=int),
    pair_patch: wp.array(dtype=int, ndim=2),
    patch_body_b_local: wp.array(dtype=int, ndim=2),
    patch_body_a_local: wp.array(dtype=int, ndim=2),
    patch_p_AB_W: wp.array(dtype=wp.vec3, ndim=2),
    V_WB0: wp.array(dtype=wp.spatial_vector),
    pair_p_BcmC_W: wp.array(dtype=wp.vec3, ndim=2),
    pair_nhat_AB_W: wp.array(dtype=wp.vec3, ndim=2),
    pair_fe0: wp.array(dtype=wp.float32, ndim=2),
    pair_dissipation: wp.array(dtype=wp.float32, ndim=2),
    pair_mu: wp.array(dtype=wp.float32, ndim=2),
    mu_dynamic_ratio: wp.float32,
    pair_fn0: wp.array(dtype=wp.float32, ndim=2),
    pair_mu_net: wp.array(dtype=wp.float32, ndim=2),
):
    # Lagged per-pair quantities, from the *previous-step* body velocities
    # V_WB0:
    #   fn0    = (fe0)_+ (1 - d vn0)_+     the normal force friction sees   [N]
    #   mu_net = Stribeck interpolation between static and dynamic friction,
    #            the former being the model's own `mu` and the latter
    #            `params.contact_mu_dynamic_ratio` times it (Newton carries no
    #            second per-shape coefficient). Both collapse to `mu` at the
    #            default ratio of 1.
    env, slot = wp.tid()
    if slot >= env_pair_total[env]:
        return

    p = pair_patch[env, slot]
    bB = env * bodies_per_env + patch_body_b_local[env, p]
    p_BC = pair_p_BcmC_W[env, slot]

    VB = V_WB0[bB]
    w_WB = _ang(VB)
    v_WB = _lin(VB)
    v_AcBc = v_WB + wp.cross(w_WB, p_BC)

    lbA = patch_body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        VA = V_WB0[bA]
        w_WA = _ang(VA)
        v_WA = _lin(VA)
        p_AC = patch_p_AB_W[env, p] + p_BC
        v_AcBc = v_AcBc - (v_WA + wp.cross(w_WA, p_AC))

    n = pair_nhat_AB_W[env, slot]
    d = pair_dissipation[env, slot]
    vn0 = wp.dot(v_AcBc, n)

    damping = wp.float32(1.0) - d * vn0
    damping = max(damping, wp.float32(0.0))
    fe0 = pair_fe0[env, slot]
    fe0 = max(fe0, wp.float32(0.0))
    pair_fn0[env, slot] = fe0 * damping

    vt_vec = v_AcBc - vn0 * n
    vt0 = wp.length(vt_vec)
    s = vt0 / stiction_tolerance
    mu_s = pair_mu[env, slot]
    mu_d = mu_dynamic_ratio * mu_s

    # sigmoid(x) = x / sqrt(1 + x^2); transition centered at s = 10.
    x = s - wp.float32(10.0)
    sig = x / wp.sqrt(wp.float32(1.0) + x * x)
    x10 = wp.float32(10.0)
    sig10 = x10 / wp.sqrt(wp.float32(1.0) + x10 * x10)
    pair_mu_net[env, slot] = (mu_s - mu_d) * wp.float32(0.5) * (
        wp.float32(1.0) - sig / sig10
    ) + mu_d


@dataclass(frozen=True)
class IcfPatchResult:
    """Views into buffers owned by `IcfContactPatches`.

    There is no per-contact Jacobian anywhere: constraints reference
    `body_jacobian` only.
    """

    # See docs/icf.md for frames (W world, A/B patch bodies with B
    # dynamic, contact point C) and the SI units table. E = num envs,
    # P = patch slots/env, C = pair capacity/env, B = bodies/env, N = dof/env.
    # All float arrays are f32.

    num_patches: int  # Active patch-slot count P (same for every env).

    # --- Per-(env, patch) data, shape [E, P] ---
    # Each patch groups all contact pairs between one ordered body pair (A, B).
    patch_pair_start: wp.array  # int [E,P]: index in the [E,C] pair arrays of
    #   this patch's first pair (its segment is [start, start+count_eff)).
    patch_pair_count_eff: wp.array  # int [E,P]: # active pairs in the patch
    #   after capacity clamping (0 => patch inactive this step).            [-]
    patch_p_AB_W: wp.array  # vec3 [E,P]: position from body A's COM to body
    #   B's COM, expressed in W.                                            [m]
    patch_Rt: wp.array  # f32 [E,P]: SAP friction regularization Rt = sigma*w,
    #   w the RMS spherical-Delassus inverse-mass estimate.              [1/kg]

    # --- Per-(env, pair-slot) data, shape [E, C], segmented by patch ---
    pair_patch: wp.array  # int [E,C]: owning patch index of each filled slot
    #   (-1 if the slot is unused).
    pair_p_BcmC_W: wp.array  # vec3 [E,C]: position from body B's COM to the
    #   contact point C, expressed in W.                                    [m]
    pair_nhat_AB_W: wp.array  # vec3 [E,C]: unit contact normal, from A into B,
    #   expressed in W (vn = v_AcBc_W·nhat is +ve when separating).         [-]
    pair_stiffness: wp.array  # f32 [E,C]: combined linear contact stiffness k.
    #                                                                     [N/m]
    pair_fe0: wp.array  # f32 [E,C]: previous-step elastic normal force,
    #   fe0 = k·max(0, -phi0).                                              [N]
    pair_fn0: wp.array  # f32 [E,C]: previous-step normal force incl. damping,
    #   fn0 = (fe0)_+ (1 - d·vn0)_+; the lagged impulse is n0 = dt·fn0.     [N]
    pair_dissipation: wp.array  # f32 [E,C]: Hunt & Crossley dissipation d. [s/m]
    pair_mu: wp.array  # f32 [E,C]: combined *static* Coulomb friction
    #   coefficient, as authored on the shapes. The constraint kernels read
    #   `pair_mu_net`, not this.                                            [-]
    pair_mu_net: wp.array  # f32 [E,C]: Streibeck-interpolated friction
    #   coefficient at the previous-step slip speed (convex-lagged).        [-]
    pair_phi0: wp.array  # f32 [E,C]: previous-step signed distance phi0 (<0 in
    #   penetration).                                                       [m]

    # --- Per-env data, shape [E] ---
    env_pair_total: wp.array  # int [E]: total active contact pairs in the env
    #   across all patches (== sum of patch_pair_count_eff).                [-]
    env_active_patch_count: wp.array  # int [E]: number of active patch slots
    #   (compacted into contiguous slots [0, count); lets the Hessian contract
    #   only the nonzero rows [0, 6*count)).                                 [-]

    # --- Per-(env, slot) patch topology (body-pairs are compacted into slots
    #     each step, so a slot's bodies vary by env/step) ---
    patch_body_b_local: wp.array  # int [E,P]: env-local index of body B (the
    #   always-dynamic body of the patch).
    patch_body_a_local: wp.array  # int [E,P]: env-local index of body A, or -1
    #   if A is anchored (welded/world).

    # --- Body-level data (shared with the solve) ---
    body_jacobian: wp.array  # f32 flat: free motion's articulation-packed
    #   COM-referenced spatial-velocity Jacobian. Body b owns the 6 x
    #   body_cols[b] block whose rows [v(3); omega(3)] start at body_src_row_start[b] and
    #   whose columns -- env-local dofs [start, start + cols) -- are
    #   body_col_stride[b] apart, i.e. the articulation block is column major.
    #   It maps generalized velocity v to V_WB and is the identity for floating
    #   bodies. Not expanded to a dense [E*B, 6, N] copy: the columns outside a
    #   body's own block are structurally zero and every reader already guards
    #   on the range.
    body_src_row_start: wp.array  # int [E*B]: first element of each body's
    #   block in `body_jacobian`, or -1 for a body that has none (those carry
    #   body_cols == 0, so the readers' range guards already exclude them).
    body_local_dof_start: wp.array  # int [E*B]: first env-local velocity index
    #   that supports each body (its own joint's or an ancestor's).
    body_cols: wp.array  # int [E*B]: # of J columns per body — the span of dofs
    #   that actually support it, not its whole articulation's dof count. J is
    #   structurally zero outside that span, so the narrower bound is exact.
    body_col_stride: wp.array  # int [E*B]: elements between consecutive J
    #   columns of a body's block (its articulation's total row count).
    body_is_floating: wp.array  # int [E*B]: 1 if the body's J_WB is identity.
    body_active: wp.array  # int [E*B]: 1 iff the body is in an active contact
    #   patch this step. Gates every per-body Jacobian pass; bodies flagged 0
    #   hold stale `body_jacobian` blocks and must not be read.

    # --- Dynamics ---
    dynamics_matrix_env: wp.array  # f32 [E, N, N]: per-env dynamics matrix
    #   A = M + dt·D (SPD); diagonal is generalized inertia.  [kg or kg·m^2]

    # Optional (trailing, default None so hand-built results omit it): the
    # original Newton contact index of each filled pair-slot [E,C] (-1 unused),
    # used by contact-force writeback (SolverICF.update_contacts).
    pair_source_contact: wp.array | None = None


class IcfContactPatches:
    """Builds the per-step ICF patch-constraint data on the GPU.

    Owns the free-motion stage (whose kinematics and Jacobian buffers the
    solve shares), the per-body Jacobians, the per-env dense dynamics matrix A,
    and the patch/pair pools.
    """

    def __init__(
        self,
        model,
        *,
        # Required, no default: `IcfParams` is the single definition of every
        # solver default, applied at the SolverICF signature. A default here
        # would be a second one to diverge from it. The contact budget comes
        # from `params.max_rigid_contact` for the same reason — a separate
        # kwarg could disagree with the struct the solve is configured by.
        params: IcfParams,
    ):
        if int(model.joint_count) <= 0 or int(model.joint_dof_count) <= 0:
            raise ValueError("IcfContactPatches requires articulated joint DOFs.")

        if not isinstance(params, IcfParams):
            raise TypeError(
                f"IcfContactPatches requires an IcfParams, got {type(params).__name__}."
            )

        self.model = model
        self.device = model.device
        self.free_motion = FreeMotion(model)

        # One source for the per-environment sizes; `IcfContactSolve` reads the
        # same object rather than recomputing them off this one.
        self.layout = Layout.of(model)
        self.dof_count = self.layout.dof_count
        self.body_count = self.layout.body_count
        self.num_envs = self.layout.num_envs
        if (
            self.num_envs <= 0
            or self.dof_count % self.num_envs != 0
            or self.body_count % self.num_envs != 0
        ):
            raise ValueError(
                "IcfContactPatches requires equal-sized contiguous world blocks "
                f"(num_envs={self.num_envs}, dof_count={self.dof_count}, "
                f"body_count={self.body_count})."
            )
        self.dof_per_env = self.layout.dof_per_env
        self.bodies_per_env = self.layout.bodies_per_env
        self.max_rigid_contact = int(params.max_rigid_contact)
        if self.max_rigid_contact <= 0:
            raise ValueError("max_rigid_contact must be positive.")
        self.max_contacts = self.max_rigid_contact * self.num_envs
        # Patch-slot capacity: the number of distinct active body-pairs cannot
        # exceed the active-contact budget (one pair per contact in the worst
        # case), so capping the patch count at max_rigid_contact never drops a
        # real patch while bounding J_pack/GJ_pack and the Hessian contraction
        # by active contacts instead of the (much larger) candidate-pair count.
        self.patch_capacity = self.max_rigid_contact

        self.params = params
        # `contact_friction` resolved against this specific model: the
        # configured value if given, else the model's smallest positive
        # per-shape mu, else `contact_friction_fallback`. Kept separately
        # because it is model-dependent, whereas `params` is pure configuration.
        self.resolved_friction = (
            _infer_contact_mu_fallback(model, params.contact_friction_fallback)
            if params.contact_friction is None
            else float(params.contact_friction)
        )

        # Friction is the one contact material read off the model per-shape;
        # stiffness and dissipation are global. See `icf/params.py`. Unless an
        # explicit `contact_friction` overrides a uniformly-authored model, this
        # *is* `model.shape_material_mu` rather than a copy of it, so friction
        # written in place into the model (domain randomization) takes effect on
        # the next step with no notify and no copy.
        self.contact_shape_mu = _resolve_contact_shape_mu(
            model, self.resolved_friction, override=params.contact_friction is not None
        )

        # Where each body's 6 x nv Jacobian block sits in free motion's packed
        # J, plus the env<->articulation maps the dynamics-matrix assembly uses.
        maps = body_dof_maps(model, self.free_motion, Layout.of(model))
        self.body_src_row_start = maps.body_src_row_start
        self.body_local_dof_start = maps.body_local_dof_start
        self.body_cols = maps.body_cols
        self.body_col_stride = maps.body_col_stride
        self.max_articulations_per_env = maps.max_articulations_per_env
        self.env_articulation_ids = maps.env_articulation_ids
        self.env_articulation_count = maps.env_articulation_count
        self.articulation_local_dof_start = maps.articulation_local_dof_start
        # Block-shaped dynamics-matrix assembly applies when every
        # articulation's H block is exactly 6x6 (free bodies). One host read
        # of a constant layout map at construction.
        _rows = self.free_motion.articulation_H_rows.numpy()
        self._dm_blocks = bool(_rows.size > 0 and (_rows == 6).all())

        self._detect_floating_bodies()
        self._build_patch_table()
        self._allocate_buffers()

    # -- Init-time construction ------------------------------------------

    def _detect_floating_bodies(self) -> None:
        """Flag bodies whose Jacobian is exactly the 6x6 identity.

        A free joint's dofs are Newton's `[v_com; w]` in the joint
        parent-anchor basis, which are exactly the COM-referenced spatial
        velocity rows, so a single-free-joint articulation whose anchor is
        world-aligned has an identity Jacobian regardless of pose.
        """
        flags = np.zeros(self.body_count, dtype=np.int32)
        articulation_start = self.model.articulation_start.numpy()
        joint_type = self.model.joint_type.numpy()
        joint_child = self.model.joint_child.numpy()
        for art_idx in range(int(self.model.articulation_count)):
            first = int(articulation_start[art_idx])
            last = int(articulation_start[art_idx + 1])
            if last - first != 1:
                continue
            if int(joint_type[first]) != int(newton.JointType.FREE):
                continue
            flags[int(joint_child[first])] = 1
        self.body_is_floating = wp.array(flags, dtype=int, device=self.device)

    def _build_patch_table(self) -> None:
        """Build the static body-pair -> patch-slot table.

        Enumerates, per environment prototype, the local body pairs that can
        produce contacts: a shape pair is eligible iff both shapes carry the
        COLLIDE_SHAPES flag, their collision groups allow interaction, the
        pair is not in shape_collision_filter_pairs, and the shapes live on
        different bodies of the same env (or one is a world/static shape).
        Eligible shape pairs map to local body pairs; pairs where neither
        body is dynamic are dropped (no constraint could act).

        Patch roles are fixed here: B is always dynamic, and when both bodies
        are dynamic B is the higher local index. A non-dynamic (welded) body A
        is recorded as anchored (-1); its Jacobian is zero, so it contributes
        nothing.
        """
        model = self.model
        shape_body = np.asarray(model.shape_body.numpy(), dtype=np.int64).reshape(-1)
        num_shapes = shape_body.size

        flags_src = getattr(model, "shape_flags", None)
        if flags_src is not None:
            shape_flags = np.asarray(flags_src.numpy(), dtype=np.int64).reshape(-1)
            collide = (shape_flags & _COLLIDE_SHAPES_FLAG) != 0
        else:
            collide = np.ones(num_shapes, dtype=bool)

        # Collision groups only filter pairs in the NxN broad phase; when the
        # model carries no groups, every flagged shape pair is a candidate.
        group_src = getattr(model, "shape_collision_group", None)
        groups = None
        if group_src is not None:
            groups = np.asarray(
                group_src.numpy() if isinstance(group_src, wp.array) else group_src,
                dtype=np.int64,
            ).reshape(-1)

        filtered_pairs = _normalize_filter_pairs(shape_collision_filter_pairs(model))

        bpe = self.bodies_per_env
        body_cols_np = self.body_cols.numpy().reshape(-1)
        body_dynamic = body_cols_np > 0

        # Validate that envs are replicas for the per-body static data the
        # shared patch table relies on.
        if self.num_envs > 1:
            proto = body_dynamic[:bpe]
            for env in range(1, self.num_envs):
                if not np.array_equal(body_dynamic[env * bpe : (env + 1) * bpe], proto):
                    raise NotImplementedError(
                        "IcfContactPatches requires identical per-env body "
                        "structure (env replicas)."
                    )

        # Group shapes: world shapes pair with every env; env shapes pair
        # within their env only.
        shape_env = np.where(shape_body >= 0, shape_body // bpe, -1)
        world_shapes = [
            s for s in range(num_shapes) if shape_env[s] < 0 and collide[s]
        ]

        local_pairs: set[tuple[int, int]] = set()

        def group_pair_collides(a: int, b: int) -> bool:
            # Python mirror of newton's ``test_group_pair`` (a ``wp.func``).
            # Calling the Warp function from Python pays a full overload
            # resolution per call, and this loop runs envs x shape-pairs
            # times: the Warp-call constant dominates the whole solver
            # construction. Semantics must match the upstream function
            # exactly; ``test_filter_pair_accessor_matches_newton`` and the
            # filtering tests pin the resulting table.
            if a == 0 or b == 0:
                return False
            if a > 0:
                return a == b or b < 0
            return a != b

        def add_pair(s0: int, s1: int, env: int) -> None:
            if (s0, s1) in filtered_pairs:
                return
            if groups is not None and not group_pair_collides(
                int(groups[s0]), int(groups[s1])
            ):
                return
            b0 = int(shape_body[s0])
            b1 = int(shape_body[s1])
            lb0 = b0 - env * bpe if b0 >= 0 else -1
            lb1 = b1 - env * bpe if b1 >= 0 else -1
            if lb0 == lb1:
                return  # Same body (or both world): no constraint.
            lo, hi = (lb0, lb1) if lb0 < lb1 else (lb1, lb0)
            dyn_lo = lo >= 0 and bool(body_dynamic[lo])
            dyn_hi = bool(body_dynamic[hi])
            if not (dyn_lo or dyn_hi):
                return  # Neither body can move.
            local_pairs.add((lo, hi))

        env_shape_lists: dict[int, list[int]] = {}
        for s in range(num_shapes):
            e = int(shape_env[s])
            if e >= 0 and collide[s]:
                env_shape_lists.setdefault(e, []).append(s)

        # ``add_pair`` records LOCAL body indices, so replica envs contribute
        # the identical local pair set and the union over envs equals env 0's
        # contribution alone -- enumerating every env re-derives the same set
        # env-count times (measured: 76M add_pair calls, ~85% of solver
        # construction at 256 envs; minutes at 2048). Enumerate one env when
        # the per-env shape counts match (the same replica precondition the
        # body_dynamic check above enforces); fall back to the full union
        # for uneven distributions.
        _env_ids = sorted(env_shape_lists)
        if len({len(v) for v in env_shape_lists.values()}) == 1:
            _enum = {_env_ids[0]: env_shape_lists[_env_ids[0]]} if _env_ids else {}
        else:
            _enum = env_shape_lists

        for env, shapes in _enum.items():
            for i in range(len(shapes)):
                for j in range(i + 1, len(shapes)):
                    add_pair(shapes[i], shapes[j], env)
            for ws in world_shapes:
                for s in shapes:
                    add_pair(ws, s, env)

        pairs = sorted(local_pairs)
        # `pairs` enumerates every candidate body-pair: this is the stable
        # pair-id space (size num_pairs). The per-step patch-slot count P is
        # bounded by the active-contact budget (active pairs <= active contacts
        # <= max_rigid_contact), so only `patch_capacity` slots are ever needed.
        # Active pair-ids are compacted into slots [0, P) each step (see
        # _icf_mark_active_pairs / _icf_assign_patch_slots), shrinking J_pack/
        # GJ_pack and the Hessian contraction from O(candidate pairs) to
        # O(active contacts). For low-pair scenes (num_pairs <= P) the
        # assignment is the identity, so behavior is unchanged.
        self.num_pairs = len(pairs)
        self.num_patches = min(self.num_pairs, int(self.patch_capacity))

        table_dim = bpe + 1
        table = np.full(table_dim * table_dim, -1, dtype=np.int32)
        # Static per-pair-id body roles (indexed by pair-id, NOT by slot).
        pair_b_local = np.zeros(max(self.num_pairs, 1), dtype=np.int32)
        pair_a_local = np.zeros(max(self.num_pairs, 1), dtype=np.int32)
        for pidx, (lo, hi) in enumerate(pairs):
            table[(lo + 1) * table_dim + (hi + 1)] = pidx
            table[(hi + 1) * table_dim + (lo + 1)] = pidx
            dyn_lo = lo >= 0 and bool(body_dynamic[lo])
            dyn_hi = bool(body_dynamic[hi])
            if dyn_hi:
                b_local, a_local = hi, lo
                a_dynamic = dyn_lo
            else:
                b_local, a_local = lo, hi
                a_dynamic = dyn_hi
            pair_b_local[pidx] = b_local
            # Anchored A (world or welded) is recorded as -1.
            pair_a_local[pidx] = a_local if (a_local >= 0 and a_dynamic) else -1

        self.patch_table_dim = table_dim
        # body_pair_to_patch maps an (env-local) body pair to its stable pair-id.
        self.body_pair_to_patch = wp.array(table, dtype=int, device=self.device)
        self.pair_body_b_local = wp.array(pair_b_local, dtype=int, device=self.device)
        self.pair_body_a_local = wp.array(pair_a_local, dtype=int, device=self.device)

    def _allocate_buffers(self) -> None:
        E = self.num_envs
        P = max(self.num_patches, 1)
        C = self.max_rigid_contact

        self.a_env_wp = wp.zeros(
            (E, self.dof_per_env, self.dof_per_env), dtype=wp.float32, device=self.device
        )
        # Lagged body spatial velocities V_WB0 = J v0 about the COM in W. Not
        # recomputed: the free-motion inverse-dynamics pass already composes
        # exactly this quantity down the tree as `body_v_s`, so this is an alias
        # rather than a buffer.
        self.V_WB0_wp = self.free_motion.body_v_s

        self.patch_pair_count_wp = wp.zeros((E, P), dtype=int, device=self.device)
        self.patch_fill_wp = wp.zeros((E, P), dtype=int, device=self.device)
        self.patch_pair_start_wp = wp.zeros((E, P), dtype=int, device=self.device)
        self.patch_pair_count_eff_wp = wp.zeros((E, P), dtype=int, device=self.device)
        self.env_pair_total_wp = wp.zeros((E,), dtype=int, device=self.device)
        self.patch_p_AB_W_wp = wp.zeros((E, P), dtype=wp.vec3, device=self.device)
        self.patch_Rt_wp = wp.zeros((E, P), dtype=wp.float32, device=self.device)

        # Dynamic patch-slot assignment: compact active body-pairs (pair-id
        # space, size num_pairs) into the P slots each step.
        n_pairs = max(self.num_pairs, 1)
        self.pairid_to_slot_wp = wp.full((E, n_pairs), -1, dtype=int, device=self.device)
        self.pairid_active_wp = wp.zeros((E, n_pairs), dtype=int, device=self.device)
        self.env_active_patch_count_wp = wp.zeros((E,), dtype=int, device=self.device)
        # Per-(env, slot) body roles, filled each step from the active pair's
        # static role (slot != pair-id once num_pairs > P).
        self.patch_body_b_local = wp.zeros((E, P), dtype=int, device=self.device)
        self.patch_body_a_local = wp.full((E, P), -1, dtype=int, device=self.device)

        # Per-body mask: 1 iff the body belongs to an active contact patch this
        # step. Gates the Jacobian assembly here and the body spatial-velocity
        # kernels in the solve.
        self.body_active_wp = wp.zeros((self.body_count,), dtype=int, device=self.device)

        self.pair_patch_wp = wp.full((E, C), -1, dtype=int, device=self.device)
        # Original Newton contact index for each filled pair-slot (-1 = unused);
        # lets contact-force writeback scatter per-pair impulses back to Newton.
        self.pair_source_contact_wp = wp.full((E, C), -1, dtype=int, device=self.device)
        self.pair_p_BcmC_W_wp = wp.zeros((E, C), dtype=wp.vec3, device=self.device)
        self.pair_nhat_AB_W_wp = wp.zeros((E, C), dtype=wp.vec3, device=self.device)
        self.pair_stiffness_wp = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_fe0_wp = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_fn0_wp = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_dissipation_wp = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_mu_wp = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_mu_net_wp = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_phi0_wp = wp.zeros((E, C), dtype=wp.float32, device=self.device)

        self._empty_rigid_contact_count = wp.zeros((1,), dtype=int, device=self.device)
        self._empty_rigid_contact_shape = wp.full(
            (self.max_contacts,), -1, dtype=int, device=self.device
        )
        self._empty_rigid_contact_point = wp.zeros(
            (self.max_contacts,), dtype=wp.vec3, device=self.device
        )
        self._empty_rigid_contact_margin = wp.zeros(
            (self.max_contacts,), dtype=wp.float32, device=self.device
        )
        # Per-contact stiffness sentinel: all-zero => use the global stiffness.
        self._empty_rigid_contact_stiffness = wp.zeros(
            (self.max_contacts,), dtype=wp.float32, device=self.device
        )
        self._use_per_contact_stiffness = bool(self.params.use_per_contact_stiffness)

    def report_buffer_bytes(self) -> dict[str, int]:
        """Categorized byte counts of the constraint buffers, for benchmarking."""

        def nbytes(arr: wp.array) -> int:
            return int(arr.capacity) if arr is not None else 0

        return {
            # Free motion owns the packed Jacobian; the patch pipeline reads it
            # in place rather than expanding it, so this is the whole cost.
            "body_jacobians": nbytes(self.free_motion.J),
            "dynamics_matrix": nbytes(self.a_env_wp),
            "patch_data": sum(
                nbytes(a)
                for a in (
                    self.patch_pair_count_wp,
                    self.patch_fill_wp,
                    self.patch_pair_start_wp,
                    self.patch_pair_count_eff_wp,
                    self.patch_p_AB_W_wp,
                    self.patch_Rt_wp,
                )
            ),
            "pair_data": sum(
                nbytes(a)
                for a in (
                    self.pair_patch_wp,
                    self.pair_p_BcmC_W_wp,
                    self.pair_nhat_AB_W_wp,
                    self.pair_stiffness_wp,
                    self.pair_fe0_wp,
                    self.pair_fn0_wp,
                    self.pair_dissipation_wp,
                    self.pair_mu_wp,
                    self.pair_mu_net_wp,
                    self.pair_phi0_wp,
                )
            ),
            "body_velocities": nbytes(self.V_WB0_wp),
        }

    # -- Per-step computation ---------------------------------------------

    def compute(
        self,
        state_in: newton.State,
        contacts,
        *,
        control: newton.Control | None,
        joint_target_pos: wp.array | None = None,
        dt: wp.array,
    ) -> IcfPatchResult:
        """Build patch/pair constraint data and the per-env dynamics blocks.

        `dt` is a per-world f32 device array (one entry per world).

        Runs free motion (which leaves the residual r = A v0 + dt*tau in
        `free_motion.free_motion_joint_r`), assembles the per-body Jacobians and
        the per-env dynamics matrix A, then groups the reported contacts into
        per-body-pair patches and finalizes their lagged quantities.

        `joint_target_pos` is the PD position target already gathered into DOF
        order (`SolverIntegrateMixin._dof_position_target`); when omitted it is
        read off `control` directly, which is correct only for a model whose
        target gather is the identity (see `dof_target_source_index`).
        """
        # Newton's hydroelastic SDF pipeline writes per-face contacts into the
        # standard rigid_contact_* buffers with per-contact rigid_contact_stiffness
        # (consumed in the scatter kernel), so no separate hydro path is needed.

        # The Jacobian is deliberately *not* assembled here: it feeds only the
        # contact constraints, and which bodies need one is not known until the
        # patch table below has been grouped. Free motion produces the momentum
        # r by inverse dynamics and H by composite rigid body, neither of which
        # touches J, so deferring it costs nothing.
        self.free_motion.compute(state_in, control, dt, assemble_jacobian=False)

        if self._dm_blocks:
            # Every articulation is a 6-dof block: zero the matrix and write
            # only the 6x6 blocks (36 threads per articulation, not N*N).
            self.a_env_wp.zero_()
            wp.launch(
                _assemble_dynamics_matrix_blocks,
                dim=(self.num_envs, int(self.max_articulations_per_env), 36),
                inputs=[
                    self.a_env_wp,
                    self.free_motion.H,
                    self.model.joint_armature,
                    self.free_motion.articulation_H_start,
                    self.env_articulation_ids,
                    self.env_articulation_count,
                    self.articulation_local_dof_start,
                    int(self.dof_per_env),
                ],
                device=self.device,
            )
        else:
            wp.launch(
                _assemble_dynamics_matrix_multi_env,
                dim=(self.num_envs, self.dof_per_env, self.dof_per_env),
                inputs=[
                    self.a_env_wp,
                    self.free_motion.H,
                    self.model.joint_armature,
                    self.free_motion.articulation_H_start,
                    self.free_motion.articulation_H_rows,
                    self.env_articulation_ids,
                    self.env_articulation_count,
                    self.articulation_local_dof_start,
                    int(self.max_articulations_per_env),
                    int(self.dof_per_env),
                ],
                device=self.device,
            )

        # `contacts` is a `newton.Contacts` or None ("no contact this step").
        # Newton also leaves individual arrays unallocated when the caller did
        # not request them, so every read falls back to an empty sentinel of the
        # right dtype rather than branching the kernel launches.
        def carr(name: str, empty: wp.array) -> wp.array:
            arr = getattr(contacts, name, None) if contacts is not None else None
            return arr if arr is not None else empty

        rigid_contact_count = carr("rigid_contact_count", self._empty_rigid_contact_count)
        rigid_contact_shape0 = carr("rigid_contact_shape0", self._empty_rigid_contact_shape)
        rigid_contact_shape1 = carr("rigid_contact_shape1", self._empty_rigid_contact_shape)
        point0 = carr("rigid_contact_point0", self._empty_rigid_contact_point)
        point1 = carr("rigid_contact_point1", self._empty_rigid_contact_point)
        normal = carr("rigid_contact_normal", self._empty_rigid_contact_point)
        margin0 = carr("rigid_contact_margin0", self._empty_rigid_contact_margin)
        margin1 = carr("rigid_contact_margin1", self._empty_rigid_contact_margin)

        # Hydroelastic per-contact stiffness; absent (or suppressed by
        # `IcfParams.use_per_contact_stiffness`) => sentinel of zeros, so the
        # kernel uses the global stiffness.
        if self._use_per_contact_stiffness:
            stiffness = carr("rigid_contact_stiffness", self._empty_rigid_contact_stiffness)
        else:
            stiffness = self._empty_rigid_contact_stiffness

        # How many contact slots the scan kernels may touch. Two independent
        # numbers bound this and the smaller always wins:
        #
        #  - `max_contacts` is *our* budget (max_rigid_contact * worlds), the
        #    most contacts the patch pools downstream can absorb.
        #  - the length of Newton's contact arrays is *its* budget, set by
        #    whatever `rigid_contact_max` the caller sized the CollisionPipeline
        #    with. That is a global count, not per-world, so it is routinely
        #    smaller than ours -- `rigid_contact_max=32` over 2 worlds gives
        #    32-element arrays against a `max_contacts` of 64.
        #
        # Only the array length bounds valid memory, and it cannot be inferred
        # from any parameter, so it must be measured here. Newton also leaves
        # `rigid_contact_count` counting past its own capacity on purpose (so the
        # overflow stays visible), which is why clamping the count against
        # `max_contacts` alone is not enough: scanning slot >= len(array) is an
        # out-of-bounds read and faults the whole step with an illegal memory
        # access.
        scatter_dim = min(
            int(self.max_contacts),
            *(
                len(a)
                for a in (
                    rigid_contact_shape0,
                    rigid_contact_shape1,
                    point0,
                    point1,
                    normal,
                    margin0,
                    margin1,
                    stiffness,
                )
            ),
        )
        # Recorded for tests and debugging: the invariant that was violated when
        # this was `max_contacts` is "never scan past the end of Newton's arrays",
        # and the crash it caused (a garbage shape index read past the end, then
        # used to index `shape_body`) is memory-dependent and so untestable
        # directly. This bound is the deterministic form of it.
        self._last_scatter_dim = scatter_dim

        # Per-step counters and the body-pair -> slot assignment, cleared as one
        # launch (all int32; see copy_kernels.zero_many).
        zero_many(self.patch_pair_count_wp, self.patch_fill_wp, self.pairid_active_wp)
        self.pairid_to_slot_wp.fill_(-1)

        # Pass 0a/0b: flag active body-pairs and compact them into the P patch
        # slots (P = min(num_pairs, max_rigid_contact)), filling each slot's
        # body roles. For num_pairs <= P this is the identity assignment.
        wp.launch(
            _icf_mark_active_pairs,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                rigid_contact_count,
                int(self.bodies_per_env),
                int(self.patch_table_dim),
                self.model.shape_body,
                rigid_contact_shape0,
                rigid_contact_shape1,
                self.body_pair_to_patch,
                self.pairid_active_wp,
            ],
            device=self.device,
        )
        wp.launch(
            _icf_assign_patch_slots,
            dim=self.num_envs,
            inputs=[
                int(self.num_pairs),
                int(self.num_patches),
                self.pairid_active_wp,
                self.pair_body_b_local,
                self.pair_body_a_local,
                self.pairid_to_slot_wp,
                self.patch_body_b_local,
                self.patch_body_a_local,
                self.env_active_patch_count_wp,
            ],
            device=self.device,
        )

        wp.launch(
            _icf_count_pairs_per_patch,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                rigid_contact_count,
                int(self.bodies_per_env),
                int(self.patch_table_dim),
                self.model.shape_body,
                rigid_contact_shape0,
                rigid_contact_shape1,
                self.body_pair_to_patch,
                self.pairid_to_slot_wp,
                self.patch_pair_count_wp,
            ],
            device=self.device,
        )
        wp.launch(
            _icf_compute_patch_segments,
            dim=self.num_envs,
            inputs=[
                int(self.num_patches),
                int(self.max_rigid_contact),
                # The effective global budget is what is actually scannable, not
                # `max_contacts`, so the overflow warning reports the number that
                # really truncated the contact set.
                int(scatter_dim),
                rigid_contact_count,
                self.patch_pair_count_wp,
                self.patch_pair_start_wp,
                self.patch_pair_count_eff_wp,
                self.env_pair_total_wp,
            ],
            device=self.device,
        )

        # Which bodies are in contact is now known, so the per-body Jacobians can
        # be built for exactly those. Everything between here and the solve reads
        # only body_q / body_v_s, so this is the earliest point it can happen and
        # the latest it must.
        self.body_active_wp.zero_()
        wp.launch(
            _mark_active_patch_bodies,
            dim=(self.num_envs, max(self.num_patches, 1)),
            inputs=[
                int(self.bodies_per_env),
                self.patch_pair_count_eff_wp,
                self.patch_body_b_local,
                self.patch_body_a_local,
                self.body_active_wp,
            ],
            device=self.device,
        )
        self.free_motion.assemble_jacobian(body_active=self.body_active_wp)

        body_q = self.free_motion.body_q

        scatter_kernel = _make_icf_scatter_pairs_kernel()
        wp.launch(
            scatter_kernel,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                rigid_contact_count,
                int(self.bodies_per_env),
                int(self.patch_table_dim),
                int(self.max_rigid_contact),
                self.model.shape_body,
                self.body_pair_to_patch,
                self.pairid_to_slot_wp,
                self.pair_body_b_local,
                rigid_contact_shape0,
                rigid_contact_shape1,
                point0,
                point1,
                normal,
                margin0,
                margin1,
                stiffness,
                body_q,
                self.model.body_com,
                self.patch_pair_start_wp,
                self.patch_fill_wp,
                self.contact_shape_mu,
                float(self.resolved_friction),
                wp.float32(self.params.contact_stiffness),
                wp.float32(self.params.max_hydroelastic_stiffness),
                wp.float32(self.params.contact_hc_dissipation),
                self.pair_patch_wp,
                self.pair_p_BcmC_W_wp,
                self.pair_nhat_AB_W_wp,
                self.pair_stiffness_wp,
                self.pair_fe0_wp,
                self.pair_dissipation_wp,
                self.pair_mu_wp,
                self.pair_phi0_wp,
                self.pair_source_contact_wp,
            ],
            device=self.device,
        )

        wp.launch(
            _icf_finalize_patches,
            dim=(self.num_envs, max(self.num_patches, 1)),
            inputs=[
                int(self.num_patches),
                int(self.bodies_per_env),
                float(self.params.contact_sigma),
                self.patch_pair_count_eff_wp,
                self.patch_body_b_local,
                self.patch_body_a_local,
                body_q,
                self.model.body_com,
                self.model.body_mass,
                self.patch_p_AB_W_wp,
                self.patch_Rt_wp,
            ],
            device=self.device,
        )
        wp.launch(
            _icf_finalize_pairs,
            dim=(self.num_envs, self.max_rigid_contact),
            inputs=[
                int(self.bodies_per_env),
                float(self.params.contact_stiction_tolerance),
                self.env_pair_total_wp,
                self.pair_patch_wp,
                self.patch_body_b_local,
                self.patch_body_a_local,
                self.patch_p_AB_W_wp,
                self.V_WB0_wp,
                self.pair_p_BcmC_W_wp,
                self.pair_nhat_AB_W_wp,
                self.pair_fe0_wp,
                self.pair_dissipation_wp,
                self.pair_mu_wp,  # static friction; dynamic is a fraction of it
                wp.float32(self.params.contact_mu_dynamic_ratio),
                self.pair_fn0_wp,
                self.pair_mu_net_wp,
            ],
            device=self.device,
        )

        return IcfPatchResult(
            num_patches=int(self.num_patches),
            patch_pair_start=self.patch_pair_start_wp,
            patch_pair_count_eff=self.patch_pair_count_eff_wp,
            patch_p_AB_W=self.patch_p_AB_W_wp,
            patch_Rt=self.patch_Rt_wp,
            pair_patch=self.pair_patch_wp,
            pair_p_BcmC_W=self.pair_p_BcmC_W_wp,
            pair_nhat_AB_W=self.pair_nhat_AB_W_wp,
            pair_stiffness=self.pair_stiffness_wp,
            pair_fe0=self.pair_fe0_wp,
            pair_fn0=self.pair_fn0_wp,
            pair_dissipation=self.pair_dissipation_wp,
            pair_mu=self.pair_mu_wp,
            pair_mu_net=self.pair_mu_net_wp,
            pair_phi0=self.pair_phi0_wp,
            pair_source_contact=self.pair_source_contact_wp,
            env_pair_total=self.env_pair_total_wp,
            env_active_patch_count=self.env_active_patch_count_wp,
            patch_body_b_local=self.patch_body_b_local,
            patch_body_a_local=self.patch_body_a_local,
            body_active=self.body_active_wp,
            body_jacobian=self.free_motion.J,
            body_src_row_start=self.body_src_row_start,
            body_local_dof_start=self.body_local_dof_start,
            body_cols=self.body_cols,
            body_col_stride=self.body_col_stride,
            body_is_floating=self.body_is_floating,
            dynamics_matrix_env=self.a_env_wp,
        )


__all__ = [
    "IcfContactPatches",
    "IcfPatchResult",
]
