# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Working agreement

**Ask before taking extra or ambiguous steps.** When a task surfaces a choice with
design consequences, or work adjacent to what was actually requested, stop and put the
options to the user — do not pick a reasonable-looking one and continue. Investigate far
enough to state the real tradeoffs with measured evidence, then ask.

Things to ask about rather than decide unilaterally: adopting a workaround for a
limitation (confirm the limitation is real first), loosening a test tolerance, deleting
or keeping a file that is in scope for removal, and rewriting classification or metadata
that others rely on. Reporting "I also did X" after the fact is the outcome to avoid.

## Commands

```shell
uv sync                      # solver + Newton + pytest
uv sync --extra examples     # adds GL viewer, ONNX policies, asset download
uv run pytest                # whole suite (~6s, 112 tests)
uv run ruff check .
```

```shell
uv run pytest tests/test_icf_math.py                                         # one file
uv run pytest tests/test_icf_solve_gpu.py::test_graph_capture_matches_eager  # one test
uv run pytest -k patch -x                                                    # by name

uv run python run_newton_example.py <example> [--solver icf|mujoco|xpbd|featherstone|semi_implicit]
uv run python run_newton_example.py --list
uv run python benchmark_newton.py --example <name> --solvers icf,mujoco
```

Unrecognized flags on `run_newton_example.py` / `benchmark_newton.py` are forwarded to
the Newton example's own parser (`--viewer`, `--num-frames`, `--world-count`, `--device`).

**Run examples headless with a frame budget:** `--viewer null --num-frames <n>`. The
default viewer is `gl`, which opens a window and waits for a human to close it. Leave the
interactive viewer to the user; it is not something to launch on their behalf.

**A CUDA GPU is required.** The solve runs under CUDA graph conditionals, which have no
CPU fallback; there is no way to run the solver or most of the test suite on CPU.

## Architecture

`docs/icf.md` is the authoritative reference for frames, units, the spatial-vector
convention, the objective and the Newton loop. Module docstrings throughout
`icf_warp/` assume it. The short version: the convention is Newton's own,
`[linear(3); angular(3)]` about each body's COM in world axes, used unchanged from the
model down to the innermost kernel.

### There is no adapter layer

`icf_warp.solver.SolverICF` *is* a `newton.solvers.SolverBase`. It takes a
`newton.Model` and steps `newton.State`/`newton.Control`/`newton.Contacts` directly,
reading and writing their `wp.array`s in place, so solver writes land in the Newton
state a viewer renders. There is no model, state, control or contact container of our
own wrapping Newton's, and no `*_from_newton` conversion function. Everything the
solver reads off a model is read by field name, which is why a raw
`newton.ModelBuilder` model can drive the whole pipeline with no loader involved
(`tests/fixtures.py` relies on this).

**Collision detection is entirely upstream Newton's.** This repo owns no broad phase, no
narrow phase and no contact reduction: `newton.CollisionPipeline` produces a
`newton.Contacts`, and `IcfContactPatches` reads it. If contact generation looks
wrong, the fix belongs in Newton, not here.

### There is no state or control type of our own either, and no conversion

`icf_warp` uses Newton's spatial convention verbatim: `[linear(3); angular(3)]`,
referenced at each body's **centre of mass**, world axes — what
`newton.State.body_qd`, `body_f` and a FREE joint's `joint_qd` already carry
(`newton/_src/sim/state.py`). So `FreeMotion`, `IcfContactPatches` and
`IcfContactSolve` all take a `newton.State`/`newton.Control` directly. There is no
`IcfState`/`IcfControl`, no boundary kernel, and no DOF permutation anywhere.

One reference-point conversion survives, and Newton's representation forces it: a FREE
joint's *pose* is the body-origin transform while its *velocity* is the COM twist, so
`_integrate_generalized_positions_semi_implicit` (`icf_warp/integrate.py`) advances the
COM and maps back through the new rotation, exactly as upstream's `integrate_rigid_body`
does. Do not reintroduce that shift anywhere else.

Newton defines a FREE joint's linear DOFs to act **at the child COM**
(`write_free_distance_motion_subspace` in newton's `articulation.py`), which is why a
floating body's `J_WB` is still exactly `eye(6)` and the `body_is_floating` fast paths
still hold. `tests/test_dynamics_matrix.py::test_offset_com_free_body_jacobian_is_the_identity`
pins that on a body whose COM is far from its origin — `free_cube` cannot, since a
centred box has `body_com == 0` and both conventions coincide on it.

### The package is flat, and imports only ever point one way

There is no subpackage. `icf_warp/` is ~20 modules whose dependencies run strictly
downward in this order; a new import pointing back up is a design error:

    math       spatial, linalg, blocked_cholesky, copy_kernels
    model      model_types, model_maps, model_support, contact_material
    dynamics   mobilizer, free_motion, dynamics_matrix
    contact    contact_law, patches, kernels_*, solve
    integrate  integrate, reactions
    top        solver

There is exactly one solver, `SolverICF`, and nothing is named for a different one.
An earlier `icf/` subpackage imported upward into its own parent, which is why it was
removed — don't reintroduce one.

`icf_warp/__init__.py` exports `SolverICF` and `IcfParams`. Tests and scripts import
from there, not from deep module paths.

### One step

`SolverICF.step()` runs three stages:

1. `IcfContactPatches.compute()` (`icf_warp/patches.py`) — free motion via
   `FreeMotion`, per-body Jacobians and the per-env dynamics matrix via
   `icf_warp/dynamics_matrix.py`, then groups Newton contacts into per-body-pair *patches*.
   ICF stores one 6xnv body-frame Jacobian per body, not a 3xnv per contact.
2. `IcfContactSolve.solve()` (`icf_warp/solve.py`) — the Newton solve with exact
   line search, the Newton loop under a CUDA graph conditional. The line search
   is not: `ls_solve_tiled` runs each env's whole root find inside its own
   cooperative-tile block. Constraint math kernels live in `icf_warp/kernels.py`.
3. `BodyReactions.compute()` (`icf_warp/reactions.py`) — the optional
   extended state attributes `body_qdd` and `body_parent_f`, if the stepped
   state carries them. Nothing launches when it does not, which is the default.
4. `SolverIntegrateMixin` (`icf_warp/integrate.py`) — semi-implicit position
   integration. No conversion: the solved velocity is already Newton's.

### There is no free-motion velocity

The objective is `ℓ(v) = ½vᵀA v - rᵀv + ℓc(v)`. Free motion emits the inverse-dynamics
residual `r = A v0 + dt*tau` with no linear solve, and `r` is the whole momentum input:
the objective, gradient (`A v - r - impulse`) and momentum cost are all written in terms
of it. There is no free-motion velocity `v*` anywhere in this formulation — do not
reintroduce the name or the quantity, and do not rewrite the cost as `½(v-v*)ᵀA(v-v*)`.

Nothing anywhere solves for a velocity before the Newton loop, and an environment with
no constraints is **not** special-cased. Its `ℓ` is the plain quadratic, so one Newton
iteration is already the direct linear solve `A⁻¹r`: the exact line search takes
`α = 1` without root-finding and the stopping criterion fires immediately. Adding a
short-circuit back would duplicate a factorization, not save one —
`tests/test_icf_solve_gpu.py::test_constraint_free_env_solves_in_one_newton_iteration`
pins the iteration count, `α`, and the match against `np.linalg.solve`.

### There is one linear solver and one precision

The Newton direction is the per-env Cholesky of the Jacobi-rescaled Hessian
(`icf_warp/blocked_cholesky.py`), with a steepest-descent fallback when a
factorization comes back unusable. Which Cholesky depends on the layout:

- **Free-body layouts** (every dof-carrying body owns exactly 6 columns, spans
  disjoint and identical across envs -- clutter scenes): `IcfContactSolve`
  arms `_blocked_assembly` and `_sparse_chol` at construction from one host
  read of the layout maps. The Hessian is then assembled by block (36 threads
  per body diagonal block, 12 per contact patch, the dynamics matrix by 6x6
  articulation block) from a per-solve patch adjacency, and factored by
  `create_sparse_block_cholesky`: 24-dof (four-body) blocks, a per-env
  block-nonzero mask seeded from the body-pair adjacency and grown by fill-in
  on the device, every zero block skipped. During the adaptive march the
  N*N base pass is skipped entirely and the unscaled `IcfSolveResult.hessian`
  is not written (`emit_hessian`); the boundary readout publishes it.
- **Everything else** (articulated robots, whose links share their
  articulation's span): the tiled single-tile Cholesky up to 64 dofs, the
  dense blocked walk above, and the thread-per-entry or tiled assembly --
  the original paths, byte-for-byte.

Two rules the sparse kernel taught us: tile loop bounds must be RUNTIME ints
(a Python-constant bound is unrolled and reassigning a tile across unrolled
iterations has no `wp::assign`), and int tiles have no element assignment
(the mask is a float tile).

The solver is NOT bit-reproducible run to run (f32 atomic reductions in the
gradient/cost accumulation), so no test may snapshot one run as a golden
value; equivalence checks compare kernels on identical inputs
(`chol_a` to ~1e-6) and trajectory statistics against the run-to-run envelope
(`repro/oracle_march_clutter.py`).

`SolverICFAdaptive` can march in two phases (`ICF_MARCH_COMPACT=1`, default
off): wide over all worlds until the unfinished count falls to
`ICF_MARCH_COMPACT_WIDTH` (default W/4), then a narrow phase over a compacted
active-world list at that fixed width, where the `*_compact` kernel variants
index worlds through `active_map`. Nothing a done world computes is ever
committed (`_adapt_dt` forces `accepted = False`), so it only removes
discarded work; on the Part-1 clutter bench it is worth ~5%.

Every buffer and kernel in `icf_warp/` is f32: free motion, the patch builder, the
constraint math, the Newton loop, the linear solve and the boundary. There are no
precision presets, no `--precision` flag, and no cast kernels between stages.
`wp.float64` and the `d`-suffixed Warp types (`vec3d`, `transformd`, `spatial_vectord`,
`quatd`, `mat33d`) do not appear in the package; reintroducing one reintroduces a cast
boundary. See `docs/icf.md` §4 for the two f32 consequences that look like bugs.

## Gotchas

**Never add `from __future__ import annotations` to a module whose Warp kernels capture
dtypes from an enclosing closure.** PEP 563 turns annotations into strings, and strings
do not count as references when Python decides which closure cells to create, so the
captured `scalar`/`dtype` goes missing and the kernel fails to build with a bare
`NameError`. `icf_warp/linalg.py` and `icf_warp/copy_kernels.py` both carry a comment
saying exactly this.

**Patching Newton's solver classes is process-wide and destructive.**
`run_newton_example.py` resolves targets from the `_ORIGINAL_SOLVERS` snapshot taken at
import, never from the live module attributes. Reading back a live attribute instead
makes every solver in a benchmark sweep silently resolve to the first one.

**ICF is CUDA-graph-capturable, and that is the only way examples run it.** It only
records `wp.capture_while` conditional nodes and never opens a capture of its own, so
examples capture it exactly as they capture SolverMuJoCo — several times faster than
stepping launch-by-launch. There is no flag anywhere to disable capture; the runner and
both benchmarks drive every example the way the example drives itself.
`tests/test_icf_solve_gpu.py::test_graph_capture_matches_eager` pins captured ==
uncaptured (it steps the solver directly, as every other test does). Warm-start state
survives replay because it is `IcfContactSolve.v_flat` itself, carried in device memory
across steps — there is no seeding kernel and no host-side "first step" branch to bake
into a graph.

**The warm start is `v_flat`, and only `SolverICF.reset()` re-seeds it.** The solve's
`v_flat` is at once the converged v_{n+1}, the integrator's input and the next step's
first Newton iterate; it is the *whole* of what ICF carries between steps, since
patches, Jacobians, the dynamics matrix and the per-dof constraints are rebuilt from the
state every step. So a diverged world leaves NaN there and re-seeds from it forever
however clean a joint state the host writes — which is what `reset()` (Newton's per-world
hook, called by Isaac Lab on env reset) exists to break. It re-seeds the selected worlds
from the post-reset `state.joint_qd` whatever `StateFlags` say. A host that authors a
state velocity behind the solver's back and wants it seeded exactly calls
`reset(state, flags=newton.StateFlags.NONE)`, which resets nothing else;
`tests/test_body_reactions.py::test_spinning_pendulum_reaction_adds_the_centripetal_term`
is one such caller. Do not reintroduce a "warm start active" flag to cold-start the first
step: a host-side branch cannot survive graph capture, and a device flag costs two
launches a step to save nothing. Warm starting is worth keeping — measured on
`brick_stacking`, it takes 1.88 Newton iterations/step against 2.38 cold, 1.23 ms/step
against 1.55.

**Collision filtering must reach the patch table, or it silently bloats.**
`IcfContactPatches._build_patch_table` decides the candidate body pairs — and therefore
the patch-slot count P, which sizes the patch pools, the Hessian contraction and
every patch kernel's launch dimension (and `J_pack`/`GJ_pack`, where the
thread-per-entry Hessian path is in use). It reads `shape_collision_group`
straight off the Newton model, and the filter pairs through
`model_types.shape_collision_filter_pairs`, which must prefer Newton's
`shape_collision_filter_pairs_array()` accessor over the deprecated set-like attribute.
Read the wrong one (or neither) and nothing fails: the builder falls back to "every
shape pair is a candidate", which silently inflates the slot count (91 instead of 13 on
the quadruped) and every buffer sized by it.
`tests/test_patch_builder.py::test_filter_pair_accessor_matches_newton` pins the
accessor; `test_filtering_shrinks_the_patch_table` pins the effect on P.

**`articulation_start` partitions the joint *index range*, so it swallows joints
that belong to no articulation.** A joint with `joint_articulation == -1` still
falls inside whichever `[articulation_start[a], articulation_start[a+1])` range
brackets it, and every stage that walks articulations therefore processes it.
For a *standalone root* (an `add_joint_free` with no `add_articulation`, static
or dynamic) that is harmless and in fact necessary — it is how the body gets
simulated at all. For a **loop closure** it is silently destructive: two joints
then claim one child body, the second overwrites the first in
`model_maps.body_dof_maps`, and the child ends up with a negative
`body_src_row_start` (measured -30, reading out of bounds in `J`), a `body_cols`
from the wrong articulation, and a cleared `body_is_floating` — after which the
*parent* body's fall is wrong too, not just the unenforced weld. Nothing raises.
`icf_warp/model_support.py` refuses loop closures at construction, classified on
a duplicate `joint_child` rather than on `joint_articulation == -1`, precisely
because those two are different sets and only the first one corrupts.
`tests/test_model_support.py::test_standalone_root_constructs_and_simulates`
pins the case that must keep working.

**Anything ICF cannot enforce raises, and never warns.** A joint limit that is
read, uploaded and then dropped is the defect class `repro/multi_axis_joint_limits.py`
exists to document: the Isaac-Humanoid policy winds a hip past a stop that was
never applied and the state goes to NaN. So `model_support.py` raises
`NotImplementedError` at construction — BALL/FREE/DISTANCE limits, loop
closures, CABLE — rather than warning. There is no override flag and no
`IcfParams` field for it; a model either steps with the physics it asked for or
it does not construct. Each check reports *every* offending joint in one raise,
not the first.

The one deliberate exception is a **position target on a FREE/BALL/DISTANCE
dof**, which is dropped silently. Those dofs have no scalar coordinate so
`build_dof_constraints` gates the gain off (note it drops the `kd` term too when
`kp > 0`, not just the position term), but SolverMuJoCo drops it as well — it
emits no actuator for `mjJNT_FREE` — and `robot_h1` and `robot_anymal_d` both
set `target_ke` on their floating base with a blanket
`for i in range(len(joint_target_ke))` loop. Refusing it would reject working
models over a field every solver ignores.

**Forward kinematics is ICF's own, not `newton.eval_fk`.** Upstream's
`eval_articulation_fk` walks a whole articulation on one thread;
`FreeMotion.forward_kinematics` runs the same sweep a tree level at a time
across a block, and produces `body_q`/`body_qd` bit-identical to it. At 512
worlds on `robot_h1` that was 14% of the frame. Do not put `eval_fk` back.

**A write into a shared `wp.tile` is a block-collective op.** Any branch that
lets some lanes skip one — a `if lane < n` guard, a thread-strided `range` whose
last trip only some lanes take — deadlocks the kernel, because the lanes that
ran on wait at a barrier the others never reach. Both tiled assemblies here
therefore pad their trip counts and mask the *value*, never the store; see the
staging loop in `make_tiled_hessian_assembly`. The symptom is a hang at launch,
not an error.

**Two different matrices are both called a "mass matrix"; only one is block diagonal.**
`free_motion` computes `H = Jᵀ M J`, the composite-rigid-body identity:

- `M` is the **spatial inertia in maximal coordinates**, `[6*nbodies, 6*nbodies]` per
  articulation. Block b is body b's own 6x6 spatial inertia and every off-diagonal block
  is zero, so it is block diagonal *by construction, at any configuration*. It is never
  materialized: `_eval_mass_times_jacobian_batched` reads `body_I_s` directly. Do not
  add a dense buffer for it.
- `H` is the **joint-space mass matrix in minimal coordinates**, `[ndof, ndof]`. It is
  dense and configuration dependent, and it must stay that way: a double pendulum's H has
  an off-diagonal going as `cos(q2)`. Every bit of that q dependence enters through `J`,
  which is rebuilt each step.

Nothing about `M`'s block structure decouples an articulation.
`tests/test_dynamics_matrix.py` pins `H == Jᵀ blockdiag(I_b) J`, checks a double
pendulum's coupling against the closed form, and cross-checks `½qdᵀHqd` against the
summed spatial kinetic energy.

**The reaction pass has to run before `forward_kinematics(state_out)`.**
`body_qdd` and `body_parent_f` (`icf_warp/reactions.py`) are built from
`joint_S_s`, `body_a_s`, `body_I_s` and `body_v_s` — free-motion outputs taken
at `state_in` — contracted against the step's own `qdd = (v_{n+1} - v_n)/dt`.
`FreeMotion.forward_kinematics` overwrites `joint_S_s` and `body_a_s` as
scratch, and its docstring says so, so moving the `BodyReactions.compute()`
call in `SolverICF.step()` below it silently reports the *next* configuration's
motion subspaces against this step's accelerations. Nothing raises; the numbers
just stop matching `newton.tests.test_parent_force`, which
`tests/test_body_reactions.py` mirrors case for case.

Two things stay out of `body_parent_f` on purpose, both matching SolverMuJoCo
and SolverFeatherstone: **joint actuation** (a backward pass computes those
torques rather than consuming them — they arrive through `qdd`, and adding them
again double-counts) and **armature** (`A = H + diag(joint_armature)` gives a
rotor inertia no body carries). Contacts, by contrast, *are* external and are
subtracted, out of `patch_Gamma_Bcm_W` — the per-patch spatial impulse on body
B about its COM, the same solve output `update_contacts` scatters per pair.

**`State.body_qdd` and `body_parent_f` exist only when they were requested.**
They are Newton *extended* state attributes: `Model.state()` allocates them
after `request_state_attributes`, and leaves them `None` otherwise. Read them
with `getattr(state, name, None)` and gate the launches on the result — never
assume the arrays are there. `mujoco:qfrc_actuator` is the third such
attribute and is deliberately *not* written: it is namespaced to MuJoCo
(`state.mujoco.qfrc_actuator`), and newton's own `tests/test_joint_controllers`
skips its check for any other solver.

**Small clears are launch-bound; group them with `zero_many`.** At these problem sizes a
`wp.array.zero_()` costs a kernel launch (~2.5 us on an RTX 4070) almost regardless of
how few bytes it touches, and a step clears ~20 accumulators. Only group clears that are
already adjacent — moving one across a launch that reads the buffer is a correctness
change, not a perf tweak.

**Free motion computes J and H itself, and that is a measured choice.**
`newton.eval_jacobian` and `eval_mass_matrix` now produce *exactly* ICF's `J` and `H` —
same convention, no permutation, no shift — and
`tests/test_upstream_reuse.py::{test_jacobian_matches_newton_eval_jacobian,test_mass_matrix_matches_newton}`
pin both as straight equalities. They are still not adopted, on measurement
(RTX 4070, 200 reps, buffers preallocated, `icf J+H` = one CRB pass):

| example | dofs/art | icf J+H | upstream J | upstream H | upstream total |
|---|---|---|---|---|---|
| `robot_h1` | 25 | 63 us | 42 us | 1525 us | **1567 us (24.9x)** |
| `robot_anymal_d` | 18 | 62 us | 36 us | 687 us | **723 us (11.6x)** |
| `robot_cartpole` | 3 | 63 us | 23 us | 25 us | **48 us (0.77x)** |

Upstream's `H` is a dense O(nlinks·ndof²) `JᵀMJ` on one thread per articulation, so it
falls off a cliff as DOFs per articulation grow and only wins on tiny articulations,
where ICF's fixed ~62 us is pure launch overhead. Note `eval_jacobian` alone beats the
combined ICF pass — but `J` is not separable here, since CRB produces `J` and `H`
together. ICF also keeps a packed column-major `J` with per-body support spans and
`body_active` masking, where upstream's is padded to `max_links*6 x max_dofs`. Re-run
that benchmark before revisiting.

**Newton `add_body()` implicitly creates a free joint and its own articulation;
`add_link()` does not.** Building an articulated chain with `add_body()` yields double the
expected DOFs. Articulated parts use `add_link()` + explicit joints + `add_articulation()`.

**`joint_target_q` is not indexed like `joint_qd`, so PD targets need a gather.**
Newton indexes joint position targets per joint through `joint_target_q_start`,
parallel to `joint_q`; the ICF kernels index targets by DOF. A joint with more
target slots than DOFs — FREE (7 against 6), BALL (4 against 3), DISTANCE (7
against 6) — therefore shifts every DOF downstream of it, cumulatively, so on a
floating-base humanoid every actuated joint is off by one.
`dof_target_source_index` (`model_types.py`) builds that map straight off
`joint_target_q_start`, the accessor Newton documents as the one solvers should
index targets through, and `gather_dof_targets` applies it — run by
`SolverIntegrateMixin._dof_position_target`. Reading `joint_target_q_start`
rather than reconstructing the offsets is the whole point: the map is a pure
gather, and the solver never needs to know how the array happens to be laid out.
It returns `None` when the map is the identity (a model of 1-DOF joints, or a
single free body) and no gather launches at all. This is an *indexing*
difference, not a convention one — there is no velocity-ordering swap anywhere
in the package, and `joint_target_qd` is DOF-indexed like `joint_qd`.

Targets are authored in the coordinate layout: `run_newton_example.py` sets
`newton.use_coord_layout_targets = True` at import, before any example builds a
model, and `tests/conftest.py` does the same for the suite. Newton reads that
flag inside `ModelBuilder.add_joint`, not at `finalize()`, so setting it later
is silently too late. Most bundled examples already set it themselves; the ones
that do not have no multi-coord joint, so it changes nothing for them.

**Hydroelastic contacts need a tangent, not secant, stiffness.** Newton's SDF pipeline
writes a *secant* stiffness `area*p/(2*depth)` suited to one-shot solvers; ICF's
compliant Hunt & Crossley model needs the *tangent* `k = area*g`. `patches.py`
doubles it (`k_comb = 2*kc`), exact for the linear pressure law with one rigid body.
Getting this wrong makes hydro bodies gain energy and hop rather than settle. This
per-contact `rigid_contact_stiffness` is the *only* stiffness ICF takes from Newton.

**Contact compliance is global; Newton's per-shape `ke`/`kd` are deliberately ignored.**
Do not add a read of `shape_material_ke` — `ModelBuilder.ShapeConfig` defaults to
`ke = 2.5e3` N/m, which combines to `k = 1250` N/m and leaves a 27 kg quadruped resting
53 mm penetrated through 20 mm-radius feet. SolverMuJoCo ignores those same fields (geom
`solref_mode` defaults to `MJCF_DEFAULT`). Friction is the exception and *is* read
per-shape from `shape_material_mu`, as MuJoCo also does.

**The model is not static after construction, and a snapshot of it fails
silently.** Domain randomization writes new values *in place* into the model's
own `wp.array`s and then calls `notify_model_changed`. ICF hands the kernels
those same arrays and re-reads them every step, so `body_mass`, `body_inertia`,
`body_com`, `gravity`, `joint_armature`, `joint_target_ke`/`kd`/`mode`,
`joint_limit_lower`/`upper`/`ke`, `joint_effort_limit`, `joint_velocity_limit`
and `shape_material_mu` are all live with no notify at all. Copying one to the host at construction does
not raise anything — it pins that quantity at its build-time value and quietly
turns randomizing it into a no-op. `_resolve_contact_shape_mu`
(`contact_material.py`) therefore returns `model.shape_material_mu` *itself*,
and only owns its array in the one case an explicit `IcfParams.contact_friction`
overrides a uniformly-authored model. `tests/test_model_changes.py` pins the
aliasing, the liveness of mass/inertia/gravity, and the override's independence.

The exception is the three host booleans in `IcfContactSolve` deciding whether
the per-dof gain/limit/velocity-limit kernel launches at all; they cannot be re-derived on the
device without a launch, so `notify_model_changed(JOINT_DOF_PROPERTIES)` calls
`refresh_dof_constraint_gates()` and pays one synchronization. Structural facts
— joint topology, articulation layout, the collision filtering that sizes the
patch table — are read once and no flag refreshes them; changing those means a
new `SolverICF`.

**Newton spells "unlimited" as `±MAXVAL = ±1e10`, not `±inf`.** `isfinite` is
true for `1e10`, so testing it arms both sides of a limit on every unlimited
dof. That is numerically inert — `vhat` lands around `-1e12` and never triggers —
but it is the predicate the `model_support` refusals key on, so it has to be
right: `model_types.dof_has_authored_limit` is the one spelling, mirrored on the
device as `_LIMIT_SENTINEL` in `kernels_dof.py`. A DISTANCE joint needs a second
rule on top, because `add_joint_distance` documents "no limit if negative" —
its default `(-1.0, 1.0)` is a genuine 1 m ceiling, not a sentinel.

**...and spells "no *velocity* limit" as `1e6`, a third convention.**
`JointDofConfig.velocity_limit` defaults to `1e6`, not `±MAXVAL`, and the USD
importer maps an authored `inf` back onto that same default. Testing a velocity
limit with `LIMIT_SENTINEL` therefore arms it on every unlimited dof in the
model, which is *not* inert: `vhat = -1e6` is a real bound on a real dof, and
the `model_support` refusals would reject every model with a floating base
(`add_joint_free` fills all six dofs with the default).
`model_types.VELOCITY_LIMIT_SENTINEL` / `dof_has_authored_velocity_limit` are
the one spelling, mirrored on the device as `_VELOCITY_LIMIT_SENTINEL`. Note
`0` is *authored* and enforceable — it locks the dof — while a negative `vmax`
has an empty feasible set and is refused.

**A velocity limit reuses the position limit's two half-spaces; it does not get
its own.** `|v| <= vmax` is `vhat_l = vhat_u = -vmax` in the slots
`build_dof_constraints` already fills, so `dof_constraint_terms`,
`kernels_newton.py` and `kernels_linesearch.py` are untouched and the solve
costs nothing extra. Where a dof carries both, each side takes the **larger**
vhat: both are lower bounds on the same scalar, so the max is exactly the
intersection. Do not add a third clique or a `vlimit_*` array pair — it would
put flops in both line-search inner loops to express the same feasible set.
A velocity limit reads no coordinate and no `dt`; only `limit_beta`'s `eps`
enters, through the shared `R`. It has its own host gate
(`model_can_have_velocity_limit_terms`), because a model can have one without
any position limit and the kernel would otherwise never launch. The refusals on
BALL/FREE/DISTANCE are in `model_support.py` alongside the position-limit ones;
FREE has a reason of its own, since Newton documents a FREE joint's `joint_qd`
in the *joint parent* frame while ICF's `v` for a floating base is the COM twist
in *world* axes.

**`joint_damping` and `joint_friction` are not modelled.** Newton carries a
per-dof viscous damping and a Coulomb frictionloss, and SolverMuJoCo applies
both; nothing in `icf_warp/` reads either. (`joint_velocity_limit` *is* modelled
— see the velocity-limit notes above. No upstream solver but kamino consumes it,
so there is no `--solver mujoco` baseline for it, and no bundled example asset
authors one: every one sits at the 1e6 default with the gate off.) Randomizing them is silently a
no-op, and a model authoring them is a standing physics difference against a
MuJoCo baseline. Adding them belongs in `kernels_dof.py` alongside the existing
per-dof gain/limit cliques — damping as a diagonal term, frictionloss as a
regularized-sign constraint — not as a fixup elsewhere.

**Every solver default lives on `IcfParams` (`icf_warp/params.py`) and nowhere
else.** One flat frozen dataclass covering contact law, constraint regularization,
Newton convergence, line search, linear solve and capacity; passed as
`SolverICF(model, params=…)` and varied with `dataclasses.replace`.
`IcfContactPatches` and `IcfContactSolve` take it as a *required* arg precisely so a
second set cannot appear. When you add a parameter, add a field there with units in its
docstring; **do not put a default in a function signature.**

`limit_beta` is the exception to "read at the point of use": it is baked into kernel
codegen as the `_make_icf_kernel_table(limit_beta)` cache key, so a non-default value
builds a fresh Warp module (~50-60 ms, disk-cached) rather than costing anything per
step. That is why the factory takes it as a required argument.

## Tests

`tests/fixtures.py` builds all scenes with `newton.ModelBuilder` and finalizes them to a
Newton `Model` — the same object `SolverICF` takes in production, since nothing converts
a model. `Scene` carries that model with its `newton.State` and `newton.Control`, and
tests that drive `FreeMotion`/`IcfContactPatches` directly hand over those same objects
— there is no bundle to build and nothing to bypass, since the stages take exactly what
`SolverICF.step()` gets.
`Scene.collision_pipeline()` returns a `newton.CollisionPipeline` over that
model — tests that need real contacts drive it and read `last_patch_result` /
`last_solve_result` straight off the `SolverICF`. `make_contacts` builds a real
`newton.Contacts` for tests that need a known contact set instead. There is no YAML
scene loader.

There is no second implementation of the ICF math to compare against.
`tests/test_icf_math.py` instead checks the derivative relationships the Newton loop
relies on — `grad == d(cost)/dv`, `H == d(grad)/dv`, `H` symmetric positive definite — by
finite-differencing the kernels' own output, and cross-checks the packed Hessian
contraction against the dense per-entry accumulation.

`tests/test_model_support.py` covers what `SolverICF` refuses to construct at
all. Its negative cases carry as much weight as its positive ones: a standalone
root and an in-tree FIXED joint both look like a loop closure under the wrong
criterion, and `pendulum_pd` anchors itself to the world with exactly the second
one.

No test file imports another; shared helpers live in `tests/fixtures.py`. The `sys.path`
insertion in `tests/conftest.py` is what makes `fixtures` importable from any cwd.

An example that runs clean but misses its own `test_final()` tolerance is not
automatically an ICF defect. Those tolerances are calibrated against Newton's solvers,
and ICF is a *compliant* contact model, so bodies rest slightly penetrated. Re-run with
`--solver mujoco` before treating one as a defect; some (e.g. `basic_pendulum`) fail
there too.
