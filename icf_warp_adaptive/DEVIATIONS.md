# Active deviations of SolverICFAdaptive from CENIC (arXiv:2511.08771)

Every entry below is live in the DEFAULT configuration — the one every paper
run uses. Conformance is not listed (the position-only L∞ norm with S = I,
first-order step-doubling, the two geometry queries per attempted step, the
lagged friction variant, implicit PD, and the §V-F controller constants are
all the paper's). Non-default env-var modes and the resolved-to-conformance
history live in git history, not here.

## 1. Per-world δt, a step floor, and a march-iteration cap

Paper: one scene, one δt, Algorithm 1 takes δt_max and no floor. Here: every
world carries its own δt/clock pair (no cross-world reduction anywhere — one
world's transition never depends on another's), plus `dt_inner_min` (a step
at the floor commits if finite, with the accuracy guarantee suspended and the
floor fraction tracked) and `max_substeps` (exhaustion latches the per-world
`diverged` flag, freezes the last committed state and snaps the clock to the
boundary — the consumer resets that world).

Why: GPU batching across ≥1000 envs; the wall-time bound is constructed, not
hoped for. The floor semantics degrade to fixed-step ICF exactly as the
paper's own fixed-step mode does.

Measurement: `tests/test_adaptive_icf.py::test_floor_commits_without_divergence`
and `test_exhaustion_latches_diverged_and_freezes`.

## 2. The first attempt seeds from `dt_inner_init`, not k_Init·δt_max

Paper: δt ← k_Init·δt_max once at t = 0. Here: the first attempt uses
`dt_inner_init` verbatim — the IsaacLab manager passes the fixed arm's step
(= the boundary), so a fresh world's first attempt is exactly one fixed step.
δt is carried across boundaries via ideal_dt, so the difference affects only
the first boundary's transient; the controller resizes from the first error
estimate.

## 3. Fixed inner-solve tolerance instead of §VI-B adaptive convergence

Paper: ε_tol = max(κ·ε_acc, 1e-8), κ = 1e-3, plus the Newton-convergence
criterion (33). Here: `IcfParams.newton_tolerance` (default 1e-5) applies
unchanged to every eval — tighter than the paper's criterion at ε_acc = 1e-3.

Why: conservative — it can cost speed, never accuracy; ICF's Newton loop and
convergence criteria are the fixed arm's, shared verbatim between the arms.

Measurement: PENDING (a wall-time comparison with the adaptive criterion is a
performance change and clears the change protocol first).

## 4. §VI-C Hessian reuse and §VI-D cubic linesearch initialization: omitted

Paper: reuse factorizations across iterations/solves/steps with the (35)
refactorization predictor (N = 10); initialize the linesearch from a cubic
model. Here: neither — every Newton iteration factorizes (the fixed arm's
behavior), and ICF's exact linesearch keeps its own initialization.

Measurement (closes the question): a CUDA kernel-activity decomposition of a
grasp-heavy march at 1024 envs (probe_march_cost.py, model_100 policy) puts
Cholesky factorization at 0.3% of GPU time and the exact linesearch at 1.2%;
narrow-phase collision is 84.5%. Hessian reuse would trade the paper's 6-10x
iteration growth for a share of 0.3% — permanently not worth it on this
scene. The omission stands as measured-unnecessary, not as debt.

## 5. Query masking and query count around the paper's two-per-attempt

Paper: §V-A runs two geometry queries per attempted step (x^n, x^{n+1/2}),
implicitly for the one system being integrated. The default march runs those
same two queries, with three batched-setting differences, all cost-side:

- Worlds already at the control boundary are masked out of the mid-march
  queries (`world_mask` on Newton's `CollisionPipeline.collide`); their solve
  inputs are discarded by the commit mask regardless, and the boundary-close
  readout query is always full, so the sensor-facing contact set covers every
  world. No committed number changes for any still-marching world.
- A REJECTED attempt re-queries x^n redundantly (the state did not move); the
  paper reuses the x^n query across retries. A data-dependent skip cannot
  live inside the recorded graph. Cost only.
- One extra query per boundary feeds the sensor-facing readout solve; it is
  not part of the stepping scheme.

## 6. Floorless divergence sanity exit

Paper: Algorithm 1 rejects a non-converged/non-finite attempt and retries
smaller, with no minimum step and no explicit handling for a state that is
already non-finite. Drake's IntegratorBase throws once the working minimum
step is violated.

What we do: a world whose error estimate is non-finite AND whose step has
already shrunk to 1e-3 of the boundary seed latches `diverged` immediately,
freezing its last committed finite state and snapping its clock to the
boundary — the same latch-and-freeze the exhaustion path performs at
`max_substeps`. Rationale: a non-finite STATE yields a non-finite error at
any step size, so retrying smaller cannot recover it; without a floor the
only exit was exhaustion, and in a lockstep batch every world pays the dead
world's full `max_substeps` march every boundary until the episode-level
termination resets it. Finite-error worlds keep the paper's semantics
unchanged. Pinned by
`tests/test_adaptive_icf.py::test_nonfinite_state_diverges_in_bounded_iterations`.
