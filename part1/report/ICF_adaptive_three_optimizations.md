# ICF adaptive on the GPU: the three optimizations that belong to the adaptive march

Written 2026-09-08 from `icf_warp_adaptive` (branch `perf/contact-solve`, head `0fca334`), `newton-adaptive` (branch `parity/icf-march`) and the IsaacLab fork (branch `develop`). The full inventory of every optimization in the solver is in the companion document, `ICF_adaptive_optimizations`. This one covers only the three that exist because worlds march on their own clocks; everything else (graph capture, block assembly, sparse Cholesky, the exact line search) serves the fixed step solver just as much.

Pseudocode follows the conventions of Cormen, Leiserson, Rivest and Stein and of the LaTeX algorithmic package: an Input and Output line, numbered statements, `for ... do` / `end for`, `if ... then` / `else` / `end if`, `while ... do` / `end while`, `return`, and comments introduced by ▷. One addition for GPU code: `for each w in parallel do` is one kernel launch with one thread per world (or per shape, or per coordinate). Every algorithm here transcribes a kernel or a launch sequence that exists in the code; the file and line are given after each one.

## The frame: one march iteration

All three optimizations sit inside one lockstep iteration of the march. Every world carries its own clock t[w], its boundary T[w] (the control step, 1/90 s in the campaign), and its ideal step h*[w]. An iteration stages a step per world, evaluates one full step and two half steps from the committed state, estimates the error from the disagreement between them, and accepts or rejects per world. The loop runs until no world is short of its boundary.

```
Algorithm 1  MarchIteration                     one lockstep iteration over W worlds
Input:  committed state (q_cur, v_cur) per world; clocks t[w], T[w]; ideal step h*[w];
        tolerance tol; floor dt_min; ceiling dt_max; seed dt_seed
Output: updated (q_cur, v_cur), t[w], h*[w]; flags accepted[w], diverged[w]; gate unfinished
 1: for each world w in parallel do                       ▷ kernel _stage_dt
 2:     remaining <- T[w] - t[w]
 3:     if remaining <= 0 then                             ▷ this world is finished
 4:         done[w] <- 1;  active[w] <- 0;  dt[w] <- dt_seed    ▷ benign nonzero dt, never committed
 5:     else
 6:         done[w] <- 0;  active[w] <- 1
 7:         h <- clamp(h*[w], dt_min, dt_max)
 8:         if h > remaining then h <- remaining; limited[w] <- 1 else limited[w] <- 0 end if
 9:         dt[w] <- h
10:     end if
11: end for
12: Collide(x_n, mask = active)                           ▷ Algorithm 2
13: P <- BuildPatches(x_n, contacts, dt)                   ▷ pools, Jacobians, dynamics matrix, residual
14: x_full <- Solve(P, seed v <- v_n, dt, active)          ▷ Algorithm 3
15: RefreshMomentum(P, dt / 2)                             ▷ Algorithm 4: no second patch build
16: x_half <- Solve(P, seed v <- (v_n + v_full) / 2, dt / 2, active)
17: Collide(x_half, mask = active)                        ▷ Algorithm 2
18: P' <- BuildPatches(x_half, contacts, dt / 2)
19: x_soln <- Solve(P', seed v <- v_full, dt / 2, active)
20: for each world w in parallel do                       ▷ kernel _error_norm
21:     if solve_failed[w] then err[w] <- SENTINEL          ▷ 1e10: a blow-up, not a measurement
22:     else if any coordinate of q_soln[w], q_full[w] or v_soln[w] is not finite then err[w] <- SENTINEL
23:     else err[w] <- max over i of |q_soln[w, i] - q_full[w, i]|
24:     end if
25: end for
26: AdaptAndCommit(err, dt, limited, done)                  ▷ Algorithm 5
27: unfinished <- 0
28: for each world w in parallel do
29:     if t[w] < T[w] then AtomicAdd(unfinished, 1) end if
30: end for
31: return unfinished                                     ▷ the loop gate, refreshed last
```

Source: `icf_warp/solver_adaptive.py`, `_march_body` at lines 603 to 768, `_stage_dt` at 81 to 121, `_error_norm` at 157 to 205, `_march_status` at 331 to 340.

Three things in this frame are adaptive specific and are what the rest of the document details: the `active` mask that lines 12, 14, 16, 17 and 19 receive (optimization 1), the fact that line 15 is a single launch rather than a second patch build, together with the three seeds on lines 14, 16 and 19 (optimization 2), and what Algorithm 5 does with a world whose error is a sentinel (optimization 3).

## Optimization 1: finished worlds drop out of everything

### The problem

Worlds reach their boundary at different times. In lockstep the batch keeps iterating until its slowest world lands, so the tail of every boundary is a few stiff worlds carried by thousands of idle ones. On the Part 1 clutter batch half the worlds are finished by march iteration 92 of about 112 (commit `b2e26f4`). Without masking, every idle world still ran two geometry queries and three full convex solves per iteration, all of it discarded by the commit mask.

### How it works

A finished world is given a benign nonzero step (Algorithm 1, line 4: a zero step would put 1 / dt squared into the near rigid limit stiffness) and its participation flag is cleared. That one flag is consumed in two places.

The collision pipeline takes it as a per world mask. Shapes owned by a masked world emit an inverted bounding box, whose lower corner is above its upper corner, and skip their geometry entirely; the broad phase, unchanged, finds nothing overlapping such a box, so the narrow phase never sees the world. Shapes in the global world, such as a shared ground plane, always participate because they must pair with every unmasked world's shapes.

```
Algorithm 2  Collide                            per world participation mask
Input:  state x; shapes s with owning world s.world (-1 = global); mask active[w]
Output: candidate pairs and contacts for unmasked worlds only
 1: for each shape s in parallel do                       ▷ kernel compute_shape_aabbs_masked
 2:     if s = 0 then zero the contact counters and the pair count end if   ▷ thread 0, fused
 3:     if s.world >= 0 and active[s.world] = 0 then
 4:         lower[s] <- (+S, +S, +S);  upper[s] <- (-S, -S, -S)   ▷ inverted box overlaps nothing
 5:         continue                                       ▷ no transform, no geometry
 6:     end if
 7:     lower[s], upper[s] <- world-space bounds of s at x
 8: end for
 9: broad phase over (lower, upper), unchanged: masked worlds contribute no candidate pair
10: narrow phase over the candidate pairs, unchanged
11: return contacts                                       ▷ holds only the unmasked worlds' contacts
```

Source: `newton/_src/sim/collide.py`, `compute_shape_aabbs_masked` at lines 319 to 361, dispatch at 1534 to 1590; the adaptive solver passes the mask at `solver_adaptive.py` lines 634 to 642 and 681 to 685. The boundary close readout query (after the march) is always unmasked, so the sensor facing contact set covers every world.

The inner solve takes the same flag. Before the Newton loop starts, a masked world is marked converged and inactive; every kernel in the loop already returns at once for an inactive world (that is how converged worlds drop out in the fixed step solver too), so assembly, factorization and line search skip it at unchanged launch shapes. Active worlds are untouched, so their solve is bit for bit what it was.

```
Algorithm 3  Solve                              one convex solve with march-level dropout
Input:  patch build P; residual r; step dt[w]; seed velocity v0; mask active[w]
Output: velocity v per world; converged[w]; solve_failed[w]
 1: v <- v0                                              ▷ unconditional copy into the warm-start vector
 2: for each world w in parallel do                       ▷ kernel deactivate_masked_worlds
 3:     if active[w] = 0 then newton_active[w] <- 0; converged[w] <- 1 end if
 4: end for
 5: evaluate cost and gradient at v for every world with newton_active[w] = 1
 6: n_active <- number of worlds with newton_active[w] = 1
 7: while n_active > 0 do                                  ▷ graph-conditional loop, fixed launch shapes
 8:     for each world w in parallel do
 9:         if newton_active[w] = 0 then continue end if    ▷ every kernel below returns at once
10:         assemble the scaled Hessian; factor; solve for the direction dv
11:         alpha <- exact line search along dv
12:         v <- v + alpha dv; evaluate cost and gradient
13:         if the three-way stop test holds then converged[w] <- 1; newton_active[w] <- 0 end if
14:     end for
15:     n_active <- number of worlds with newton_active[w] = 1
16: end while
17: for each world w in parallel do                       ▷ kernel _fold_solve_failure
18:     if converged[w] = 0 then solve_failed[w] <- 1 end if
19: end for
20: return v, converged, solve_failed
```

Source: `icf_warp/kernels_newton.py`, `deactivate_masked_worlds` at lines 94 to 109, launched from `icf_warp/solve.py` at 1490 to 1499; the world mask arrives from `solver_adaptive.py` line 583; `_fold_solve_failure` at `solver_adaptive.py` 134 to 154.

### What it does not change

Nothing a masked world computes is ever committed: Algorithm 5 returns `accepted[w] <- false` for a done world before it looks at the error, and the world's clock is already at its boundary. The masking only removes discarded work.

### Measured effect

With this in place, idle worlds became nearly free, which is why the later two phase compaction of the march (opt in, `ICF_MARCH_COMPACT=1`), which additionally shrinks the launch grid to the still marching worlds, returned only about 5 percent on the clutter bench at 8192 worlds (`icf_warp_adaptive/CLAUDE.md`; commit `0892f58` measured a settled boundary at about 52 iterations with 73 percent of them in the narrow phase). The masked queries matter most on the training scenes, where the narrow phase is the largest cost line: 84.5 percent of GPU time on a grasp heavy march at 1024 envs (`DEVIATIONS.md`, entry 4).

## Optimization 2: the step-doubling triple shares its work

### The problem

Step doubling evaluates three convex solves per iteration from the same state: one full step and two half steps. Done naively, each solve rebuilds the contact patches, the body Jacobians and the dynamics matrix, and starts its Newton iteration cold. That is three geometry builds and three cold solves per iteration.

### How it works

The contact patches, the Jacobians and the dynamics matrix depend on the state, not on the step. The full step and the first half step start from the same state, so the first half step reuses the full step's build. The only free motion quantity that depends on the step is the momentum residual, so that alone is rebuilt, in one launch.

```
Algorithm 4  RefreshMomentum                    the first half step's only rebuild
Input:  dynamics matrix A per articulation (state dependent, unchanged); armature; generalized
        force tau (unchanged); seed velocity v_n; new step dt'
Output: momentum residual r for the half step
 1: for each articulation a and each dof i of a in parallel do
 2:     r[i] <- sum over j of A_a[i, j] v_n[j] + armature[i] v_n[i] + dt' tau[i]
 3: end for
 4: return r                                              ▷ pools, Jacobians, A and tau are reused as they stand
```

Source: `icf_warp/free_motion.py`, `refresh_momentum` at lines 1316 to 1342; the reuse is the `pr = pr_full` argument at `solver_adaptive.py` lines 560 to 575 and 661 to 673. The second half step starts from a different state, the end of the first half step, so it does get its own query and build (Algorithm 1, lines 17 and 18).

The three solves are also warm started from each other, following CENIC section VI-A: the full step from the committed velocity, the first half step from the mean of the committed and full step velocities, the second half step from the full step's velocity (Algorithm 1, lines 14, 16 and 19). Each seed is an unconditional full copy into the solver's warm start vector. That detail is load bearing: the solver's warm start vector is never cleared between solves, so without the copy a rejected attempt's terminal velocity would seed the next attempt and the two half steps would stop being an independent estimate of the full step's truncation error. The free fall closed form pins this: the estimated error matches dt squared times g over 4 to a ratio of 1.0008 (commit `2afc0ca`).

Rejection is a data branch rather than control flow. The three solutions live in scratch states; a rejected world simply keeps its committed state (Algorithm 5, lines 23 to 26), so no launch is skipped or shaped by the outcome.

### Measured effect

Two geometry builds per iteration instead of three, bit equal on the pinned trajectories (commit `9cb76e6`). The warm start chain is what keeps a march solve at about one Newton iteration: mean 1.08 per inner solve on the slide scene, maximum 10, with 0.17 line search iterations per solve (commit `17cf087`); on the brick stacking example a warm start takes 1.88 iterations per step against 2.38 cold and 1.23 ms against 1.55 (`icf_warp_adaptive/CLAUDE.md`).

## Optimization 3: the batch tail is bounded per world

### The problem

In lockstep every world pays the slowest world's march. A world whose state has gone non finite produces a non finite error at any step size, so shrinking cannot recover it; without an exit its only escape is exhaustion at `max_substeps`, 256 attempts, and it takes that exit at every boundary until the episode level termination resets it. Every other world in the batch marches alongside it, in masked launches, for the full depth. One dead world out of 2048 turned a 3 attempt boundary into a 256 attempt one.

### How it works

Every failure is handled per world, on the device, inside the same controller kernel, and reaches the training loop without a host synchronization.

A failed inner solve does not abort anything: its world's error is forced to the sentinel (Algorithm 1, line 21), so the ordinary rule rejects the attempt and retries smaller with no special path. A non finite error on a step that has already shrunk to a thousandth of the seed proves the world is dead: it latches `diverged`, freezes the last committed finite state and snaps its clock to the boundary, all before the step size rule runs. A world that had to sit at the step floor commits with the accuracy guarantee suspended, but its next step is still sized by the rule so it lifts off the floor once the difficulty passes; pinning it to the floor is the known permanent collapse. The exhaustion cap is applied last, after the accept or reject, so it always wins.

```
Algorithm 5  AdaptAndCommit                     Drake step-size rule at order 2, per world
Input:  err[w]; dt[w]; limited[w]; done[w]; tol; floor dt_min; seed dt_seed; cap max_substeps
Output: accepted[w]; diverged[w]; t[w]; h*[w]; committed (q_cur, v_cur)
 1: for each world w in parallel do                       ▷ kernel _adapt_dt
 2:     if done[w] = 1 then accepted[w] <- false; continue end if
 3:     finite <- err[w] < 1e9
 4:     at_floor <- dt_min > 0 and dt[w] <= 1.001 dt_min
 5:     if not finite and dt[w] <= 1e-3 dt_seed then       ▷ floorless sanity exit
 6:         diverged[w] <- true; accepted[w] <- false; t[w] <- T[w]; h*[w] <- dt_seed; continue
 7:     end if
 8:     h_new <- 0.9 dt[w] sqrt(tol / max(err[w], 1e-30))
 9:     if 0.9 dt[w] < h_new < 1.2 dt[w] then h_new <- dt[w] end if        ▷ deadband hysteresis
10:     h_new <- clamp(h_new, 0.1 dt[w], 5 dt[w])
11:     accept <- finite and (err[w] <= tol or h_new >= dt[w])
12:     if at_floor and finite then accept <- true end if   ▷ floor: commit, guarantee suspended
13:     if at_floor and not finite then
14:         diverged[w] <- true; accepted[w] <- false; t[w] <- T[w]; h*[w] <- dt_min; continue
15:     end if
16:     substeps[w] <- substeps[w] + 1
17:     if accept then
18:         accepted[w] <- true; t[w] <- t[w] + dt[w]; last_dt[w] <- dt[w]
19:         if limited[w] = 0 then h*[w] <- h_new end if    ▷ a sliver step never resizes
20:     else
21:         accepted[w] <- false; h*[w] <- h_new
22:     end if
23:     if substeps[w] >= max_substeps and t[w] < T[w] then  ▷ exhaustion, applied last
24:         diverged[w] <- true; t[w] <- T[w]
25:     end if
26: end for
27: for each world w and coordinate i in parallel do       ▷ kernel _commit
28:     if accepted[w] then q_cur[w, i] <- q_soln[w, i]; v_cur[w, i] <- v_soln[w, i] end if
29: end for
```

Source: `icf_warp/solver_adaptive.py`, `_adapt_dt` at lines 208 to 307, `_commit` at 310 to 329, constants at 47 to 62.

The diverged bit then has to reach the environment without a host read, because the whole boundary is inside a recorded graph. The Isaac Lab backend keeps a persistent per world mask that the physics termination term consumes; the solver's transient latch is ORed into it after every boundary, the environment resets the worlds it flags, and the reset clears their bits. A latched world holds its last committed finite state with its clock at the boundary, so no state space check could detect it; the mask is the only signal.

```
Algorithm 6  LatchToTermination                 the diverged bit reaches the environment
Input:  transient diverged[w] from the march; persistent pending[w]; the environment's reset set R
Output: pending[w] as read by the termination term
 1: for each world w in parallel do                       ▷ after every boundary, on the device
 2:     pending[w] <- pending[w] or diverged[w]
 3: end for
 4: the termination term reads pending as a zero-copy tensor view; flagged worlds join R
 5: for each world w in R in parallel do                   ▷ at reset
 6:     pending[w] <- false;  re-seed the world's controller state and clock
 7: end for
```

Source: `IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/mjwarp_manager.py`, `_accumulate_diverged_pending` at lines 211 to 221, `_clear_diverged_pending` at 294 to 304, `get_diverged_env_mask` at 1179 to 1206; the fixed step ICF arm gets the same pathway from `_latch_icf_solve_failure` at 252 to 274, with a different trigger point, since the fixed arm has no retry and latches on the first failed solve.

### Measured effect

The sanity exit bounds a dead world's cost at a handful of attempts instead of 256 per boundary, and it fires on non finite error only, so a finite world that is merely difficult keeps the paper's error control intact (`DEVIATIONS.md`, entry 6; `tests/test_adaptive_icf.py`, `test_nonfinite_state_diverges_in_bounded_iterations` asserts at most 16 march iterations). The measured behavior the exit was written against: divergence terminations in the adaptive slide jumped from 0 to 11 to 19 percent of episodes at iteration 102 to 110 under a PI step size variant of this controller, which was reverted for it (commit `b8e286a`); with the current rule those episodes end at the next termination evaluation instead of stalling the batch.

## Where to look

| algorithm | file |
|---|---|
| 1, 5, and the seeds of 2 | icf_warp_adaptive/icf_warp/solver_adaptive.py |
| 2 | newton-adaptive/newton/_src/sim/collide.py |
| 3 | icf_warp_adaptive/icf_warp/kernels_newton.py, solve.py |
| 4 | icf_warp_adaptive/icf_warp/free_motion.py |
| 6 | IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/mjwarp_manager.py |
| the deviations from the paper, with measurements | icf_warp_adaptive/DEVIATIONS.md |
