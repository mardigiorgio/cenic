# How ICF adaptive runs on the GPU: the optimization techniques and how they work

Written 2026-09-08 from the code on `icf_warp_adaptive` (branch `perf/contact-solve`, head `0fca334`), `newton-adaptive` (branch `parity/icf-march`, head `e37f56bc`) and the IsaacLab fork (branch `develop`). Every number in this document is quoted with the commit, file or probe that produced it and the date it was measured. Numbers are what the instrument reported on the day; none of them has been re-measured for this document.

## 1. What had to be optimized, and against what

The solver is ICF (Irrotational Contact Fields), a convex contact model solved by Newton's method per world, wrapped in a CENIC style adaptive integrator: each world advances between fixed control boundaries with its own inner time step, chosen by step doubling with an error controller. Thousands of worlds march in lockstep on one GPU. Two separate cost models drove the work, and the techniques divide accordingly.

The Part 1 benchmark (twenty free bodies in a bin, 8192 worlds) is dominated by per world linear algebra. Before the work, roughly 78 percent of the solve was Hessian assembly over a 120 by 120 matrix that is almost entirely structural zeros (commit `36b8045`), and the 8192 world scene took 245 s against 119.6 s for the Drake CENIC reference on a 128 core CPU (session notes, 2026-09-03). After the work the same protocol runs in 73.5 s at 8192 worlds and 137.2 s at 16384 (commit `0fca334`, 2026-09-03), below the CPU at both sizes, with the GPU's marginal cost per added world at 8.4 to 9 ms against the CPU's 14 ms.

The Part 2 training scenes (one Trossen arm, a mug, a table) have a different profile. A kernel decomposition of a grasp heavy march at 2048 envs (`IsaacLab/scripts/probes/probe_march_cost.py`, 2026-09-03) put collision at 32.5 percent (the mesh triangle kernel alone 23.7), the ICF solve at about 30 (patch evaluation 6.9, line search 7.2, gradient 3.5, Hessian 3.0, Cholesky 2.4), free motion 6.4, integration 4.1, and 17 percent in four prefix scans that ran over buffer capacity instead of live demand. On a grasp heavy march at 1024 envs the narrow phase reached 84.5 percent of GPU time with the Cholesky at 0.3 (`icf_warp_adaptive/DEVIATIONS.md`, entry 4). Convergence effort is not the problem there: the slide scene needs a mean of 1.08 Newton iterations per inner solve, at most 10, with 0.17 line search iterations per solve (commit `17cf087`). What remains is fixed per solve pipeline work multiplied by march depth and batch width.

So the techniques fall into four families: make the whole march a recorded CUDA graph with no host round trips; make work scale with live demand rather than capacity or batch width; make each world's Newton solve cheap on a GPU; and keep failure per world and bounded so one bad world cannot stall the batch.

## 2. The march as one recorded CUDA graph

### 2.1 A data dependent loop without host reads

A step doubling march does not know in advance how many iterations a boundary takes. The naive loop reads a flag from the device each iteration to decide whether to continue, which costs a synchronization per iteration and makes CUDA graph capture impossible. The march instead runs under `wp.capture_while` on a one element device counter (`icf_warp/solver_adaptive.py:865-892`). The body of the loop is launch only. The last thing the body does is refresh that gate by counting unfinished worlds with an atomic add (`_march_status`, `solver_adaptive.py:331-340`), so the loop exits in the iteration after the final world lands on its boundary. When an outer capture is active the loop records as a conditional graph node; otherwise the same code runs eagerly. There is one code path for both, and a test pins that the captured march matches the eager one bit for bit over 21 boundaries (`tests/test_adaptive_icf.py:245-274`).

The Newton loop inside each solve uses the same construction: `wp.capture_while` on a device `active_count` that the convergence kernel re-increments for every still active world (`icf_warp/solve.py:1304-1313`). Launch dimensions never change. Every kernel in the loop takes a per world active mask and returns early for converged worlds, so a converged world drops out of the arithmetic without changing any launch shape.

### 2.2 Counters on the device

Any Python side counter freezes under graph replay, because the graph records once and replays without re-entering Python. Every cumulative count the march keeps (iterations, boundaries, wide and narrow phase iterations, inner solve failures) is a device array bumped by a kernel (`solver_adaptive.py:474-480`, `:342-346`). Host transfers exist only in `status_summary()` and `cumulative_substeps()`, which are documented as out of loop readouts. The census of inner solve effort rides on a kernel that already runs once per solve, so it adds no launch (commit `17cf087`).

### 2.3 Nothing allocates inside the loop

A CUDA conditional body graph may not contain an allocation node. Three things in the collision pipeline used to allocate per call and each had to be replaced.

The prefix scans in the narrow phase called `wp.utils.array_scan`, which allocates temporary device memory. `newton/_src/geometry/capture_safe_scan.py` replaces it with three fixed size kernels: a per chunk reduction, a serial exclusive scan over the small chunk sums, and a per chunk emit, with scratch cached per device and chunk count (chunk size 256). Integer arithmetic, so the output is byte identical to the scan it replaced (commit `45e07db2`). Callers run one eager pass before recording so the cache is warm.

Zero size placeholder arrays for optional broad phase inputs were created fresh per launch; they are now created once and cached on the instance (`broad_phase_sap.py:660-681`, `narrow_phase.py:2093-2101`). The sweep and prune cumulative sum has its own instance owned scratch sized at construction (`broad_phase_sap.py:750-772`).

On the ICF side nothing allocates per step by design, which is why the IsaacLab manager can capture both ICF arms at the manager level (section 8.4).

### 2.4 Warm up outside the capture window, garbage collection paused inside it

Kernel modules load lazily and caches fill on first use, so the manager runs one eager simulation step before recording and synchronizes the device (`isaaclab_newton/physics/newton_manager.py:2173-2181`). It also disables Python's garbage collector for the capture window and afterwards collects generation 0 only (`newton_manager.py:38-67`): a collection during capture can free an array allocated earlier in the capture, and Warp then inserts a free node into the conditional body with dependencies on the parent graph, which fails with a sticky CUDA error. A capture failure falls back to eager execution with a warning rather than aborting the run.

## 3. Work that scales with live demand, not capacity or batch width

### 3.1 Bounded prefix scans

The mesh to mesh and mesh to plane block offset scans ran over the entire candidate pair capacity on every collision query, although their consumers read only the first `pair_count + 1` slots. On the training scene, which has no plane, the mesh to plane scans were pure waste: two scans over 477,185 slots per query with a live count of zero (probe notes, 2026-09-03). The capture safe scan now takes a device side count and computes the effective chunk count on the device, so chunks past the bound return immediately (`capture_safe_scan.py:38-42`, call sites in `sdf_contact.py:914-947` and `narrow_phase.py:1077-1109`). Slots inside the bound receive exactly the full scan's values, since a prefix sum depends only on earlier elements. Pinned by `newton/tests/test_capture_safe_scan.py` over sizes 1 to 70,000 (commit `95334dcf`). Effect on the training step: 1021.6 to 872.7 ms per three control steps (14.6 percent), and a training iteration from a mean of 7.58 s to 6.48 s in an eight iteration A/B at 2048 envs (session notes, 2026-09-03).

### 3.2 Masked collision for finished worlds

In a step doubling march the tail of every boundary is a handful of stiff worlds out of thousands, and each march iteration runs two geometry queries. `CollisionPipeline.collide` takes a per world mask (`newton/_src/sim/collide.py:319-361`): shapes of masked worlds emit an inverted sentinel bounding box and skip all geometry, so the broad phase produces no candidate pairs for them; shapes in the global world (a shared ground plane) always participate. The adaptive solver passes its active mask to both mid march queries (`solver_adaptive.py:634-642`, `:681-685`), detecting support at attach time and degrading to a full query on an older Newton. The boundary close query is always full, so the sensor facing contact set covers every world. No committed number changes for any still marching world, because a finished world's evaluation is discarded by the commit mask regardless.

A rejected attempt still re-queries geometry at the unchanged state. The paper reuses that query across retries; a data dependent skip cannot live inside a recorded graph, so the redundant query is an accepted cost (`DEVIATIONS.md`, entry on query cadence).

### 3.3 Done world dropout inside the Newton loop

A world that has reached its boundary still sits in the batched solve. Its step is given a benign nonzero dt (a zero dt would put 1/dt squared into the near rigid limit stiffness), its active flag is cleared, and `deactivate_masked_worlds` starts it converged and inactive in the Newton loop (`kernels_newton.py:94-109`, wired at `solve.py:1490-1499`). Every masked kernel then skips its assembly, factorization and line search, at a fixed launch shape. Active worlds are untouched, so their solve is bit for bit what it was. On the clutter batch half the worlds finish by march iteration 92 of about 112 (commit `b2e26f4`).

### 3.4 One patch build for the full step and the first half step

Each march iteration solves the full step from the current state and two half steps. The contact patches, Jacobians and dynamics matrix depend on the state, not on dt, so the first half step reuses the full step's build and refreshes only the momentum residual, one launch (`solver_adaptive.py:560-575`, `free_motion.py:1316-1324`). This cut one of three patch builds per iteration, bit equal on the pinned trajectories (commit `9cb76e6`).

### 3.5 The unscaled Hessian is not published during the march

Nothing in the march reads the unscaled Hessian; the boundary readout solve publishes it for results and tests. With `emit_hessian` off during the march (`solver_adaptive.py:878-880`) and the block sparse factorization reading only the blocks its mask marks, the N by N base pass that wrote every entry of the scaled matrix was work nobody read, and is skipped (`solve.py:655-664`, commit `8552b4d`). This single change took the 8192 world wall from 132.4 to 115.3 s and was the first measurement below the CPU reference.

### 3.6 Two phase compaction of the march tail

Even with dropout, masked kernels still launch at full width; a done world's threads schedule and exit. An opt in two phase march (`ICF_MARCH_COMPACT=1`) runs the wide loop until the number of unfinished worlds falls below a cap, then compacts the still marching world indices into a dense list and runs a narrow loop over it at a fixed width of W/4 (`solver_adaptive.py:481-503`, `:770-833`). The list is built by atomic append, so its order is nondeterministic, but every consumer writes world private rows indexed through the list, so order cannot perturb a result. Each hot kernel has a compact twin that reads `env = active_map[raw]` (fourteen of them, `kernels_newton.py`, `kernels_linesearch.py`, `blocked_cholesky.py`); the full width kernels stay byte for byte, which is why the feature is off by default and off in training.

Measured on the clutter bench at 8192 worlds: a settled boundary runs about 52 iterations with 73 percent of them narrow, while the first boundaries from rest run about 120 iterations with 18 percent narrow (commit `0892f58`); the whole feature is worth about 5 percent (`icf_warp_adaptive/CLAUDE.md`). The early projection of a two times gain assumed unmasked cost and was wrong: dropout had already made inactive worlds nearly free.

## 4. The per world Newton solve

### 4.1 Warm start is the state itself

The solution vector `v_flat` is at once the previous step's answer, the integrator's input and the next solve's first iterate. It is never cleared, so there is no seeding kernel and no flag (`solve.py:342-345`). Measured on the brick stacking example: 1.88 Newton iterations per step warm against 2.38 cold, 1.23 ms per step against 1.55 (`icf_warp_adaptive/CLAUDE.md`). The march seeds its three solves deliberately: the full step from the current velocity, the first half step from the mean of current and full step velocities, the second half from the full step (CENIC section VI-A), and every seed is an unconditional full copy so a rejected attempt's terminal velocity can never leak into the next attempt, the property that keeps the Richardson pair a truncation error estimate (`solver_adaptive.py:20-22`).

### 4.2 A stop test that works at the float32 floor

In float32 the scaled gradient of a stiff problem bottoms out near machine epsilon times the problem scale, so a pure gradient test never fires and the loop burns to its iteration cap. The solver uses one threshold, epsilon times the larger of 1 and the scaled residual norm, against three quantities: the scaled gradient, the square root of twice the cost decrease, and the scaled step (`kernels_newton.py:245-343`). The cost test is written squared to avoid a square root and requires a non negative decrease so an uphill float32 line search cannot read as convergence. The same kernel closes the previous iteration's counters and tests convergence, one launch (`kernels_newton.py:264-268`). The default tolerance of 1e-5 is documented as the float32 floor, below which iterations buy nothing (`params.py:201-205`).

### 4.3 Symmetric Jacobi rescaling, a relative shift, and a fallback

The Hessian mixes an articulated mass matrix whose lightest degrees of freedom weigh 1e-6 with contact entries near 1e4. A float32 Cholesky pivot goes negative and the tile factorization returns NaN, which is unrecoverable because NaN fails every comparison and the convergence test never fires again. The solver factors the symmetrically scaled matrix `S H S` with `S = diag(1 / sqrt(H_ii))`, which is an exact change of variables, not a regularization: solving the scaled system and rescaling the answer gives the same direction (`linalg.py:38-53`). The diagonal is recomputed once ahead of the assembly, one N-th of the contraction (`linalg.py:97-136`), and the scaled copy is written by the assembly kernel from the register it already holds, because a separate pass reading three entries back per thread measured 5 percent of the whole step (`kernels_newton.py:467-475`). A relative shift of 1e-6 is added on the scaled diagonal, which is 1 by construction, so it lifts every eigenvalue by exactly that much. If a factorization still fails, a per world verdict substitutes the scaled steepest descent direction (`linalg.py:176-192`). The padding block of the tiled layout is written once at allocation, never per iteration (`linalg.py:67-95`).

### 4.4 The gradient in one launch

Patch impulse, per dof gain and limit terms, and the gradient and momentum cost were three launches; each reads only what the previous wrote at the same (env, dof). `assemble_gradient_terms` does all three in one thread per (env, dof) (`kernels_newton.py:115-242`), removing two round trips through memory and two graph nodes per state evaluation, of which there are two per Newton iteration. Its accumulation order is kept on purpose: the per dof cost terms enter the accumulator before the patch terms, as in the unfused version, because the convergence test compares successive costs and reordering that float32 reduction measurably changes the iteration count (`kernels_newton.py:161-164`).

### 4.5 The exact line search as one cooperative tile

The exact line search is a scalar root find whose iteration count varies by world. Driven as separate launches under a conditional, every trip launched over all worlds and ran until the slowest world finished: at 512 worlds only 3.3 percent of environments were still bracketing at the first trip, and the loop paid 1533 env iterations for the 82.5 it needed, 18.6 times, growing with world count (`kernels_linesearch.py:261-269`). Now one block per environment runs the whole root find: threads stride over the world's pairs and dofs, reduce three trial scalars in one shared tile, and step the bracket in registers; a converged block simply exits and frees its streaming multiprocessor. Every tile collective is reached by the whole block, so every branch around one is on a block uniform quantity. The momentum part of the derivative is an exact affine function of the step length computed once per Newton step from the gradient already in hand, so the only quadratic work left per trial is one matrix vector product (`kernels_linesearch.py:81-121`). There is no trial patch pool: the trial terms are contracted against the search direction as they are derived (`solve.py:361-365`). Block width 64 measured best of 32, 64 and 128 by a couple of percent (`solve.py:125-135`).

### 4.6 Advancing body velocities instead of re-applying the Jacobian

The Jacobian is constant through the Newton loop, so the body velocities after a line search step are the old ones plus the step length times the Jacobian applied to the direction, exactly, and both terms already exist. On the humanoid example the Jacobian's support span is about 7.4 KB per world against 480 bytes of body velocity, so this reads about five times less and touches the Jacobian not at all; two of the five Jacobian passes per substep were this product (`kernels_contact.py:96-100`).

### 4.7 Launch folds and grouped clears

At these problem sizes a kernel launch costs about 2.5 microseconds regardless of the bytes it touches, and the accumulator clears were measured at about 10 percent of the solver's GPU time, nearly all launch overhead (`copy_kernels.py:7-12`). Clears of adjacent buffers are grouped into one kernel; the cost accumulators are zeroed by the launch that runs before them (`ls_commit`, or `init_newton_state` for the pre loop evaluation); the tiled Cholesky writes the rescaled direction into its output itself instead of a separate unpack (commit `e2f39c4`). Only folds that keep every atomic in its kernel, launch shape and preceding work are accepted (section 9).

### 4.8 Reductions split per body

Two reductions walked all 120 dofs on one thread per world: the scale and tolerance computation and the convergence test. At thousands of worlds that is a few warps of latency bound threads. Both now take per body partials from an (env, body) launch and finish the sum in body order, deterministic and B times as parallel (`kernels_newton.py:1864-1932`, commit `543879b`).

## 5. Hessian assembly

### 5.1 Patches, not contacts

Contacts are grouped into per body pair patches and the solver stores one 6 by nv body frame Jacobian per body rather than a 3 by nv Jacobian per contact (`README.md:9-13`). The patch Jacobian is never materialized: it is the implicit difference of the two bodies' Jacobians shifted to the contact point, formed column by column where needed (`kernels_newton.py:811-860`). The Jacobian is therefore applied once per patch, not once per contact.

### 5.2 Three assembly paths, chosen once at construction

The contact Hessian is a plain product of a 6P by n matrix with its scaled transpose. One thread per output entry makes each of the n squared threads stream the whole 6P row pair, re-reading the operands n times. Three paths exist and the layout picks one (`solve.py:1028-1137`).

For small and medium articulations the assembly is a cooperative tile per world using `wp.tile_matmul` on staging tiles built in shared memory, never read from global (`kernels_newton.py:864-997`). An earlier version wrote two 21 MB global arrays per 2048 worlds and read them back once per iteration; the pack alone measured 12 percent of the frame. Tunings measured on the humanoid at 2048 worlds: 24 row blocks, 128 threads (1.4 times better than 256 and 2.7 times better than 64, since the assembly is a GEMM and wants lanes), and a shared memory cutoff of 12.5 KB so eight blocks fit on an SM (`solve.py:104-160`).

For wide articulations the thread per entry path packs the products into global arrays. Its flat row walk is deliberate: skipping the columns outside a slot's two bodies measured slower (187 to 249 microseconds) because consecutive threads reading consecutive addresses move the same bytes and pay only for the branch (`kernels_newton.py:461-465`).

For free body layouts, the Part 1 clutter, the block structured path is the large win of the branch and is described next. It arms itself from one host read of two constant layout maps at construction when every dof carrying body owns exactly six columns in disjoint spans identical across worlds (`solve.py:539-594`); articulated robots keep the flat path, which is why the Part 2 training scenes do not take it.

### 5.3 Block structured assembly for free body scenes

Each contact patch couples only its two bodies' twelve dofs, yet the thread per entry path padded every patch to the full width (120 for twenty free bodies) and contracted a 6P row loop for each of the 14,400 entries. The blocked path packs each patch's own twelve columns (`[E, 6P, 12]` instead of `[E, 6P, N]`), builds a per body ascending list of touching patches and a body pair to patch map with one thread per (env, body), then assembles diagonal 6 by 6 blocks with 36 threads per body and off diagonal blocks with 12 threads per patch, each thread owning one column and walking six rows so a block's rows are written contiguously (`kernels_newton.py:497-539`, `:749-809`, `:1769-1861`). Ascending slot order keeps the float32 summation order identical to the flat walk it replaces; every term skipped is an exact zero product. The scaled matrix that gets factored matched the flat path to 1.6e-6 across every direction solve of a three boundary march (commit `36b8045`). Eager march at 2048 worlds: assembly 13.3 to 2.48 s, whole march 15.4 to 4.7 s.

Three refinements followed. The Jacobi scale pass, which recomputed exactly the diagonal sums the diagonal kernel then computed again, is folded into a two pass diagonal assembly whose diagonal threads emit the row scale and scaled right hand side (commit `543879b`). One thread per off diagonal entry (72 per patch slot) was 13 percent of the settled solve, mostly the scheduling floor of about 150 idle slots per world; twelve threads per patch with row coalesced writes took the 8192 wall from 101.5 to 85.3 s, and a one thread per block variant had lost to scattered writes (commit `52ac4c5`). Finally the packed Jacobian is formed once per solve and the product with the patch Hessian is contracted in registers where each entry is built, so the product buffer (about 0.5 GB per trip at 8192 worlds, and with the two passes 31 percent of a settled boundary) is never written (commit `0fca334`); this one is not bit identical, fused multiply add moves scaled entries by up to 2e-6.

The dynamics matrix gets the same treatment: one thread per entry of each articulation's block over a zeroed matrix, bit identical to the dense kernel over 214 patch computes (commit `6ed595d`).

## 6. Factorization

### 6.1 Single tile for small systems, blocked walk for wide ones

Up to 64 dofs a single cooperative tile factors and solves in one kernel with the factor kept entirely on chip; `wp.tile_cholesky_solve` does both substitutions against the factor still in registers (`blocked_cholesky.py:136-177`). Block width matters because a dense factorization is n sequential column steps each ending in a block wide barrier, and the parallel work inside a step shrinks as it descends; narrow blocks let an SM host more worlds. The measured table (RTX 4070, 4096 worlds, microseconds per launch, `blocked_cholesky.py:13-35`) gives the rule: 32 threads to n = 32, 64 to n = 40, 128 beyond. The Cholesky must not inherit the assembly's 128 threads: sharing it cost 2.0 times at 25 dofs and 2.1 times at 18 (`solve.py:119-123`). Above 64 dofs a fused blocked walk factors and substitutes in one launch so the substitutions read the factor tiles still in cache (`blocked_cholesky.py:180-318`).

### 6.2 Block sparse Cholesky for free body scenes

On the clutter layout the scaled Hessian is 91 percent zero 6 by 6 blocks (commit `88ee30b`), yet the direction was factored by a dense 120 wide walk. The sparse kernel keeps a per world block nonzero mask in shared memory as a float tile (integer tiles have no element assignment), seeds it from the body pair adjacency, and grows it with fill in on the device as the right looking factorization proceeds; column solves, trailing updates and both substitutions skip every zero block (`blocked_cholesky.py:519-619`). Two Warp rules learned here: tile loop bounds must be runtime integers, since a Python constant bound is unrolled and reassigning a tile across unrolled iterations fails; and the usability verdict is folded into the same kernel, one lane scanning the solution. Four body (24 dof) blocks halve the per world serial chain of tile operations against two body blocks: 0.33 ms against 0.59 ms per launch at 2048 worlds, with the dense walk at 0.78 (commit `6ce679a`); 6 by 6 blocks lose to tile overhead, and 30 dof blocks collapse to 0.9 to 2.6 ms.

## 7. Free motion and the patch table

### 7.1 Free motion without materializing the mass matrix

The solver runs its own forward kinematics a tree level at a time across a block, bit identical to Newton's, because upstream's kinematics walks a whole articulation on one thread and was 14 percent of the frame at 512 worlds on the humanoid (`icf_warp_adaptive/CLAUDE.md`). The joint space inertia comes from a composite rigid body pass rather than a Jacobian product, which costs the number of bodies plus dofs times tree depth instead of a 6 bodies by dofs product per articulation; the composite pass gathers over precomputed subtree lists so it is embarrassingly parallel and its sum is bit reproducible (`free_motion.py:465-570`). The mass matrix is never materialized. Against upstream's Jacobian plus mass matrix evaluation (RTX 4070, 200 repetitions): 63 microseconds against 1567 on the humanoid, 62 against 723 on the quadruped, 63 against 48 on the cart pole.

### 7.2 Building the patch table once, and only as large as the contacts

Solver construction enumerated candidate body pairs over every world; at 256 envs that was 76 million calls and 59 of 69 seconds, and at 2048 envs a twenty minute scene build. Replica worlds contribute identical local pair sets, so the table is built from one world (commit `dc5d185`), and the collision group predicate is evaluated in Python rather than through a Warp function call whose overload resolution dominated construction (commit `e52fbcb`). The patch slot count is capped at the per world contact budget, since distinct active body pairs cannot exceed active contacts, which bounds the packed buffers and every patch kernel's launch dimension by active contacts instead of candidate pairs (`patches.py:735-740`).

Per step, five fixed shape passes compact live contacts into patches: mark active pair ids, assign them to slots by ascending pair id (reproducible and capture safe), count contacts per patch, prefix sum into contiguous segments with a capacity clamp, and scatter about twelve scalars per contact with no Jacobian (`patches.py:86-297`). A live patch count per world lets every downstream kernel exit past the live prefix, and overflow warnings are raised on the device because reading a count on the host would break capture.

## 8. Integration in Newton and Isaac Lab

### 8.1 One boundary per call, seeded at the fixed arm's step

Isaac Lab's Newton manager runs `decimation` boundaries per control tick, each with one collision query and one solver call. For the adaptive backends the substep loop collapses into a single boundary call of length `sim.dt` (`mjwarp_manager.py:973-990`). The adaptive solver then marches every world from its clock to that boundary with its own dt, capped at the boundary so a step never crosses a zero order hold action boundary, and seeded at exactly the fixed arm's step (`mjwarp_manager.py:507-516`). A world with easy dynamics takes one inner step and does the same work as the fixed arm; only stiff worlds subdivide. The campaign runs every task at a 1/90 s boundary with decimation 3 under 30 Hz control.

### 8.2 The same parameters reach both arms

The contact law and contact capacity are resolved once, above the fixed adaptive split, and the same parameter object is handed to both constructors (`mjwarp_manager.py:463-496`). This is what makes the fixed and adaptive ICF arms a single variable contrast: the stepping scheme is the only difference. The controller's tolerance and substep cap read the shared config fields; its dt floor and ceiling deliberately do not read the fields sized for the MuJoCo controller.

### 8.3 Per world contact budgets sized to measured demand

Buffers scale as contact budget times world count, so the budget is an explicit memory and fidelity trade. The raw mesh mug rests on the slab through dozens of triangle contacts and the original budget of 128 silently thinned the grasp geometry; the default is 1024 per world, matching the MuJoCo arm so both solvers see the same contact set (`mjwarp_manager.py:480-492`). The plate in rack scene measured a peak of 3624 contacts per world and runs at 8192 (`scripts/experiments/trossen_campaign.sh`). The contact generation band is a lookahead sized against the march's step floor rather than a MuJoCo style inactive band, because the candidate triangle pair count grows with it and dominated the march (`trossen_mug_lift_env_cfg.py:226-244`).

### 8.4 Graph capture on for both ICF arms

The manager captures a CUDA graph for both ICF arms unconditionally (`mjwarp_manager.py:1208-1236`), which is valid because ICF allocates nothing per step and the march records as a conditional node without opening a capture of its own. Without it the adaptive arm would run launch by launch against a captured fixed arm and any wall time comparison would measure launch overhead.

### 8.5 Failure is per world and reaches the termination manager without a sync

A failed inner solve in the adaptive arm forces its error to a divergence sentinel of 1e10, so the controller rejects and retries smaller with no special path (`solver_adaptive.py:54`, `:177-180`). A world whose error is non finite and whose step has already shrunk to a thousandth of the seed latches diverged immediately, freezes its last finite state and snaps its clock to the boundary (`solver_adaptive.py:244-254`): without this exit, every world in the lockstep batch paid the dead world's full 256 substep march at every boundary until the episode reset it. The fixed arm gets the same pathway from a device kernel that reads the solve's convergence flags into the persistent diverged mask the termination term consumes (`mjwarp_manager.py:252-274`, `:938-971`); the trigger points differ and the code says so. Diverged bits accumulate across the boundary, survive to the next termination evaluation, and clear on reset; the mask is exposed as a zero copy torch view.

### 8.6 The boundary readout solve

The march's last iteration may be a discarded trial, or for early finished worlds a void evaluation at an unrelated dt, so its impulses divided by the accepted dt are garbage. One extra solve per boundary at the committed state and each world's last accepted dt rebuilds the sensor facing contact forces (`solver_adaptive.py:894-927`). The measurement that forced it: reported grip force grew from 26 N at tolerance 1e-1 to a mean of 5.1 kN at 1e-5 while the geometric penetration stayed flat, a telemetry artifact of the stale readout (commit `fdf2d82`). The readout is not committed and the committed velocity is restored as the warm start.

### 8.7 Telemetry that cannot become the bottleneck

Adaptive telemetry reads the per world dt array, a full device sync, so it is throttled to every 30 frames by default, disabled for wall time protocols, and wrapped so it can never break the simulation (`mjwarp_manager.py:1238-1319`). Forensic state dumps fire only when the slowest world's dt is pathological.

## 9. Controller choices that bound cost

The controller is Drake's adjusted step size rule at order two with a safety factor of 0.9, a deadband of 0.9 to 1.2 so a marginal step does not thrash, a growth cap of 5 and a shrink clamp of 0.1 (`solver_adaptive.py:47-52`, `:208-307`). Rejection is a data branch, not control flow: the solution buffers are scratch and a rejected world keeps its committed state untouched. Steps truncated to land on the boundary commit as real physics but are excluded from resizing, since their artificially small error would tell the controller to grow. A world at the dt floor commits with the accuracy guarantee suspended but its next step is still sized by the rule, so it lifts off the floor once the difficulty passes; pinning it to the floor is the known permanent collapse. The error norm is a position only weighted infinity norm that checks velocities for finiteness component by component, because `wp.max` on CUDA returns the non NaN operand and a plain running max would launder a NaN. The clock pair is rebased at every boundary so float32 magnitudes never grow with run length.

A PI controller variant reduced rejections by about 43 percent at matched tolerance with a small wall win (commit `2c846ed`) and was reverted after a live training bisection convicted it of a divergence and reward collapse at iteration 102 to 110 of the adaptive slide (commit `b8e286a`). The conviction is by elimination on seed matched runs, not by mechanism.

## 10. Exactness discipline

The solver is deliberately not bit reproducible run to run: the gradient, cost and line search coefficients are float32 atomic reductions. No test snapshots one run as a golden value. Equivalence is checked by comparing kernels on identical inputs (the scaled matrix to about 1e-6) and by trajectory statistics against a measured run to run envelope (`repro/oracle_march_clutter.py`: 64 clutter worlds, three boundaries, SHA256 of the final state plus every controller counter; head envelope on 2026-09-03: accepted 11471 to 11474, rejected 6372 to 6482, Newton iteration sum 176 to 177 thousand, march iterations 324 to 325).

Two folds that were numerically equivalent in the ordinary sense changed solver behavior far outside that envelope (session notes, 2026-09-03). Accumulating each patch's cost inside the patch evaluation kernel instead of a separate reduction halved the Newton iteration sum on the oracle (176 to 91 thousand) and moved accepted and rejected counts by about 10 percent; the same values, only the atomic arrival order changed. Computing the line search momentum coefficients by a tile reduction agreed to 1e-5 relative and still flipped a deterministic requery test. The reason is that the convergence criterion sits at the float32 unit in the last place of the cost difference, and the cubic line search uses a cancellation prone sum, so the accumulation pattern is part of the solver's behavior. The rule that follows: a change is exact only if every atomic keeps its kernel, launch shape and preceding work; everything else is verified with the requery test, two oracle runs, and the full suite before it lands. Where order is pinned it is pinned structurally: ascending patch slots in the adjacency, body order in the split reductions, per thread ownership of adjacency rows, and the six term summation order inside the register contraction.

## 11. What the measurements say

Part 1 clutter, 8192 worlds, fair protocol (warm to 0.2 s, twenty timed boundaries), seconds of wall, all on 2026-09-03:

| change | commit | wall |
|---|---|---|
| before block assembly | | 158.8 |
| block shaped Hessian and dynamics matrix launches | 6ed595d | 144.9 |
| blocked gradient | 2a88c85 | 135.7 |
| block sparse Cholesky | 88ee30b | 132.4 |
| skip the N by N base pass | 8552b4d | 115.3 |
| 24 dof factor blocks | 6ce679a | 101.5 |
| 12 threads per patch off diagonal | 52ac4c5 | 85.3 |
| folded scale pass, split reductions | 543879b | 78.1 |
| Jacobian packed once, contracted in registers | 0fca334 | 73.5 |

The CPU reference for the same protocol is 119.6 s at 8192 worlds and 234.5 at 16384 (Drake CENIC, 128 cores). The final fair ladder on `0fca334` (session notes): GPU marginal cost 8.4 to 9.0 ms per world against 14.0 for the CPU, crossover between 256 and 512 worlds, GPU 6 times faster at 16384 on the eight body scene. The settled profile at 8192 is flat: line search about 14 percent, sparse Cholesky about 18, patch evaluation 6, gradient 6, everything else at or under 5.

Part 2 training step, slide scene, 2048 envs, kernel time per three control steps (2026-09-03): 1021.6 ms before the bounded scans, 872.7 after, 810 after the bit exact launch folds. The counters behind it: 9.6 lockstep march iterations per boundary while the mean world needs 3.4 attempts, each march iteration two collision queries and three convex solves, about 1.2 Newton iterations per solve.

Part 1 applicability to Part 2 is limited: every block kernel is gated on the all free body layout, so the arm plus mug scenes (one articulation of about 8 dofs and a 6 dof mug) take only the dropout, the masked queries and the bounded scans. Carrying the block wins to training would need mixed block sizes in the sparse factorization and the blocked assembly, one block per articulation at its width and 6 by 6 per free body.

## 12. Things deliberately not done

CENIC's Hessian reuse and cubic line search initialization are declined as measured unnecessary: the factorization is 0.3 percent of a training march and the line search 1.2 (`DEVIATIONS.md`, entry 4). There is no float64 anywhere in the package and no cast boundary. There is no short circuit for constraint free worlds, no dense mass matrix, no trial patch pool, no warm start flag, no skip of the redundant query after a reject, and no graph capture disable flag: each is documented in `icf_warp_adaptive/CLAUDE.md` with the measurement that retired it.

## 13. Where to look

| topic | file |
|---|---|
| march, controller, dropout, compaction | icf_warp_adaptive/icf_warp/solver_adaptive.py |
| Newton loop, assembly dispatch, launch folds | icf_warp_adaptive/icf_warp/solve.py |
| assembly kernels, stop test, gradient | icf_warp_adaptive/icf_warp/kernels_newton.py |
| factorization paths | icf_warp_adaptive/icf_warp/blocked_cholesky.py, linalg.py |
| exact line search | icf_warp_adaptive/icf_warp/kernels_linesearch.py |
| patch table and compaction | icf_warp_adaptive/icf_warp/patches.py |
| free motion | icf_warp_adaptive/icf_warp/free_motion.py |
| differential oracle | icf_warp_adaptive/repro/oracle_march_clutter.py |
| deviations from the paper with their measurements | icf_warp_adaptive/DEVIATIONS.md |
| capture safe scans | newton-adaptive/newton/_src/geometry/capture_safe_scan.py |
| masked collision | newton-adaptive/newton/_src/sim/collide.py |
| Isaac Lab backend, budgets, capture, divergence | IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/mjwarp_manager.py |
| training step profiler | IsaacLab/scripts/probes/probe_march_cost.py |
| capacity versus use | IsaacLab/scripts/probes/probe_collision_caps.py |
