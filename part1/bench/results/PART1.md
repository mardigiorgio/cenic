# Part 1 — pure-solver results

Test cases and diagrams follow Kurtz & Castro, *CENIC* (arXiv:2511.08771;
`\cite{cenic}` below); every point states its accuracy ε_acc or time step δt.
Regenerate everything with
`.venv/bin/python part1/bench/part1_plots.py && .venv/bin/python part1/bench/part1_keynumbers.py`
from the repository root.

## Four arms

| arm | integrator | accuracy knob |
|---|---|---|
| MuJoCo, fixed step | `SolverMuJoCo`, n substeps per boundary (100 ms clutter, 10 ms ball/actuated) | δt = boundary / n |
| MuJoCo, error control | `SolverMuJoCoAdaptive` — CENIC's first-order step doubling on MuJoCo's convex solver, per-world Drake step selection | ε_acc |
| ICF, fixed step | `SolverICF` (icf_warp), Newton collision pipeline per substep | δt |
| ICF, error control (CENIC) | `SolverICFAdaptive` — the same controller over ICF, two geometry queries per step | ε_acc |

Both error-controlled arms use the position-only weighted L∞ error estimate
‖S(q − q̂)‖∞ with S = I of~\cite{cenic} (their Sec. V-E; the bottom row of
their Fig. 10). All four arms replay one captured CUDA graph per boundary, so wall
times compare like with like (the MuJoCo-adaptive solver captures internally;
driven eagerly, the other three would pay per-kernel launch overhead it does
not — measured as a captured adaptive boundary timing *below* one eager fixed
substep). Captured-vs-eager physics agrees to 1e-8 on a well-posed scene.

## Scenes (`part1/scenes/cenic_scenes.py`)

Three test cases from~\cite{cenic}, rebuilt on Newton with point contact
(force only at penetration; no collision margin), the maximum step of their
Table III (0.1 s on clutter), and a single deterministic initial condition:

* **Soft clutter** — 20 spheres (r = 2.5 cm, water density) dropped into a
  30 × 30 × 30 cm bin; k = 10³ N/m, v_s = 1 cm/s, μ = 0.5.
* **Hard clutter** — 10 spheres and 10 cubes (h = 2.5 cm) into the same bin;
  k = 10⁵ N/m, v_s = 0.1 mm/s, μ = 0.5.
* **Bouncing ball** — 0.1 kg, r = 5 cm, k = 10³ N/m, zero dissipation,
  dropped from 1 m and simulated for 10 s; potential energy zero at rest on
  the ground (11 rebounds in~\cite{cenic}).

The clutter drop starts from a 4 × 5 lattice above the bin, alternate layers
staggered by half the column spacing, every body jittered by ±1.5 cm in xy
and ±5 mm in z and every cube tilted by a random rotation, under a fixed
seed (7). Dissipation: kd = 0.02·k for MuJoCo, Hunt–Crossley d = 1 s/m for
ICF (0 for the ball). Stiffness, dissipation and stiction reach the two
backends differently and each scene sets both: ICF from
`IcfParams.contact_stiffness / contact_hc_dissipation /
contact_stiction_tolerance`; MuJoCo from an explicit contact solref per
scene. MuJoCo's contact is a soft constraint whose stiffness scales as
1/(τ²ζ²) and whose time constant τ is clamped to ≥ 2δt; Newton's `ke`/`kd`
→ solref conversion sets ζ from kd (3.16 hard / 0.32 soft for kd = 0.02 k; 1.0
for the ball that asked for kd = 0), which made MuJoCo ~100× softer than
the requested k and critically damped the ball — our configuration, not
MuJoCo. Each scene therefore carries `mujoco_solref`. The clutters use
the reference format (τ, ζ): τ = 2.4 ms at k = 10⁵ N/m (calibrated so a
resting sphere sinks by the model's m·g/k) and 31.8 ms at k = 10³ N/m
(calibrated at its own anchor — the reference format's impedance is not
exactly ∝ 1/τ², so each stiffness gets its own τ; realized ratio 1.00), ζ = 1,
and MuJoCo's refsafe clamp τ ≥ 2δt, so at δt > τ/2 the contact is softer by
MuJoCo's own design. The reference format admits no zero damping ratio
(ζ = 0 diverges), so the ball — which asks for zero dissipation — uses
MuJoCo's direct format (−stiffness, −damping) = (−2.24·10³, 0), calibrated
to the same resting depth: an undamped soft constraint that conserves the
ball's energy to 0.2 % at δt ≤ 1 ms. The direct format has no clamp and is
stable only while ω·δt ≲ 2 (ω = √(k/m_eff)): at k = 10⁵ it launches bodies
for δt ≥ 5 ms, which is why the clutters keep the reference format
(`tables/mujoco_stiffness_probe.md`).

Object and bin sizes, μ, dissipation and the initial arrangement are not
specified in~\cite{cenic}; the values above are this work's definition.

**Deviations from~\cite{cenic}, stated in every caption:**
* Maximum step δt_max = 0.1 s on the clutter cases (their Table III) and
  10 ms on the ball; the first attempt is k_Init·δt_max = 0.1·δt_max.
  Error control never steps past a boundary.
* GPU, not CPU: N = 1 is the single-scene setting and sits near the
  launch-latency floor; N = 1024 is the regime robot
  learning runs in. Both are reported.
* Only the point-contact test cases are reproduced; cylinder, gripper and
  Franka use hydroelastic contact and an inverse-dynamics controller.
* Fixed-step arms have no accuracy knob; they appear as reference levels at
  δt.
* ICF's Newton convergence tolerance follows their Sec. VI-B: ε_tol =
  max(κ·ε_acc, 10⁻⁸) with κ = 10⁻³ under error control, 10⁻⁸ in fixed-step
  mode. (Measured effect on the march step count: < 10 %.)
* Step selection uses their constants: safety 0.9, dead band 0.9–1.2, growth
  cap 5, shrink floor 0.1, error order p = 2.
* Point contact, no collision margin, as in their model; a variant with a
  5 mm margin (contact activated before touching — what a collision margin
  does to ICF's law, `distance − margin`) is reported for the penetration
  and ejection metrics so the two can be compared.

## Every constant and its source

`tables/part1_hyperparameters.md` lists every hyperparameter of every arm, bench and scene with its source (paper / MuJoCo default / icf_warp default / ours / assumed) and the known asymmetries between the two solvers.

## Contact budgets (validity precondition)

A contact the collision pipeline generates but the solver cannot scan is
dropped silently, and every number downstream is physics of a different
scene. Measured peak demand per world: hard clutter ~500 pipeline contacts
(ICF) / ~380 active contacts (MuJoCo); soft clutter ~280 / ~256. The
budgets in `four_arms.py` (ICF 2048, MuJoCo nconmax 1024, njmax 1024) hold
≥ 2× that; `verify_contact_budgets.py` re-measures and fails otherwise, and
every bench marks a configuration whose subprocess reported dropped contacts
as `contact-overflow`, never as a data point.

## Protocol and failure conventions

* **Work-precision** (paper Fig. 9/10): x = ε_acc from 10⁻¹ to 10⁻⁶, y = wall
  time per simulated second over a 2 s horizon, first two boundaries (module
  load, graph capture) excluded; N = 1 rows are medians of 3 subprocess trials.
  Timeout = 100 s per simulated second **of one scene** (the criterion
  of~\cite{cenic}): a batch of N worlds simulates N scenes, so the rule is
  wall / (N × simulated s) > 100 s (unchanged at N = 1); drawn as × on the
  threshold line. A separate practical wall budget (1 h per run) bounds the
  N = 1024 sweeps; a run killed by it is `budget`, drawn as +, and is not a
  timeout.
  The error-controlled arms run with a 65536-substep march budget on this
  bench (4096 on the ball and actuated; controller floor δt_min = 1 µs); a
  run in which any world ever exhausted it is marked
  `budget-exhausted` and treated as a failure — none did.
* **Penetration vs wall** (ours): 64 worlds, 2 s horizon (20 boundaries, no
  warm-up — the first impacts are part of the measurement); ground penetration read from model geometry and verified against
  an independent recomputation on the final scene and budgets
  (`verify_part1_penetration.py`: model structure, plane, rotation
  convention, live evolution, timing stability — all pass); ejections past
  the bin walls split into through-wall (below the rim) vs over-rim, by shape.
  Timing and metric passes are separate subprocesses (no host sync in the
  timed loop).
* **Wall vs worlds**: 2⁶ … 2¹³ worlds, fixed arms at δt = 10 ms, error control
  at ε = 10⁻³, median and p90 of per-boundary wall over a 2 s timed window
  (0.2 s warm-up excluded).
* **Energy convergence** (paper Fig. 8): fixed arms at δt from 10 ms to 10 µs;
  % change of total energy after 10 s; rebounds counted as boundary-sampled
  upward velocity sign flips.
* **Table I analog**: real-time rate = 100 / (wall per simulated second) at
  N = 1; artifact = any ejection, or max ground penetration above the
  model's own impact depth v·√(m/k) (2.27 mm on hard clutter, 22.7 mm on
  soft, 65 g objects at the 2.8 m/s drop speed) — in the 64-world run.
  Up to the impact depth the model made the depth; above it the step did.
  The criterion is ours; Table I of~\cite{cenic} judged artifacts visually.

## Captions (LaTeX, ICRA style — paste with the PDFs in `figures/`; `\cite{cenic}` = Kurtz & Castro, arXiv:2511.08771)

```latex
\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/scenes.pdf}
\caption{Test cases, from~\cite{cenic}: (a) soft clutter, 20 spheres dropped
into a bin, $k = 10^3$\,N/m, $v_s = 1$\,cm/s; (b) hard clutter, spheres and
cubes, $k = 10^5$\,N/m, $v_s = 0.1$\,mm/s; (c) a 0.1\,kg ball with zero
dissipation dropped from 1\,m. Top: initial condition; bottom: after
settling under error control.}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/workprecision.pdf}
\caption{Work-precision plots for soft and hard clutter, error control on
positions ($\mathbf{S}=\mathbf{I}$), $\delta t_{\max} = 0.1$\,s. Wall times
are normalized to one simulated second; top row a single scene, bottom row
1024 scenes in parallel on one GPU. Dotted levels are fixed-step
integration at $\delta t = 10$\,ms and $1$\,ms. Lower is better. A cross
marks a timeout (100\,s per simulated second).}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/speed_bars.pdf}
\caption{Simulator speed comparison for a single scene: fixed step at
$\delta t = 10$\,ms and $1$\,ms, error control at $\varepsilon_{acc} =
10^{-1}, 10^{-3}, 10^{-5}$. This test measures speed only, not quality.}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/ball_energy.pdf}
\caption{Energy conservation error (percent of energy lost after 10\,s) for
a 0.1\,kg bouncing ball with zero dissipation, $k = 10^3$\,N/m. Left: fixed
step versus $\delta t$; right: error control versus $\varepsilon_{acc}$.
Energy is read at the last apex. ICF converges at first order; MuJoCo's
undamped direct-format constraint keeps the energy within 0.03\,\% at
$\delta t \le 1$\,ms and loses 7\,\% at 10\,ms.}
\end{figure}

\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/artifacts.pdf}
\caption{Contact artifacts versus cost on soft and hard clutter, 64 scenes.
Top: maximum ground penetration relative to the contact model's own impact
depth $v\sqrt{m/k}$ -- above the line the time step, not the model, made
the depth; a ring marks a setting that ejected a body from the bin; a star
marks the cheapest artifact-free setting of each arm. Bottom: mean
penetration relative to the model's resting depth $mg/k$. Every point is
labeled with its $\delta t$ (fixed step) or $\varepsilon_{acc}$ (error
control). Each arm is judged against the SAME model-side depths
($v\sqrt{m/k}$, $mg/k$); for MuJoCo these are calibration targets (solref
anchored at $\delta t = 1$\,ms), so its deviations at other steps are
realized-compliance drift by its own clamp semantics, disclosed as such.}
\label{fig:artifacts}
\end{figure*}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/ball_workprecision.pdf}
\caption{Energy error versus cost for the bouncing ball: fixed step sweeps
$\delta t$, error control sweeps $\varepsilon_{acc}$, on the same axes.}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/scaling_per_world_hard-clutter.pdf}
\caption{Wall time per world per step versus number of parallel scenes on
hard clutter: cost per world falls with batch size until the GPU saturates.}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/penetration_hard-clutter.pdf}
\caption{Ground penetration versus wall time on hard clutter, 64 scenes.
Each point is labeled with its $\delta t$ (fixed step) or
$\varepsilon_{acc}$ (error control). ICF penetrates by the contact model's
static compliance ($m g / k$); MuJoCo by its constraint impedance, at every
resolution.}
\label{fig:penetration}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/realtime_trace_n64.pdf}
\caption{Real-time rate, solver steps per 100\,ms boundary and cumulative
wall time along a 5\,s hard-clutter drop, 64 scenes. Fixed step takes the
same number of substeps at every boundary; error control pays during the
impacts and coasts at coarse steps once the pile settles, so at
artifact-free quality it is the cheapest way to simulate the horizon.}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/scaling_hard-clutter.pdf}
\caption{Wall time per 100\,ms boundary versus number of parallel scenes
($2^6$--$2^{13}$) on hard clutter; fixed step at $\delta t = 10$\,ms, error
control at $\varepsilon_{acc} = 10^{-3}$; median of three runs, band the
spread.}
\end{figure}
```


\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/stiffness_sweep.pdf}
\caption{Realized contact stiffness: resting penetration of one 65\,g sphere
over the model's $m g / k$ as the requested $k$ rises. ICF realizes the model
up to $10^7$\,N/m at $\delta t = 10$\,ms, 1\,ms and under error control at
$\varepsilon_{acc} = 10^{-3}$ alike; MuJoCo's soft constraint is clamped to
$\tau \ge 2\delta t$ and floors at $k \approx 10^3$\,N/m (10\,ms) and
$10^5$\,N/m (1\,ms), and its error control at $\varepsilon_{acc} = 10^{-3}$
does not recover the clamp. MuJoCo's deviation from $mg/k$ is
quantitatively predicted by its own refsafe clamp
($(\tau_{\mathrm{eff}}/\tau_{\mathrm{cal}})^2 \approx 69\times$ at
10\,ms vs 57--60$\times$ measured): it is the model's documented
$\delta t$-dependence, not integration error — the figure compares the
two models' realized compliance under equal requested stiffness.}
\label{fig:stiffness}
\end{figure}

\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/consistency.pdf}
\caption{Measured error versus cost on the clutter scenes: position
deviation from a $\delta t = 0.1$\,ms reference of the same model after
0.1\,s windows restarted from the reference ($\ell_\infty$ over bodies,
averaged over 20 windows), against wall time per simulated second (8
scenes). Every point states its $\delta t$ or
$\varepsilon_{acc}$.}
\label{fig:consistency}
\end{figure*}

\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/actuated.pdf}
\caption{Actuated stiff contact: a PD gantry with gain $K_p$ ($K_d = 2\sqrt{K_p m}$)
pushes a 1\,kg box from the side at 300\,mm/s, $k = 10^5$\,N/m, $\mu = 0.5$,
targets held at the 100\,Hz boundary. Left to right: box lift during the
push (ICF's box never leaves its resting depth; drawn at the floor), box
pitch rate, fingertip penetration into the box face (MuJoCo's reading at
$K_p \le 10^3$ is the overlap with a lifted, pitched box), tip--box relative
velocity in the cruise; fixed step at $\delta t = 1$\,ms and error control
at $\varepsilon_{acc} = 10^{-3}$. MuJoCo is unstable at $K_p = 10^5$ for
$\delta t \ge 5$\,ms and at $10^6$ for $\delta t \ge 2$\,ms; ICF is stable
in every cell.}
\label{fig:actuated}
\end{figure*}

\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figures/actuated_chatter.pdf}
\caption{Actuated push at $K_p = 10^5$\,N/m: tip--box relative velocity in
the cruise against cost. With targets held at the 100\,Hz boundary each
3\,mm target step is a 300\,N kick on the 0.1\,kg fingertip; the chatter
it excites appears as the step is refined and a 10\,ms step integrates it
away entirely. Every point states its $\delta t$ or $\varepsilon_{acc}$.}
\label{fig:actuated_chatter}
\end{figure}



\begin{figure*}[!t]\centering
\includegraphics[width=\textwidth]{figures/story_step.pdf}
\caption{At the step a learner uses, fixed stepping makes artifacts and
error control removes them. (a) Resting penetration of one 65\,g sphere
over the model's $mg/k$ as the requested stiffness rises: ICF realizes the
model at $\delta t = 10$\,ms and under error control alike; MuJoCo's soft
constraint is clamped to $\tau \ge 2\delta t$ and floors at $k \approx
10^3$\,N/m at 10\,ms, which its position-only error control does not
recover. (b) Hard clutter, 64 scenes: maximum ground penetration over the
model's impact depth $v\sqrt{m/k}$ at the learner's step (10\,ms), under
error control at $\varepsilon_{acc} = 10^{-2}$, and at the cheapest
artifact-free fixed step of each solver; at 10\,ms both fixed arms exceed
the impact depth (MuJoCo 5.9$\times$, ICF 1.8$\times$) and MuJoCo rests 20$\times$ deeper than ICF. (c) A PD gantry pushing a
1\,kg box from the side ($k = 10^5$\,N/m, $\mu = 0.5$, targets held at
100\,Hz): MuJoCo's box lifts off the table by the millimetres shown and
its explicit joint gain diverges ($\times$) at $K_p \ge 10^5$\,N/m for
$\delta t \ge 5$\,ms; ICF is stable in every cell and never lifts the box.
(d) Tip--box relative velocity in the cruise at $K_p = 10^5$\,N/m: the
chatter a held target excites appears as the step is refined and is
integrated away entirely at 10\,ms.}
\label{fig:story_step}
\end{figure*}

\begin{figure*}[!t]\centering
\includegraphics[width=\textwidth]{figures/story_cost.pdf}
\caption{Being artifact-free costs fixed stepping every step and error
control only the impacts. (a) Hard clutter, 64 scenes: wall time per
simulated second at the learner's coarse setting (hatched; an artifact by
the criterion of Fig.~\ref{fig:story_step}b) and at the cheapest
artifact-free setting of each arm (solid) -- the matched-accuracy cost.
(b) Cumulative wall time along a 5\,s drop, both error-controlled arms
at matched $\varepsilon_{acc} = 10^{-3}$ and both fixed arms at 1\,ms:
fixed step takes the same number of substeps at every boundary; error
control pays during the impacts (shaded) and coasts at coarse steps once
the pile settles (ICF EC 0.82$\times$ its fixed arm over this horizon;
at the artifact-free-sufficient $10^{-2}$ it reaches 0.47$\times$).}
\label{fig:story_cost}
\end{figure*}

\begin{figure*}[!t]\centering
\includegraphics[width=\textwidth]{figures/story_convergence.pdf}
\caption{Both solvers converge. (a) Bouncing ball, energy read at the last
apex after 10\,s, with the contact model's dissipation set to zero in both
solvers (ICF: Hunt--Crossley $d = 0$; MuJoCo: direct-format solref with the
damping entry zero) so that any change in energy is the integrator's
numerical dissipation: ICF's first-order scheme converges at first order;
MuJoCo's soft constraint keeps the energy within 0.03\,\% at $\delta t
\le 1$\,ms. In MuJoCo's default (reference) solref format the contact is
damped by design and the test does not apply. (b) Soft clutter, measured error against
cost: position deviation from a $\delta t = 0.1$\,ms reference of the same
model after 0.1\,s windows restarted from the reference ($\ell_\infty$ over
bodies, mean over 20 windows, 8 scenes); hollow markers are the reference
restarted against itself, the instrument's floor. Both fixed arms converge
at first order; ICF error control sits on fixed ICF's line (parity at
matched cost); MuJoCo error control undercuts its own fixed-step line by
2--3$\times$ at tight $\varepsilon_{acc}$.}
\label{fig:story_convergence}
\end{figure*}

## The actuated test case (`part1/scenes/actuated_press.py`, `part1_actuated.py`)

The clutter cases have no actuator. The regime in which MuJoCo error control
took ~10× longer per iteration than ICF error control in training — a stiff
PD-driven arm on objects — is the "Franka with box" case of~\cite{cenic}
(high-gain controller → short time scales). Part 1 reproduces it with the
smallest scene that has the ingredients (`PART1_LITERATURE.md`, Theme E): a
PD-driven prismatic gantry (x, z) carrying a 0.1 kg fingertip (r = 1 cm)
pushes a 1 kg, 10 cm box across the table from the side on a trapezoidal
profile (300 mm/s, 0.1 s ramps, 0.3 m), k = 10⁵ N/m, μ = 0.5, the gain K_p
swept from 10² to 10⁶ N/m with K_d = 2√(K_p m). Per world, from the state
only: tip penetration into the box face against the quasi-static push depth
μ·m·g/k, box vertical velocity RMS during the push (chatter), tip–box
relative velocity RMS in the cruise (a steady push has none), tracking RMS,
final box displacement against the commanded 0.28 m, instability (non-finite
or |v| > 10 m/s), and wall time. Fixed δt ∈ {10, 5, 2, 1} ms and
ε ∈ {10⁻¹ … 10⁻⁴}, one world (the scene is deterministic).

## Results


All numbers are generated from the committed CSVs into
`tables/results_tables.md` (work-precision, fixed-step levels, penetration
and ejections, wall vs worlds, ball energy), `tables/part1_table1.md` (Table I
analog) and `tables/march_cost.md`; the prose below reads them. Every clutter
number comes from one rerun under the hyperparameters of \cite{cenic} (δt_max = 0.1 s,
k_Init = 0.1, the Newton-tolerance rule, point contact, the perturbed drop,
contact budgets ≥ 2× measured demand).

### Contact artifacts vs cost (`figures/artifacts.pdf`; data in `tables/results_tables.md`)

Scene as of b333592c: bin walls through the floor and the stated clutter
dissipation d = 1 s/m (`tables/hard_clutter_forensics.md` records the two
authoring faults the earlier numbers carried — a wall face coincident with
the floor that Newton's box–box SAT turned into a wedge, and an assumed
d = 10 s/m that let a pile push bodies through a wall at a coarse step).

Top row: max penetration relative to the contact model's own impact depth
v·√(m/k) — above 1 the step made the depth, not the model. Bottom row: mean
penetration relative to the resting depth m·g/k. Hard clutter, 64 scenes:

* **No ejections at any setting of any arm.**
* **At the learner's step (10 ms) both fixed arms exceed the impact depth**
  (MuJoCo 13.4 mm = 5.9×, ICF 4.1 mm = 1.8×) and MuJoCo rests 60× deeper
  than its model (mean 385 µm vs the 6.4 µm resting depth; ICF 18 µm = 2.9×;
  the clamp τ ≥ 2δt). Error control at ε = 10⁻¹ is above the impact depth
  for both (10.1 mm MuJoCo, 3.1 mm ICF).
* **Artifact-free from δt = 2 ms (both fixed arms) and from ε = 10⁻² (both
  error-controlled arms).** Wall per simulated second at those cheapest
  artifact-free settings: MuJoCo fixed 2 ms 0.57 s; MuJoCo EC ε = 10⁻²
  0.67 s; ICF fixed 2 ms 2.48 s; ICF EC ε = 10⁻² 1.97 s — on ICF the
  error-controlled arm is the cheaper artifact-free setting.
* **Both models converge to the same resting compliance**: at δt = 1 ms
  7.7 µm (MuJoCo) and 9.0 µm (ICF) against the model's 6.4 µm; ICF error
  control sits at 6.3–7.5 µm from ε = 10⁻² on, MuJoCo error control needs
  ε = 10⁻⁴ (7.5 µm; 19 µm at 10⁻³, 131 µm at 10⁻²).
* Soft clutter: no ejections anywhere; ICF's max penetration stays at
  ≤ 0.41× the 22.7 mm impact depth and its mean at the model's resting
  0.64 mm (0.65–0.68 mm) at every δt and ε. MuJoCo's max rides at the
  bound itself (0.7–1.04×; the ε = 10⁻² and 10⁻³ EC rows cross it by 1–4 %,
  within the bound's own approximation — the artifact flag straddles there
  and the binary call carries no information on this scene), and its mean
  rests 1.5–2.25× the model (0.96–1.44 mm; the EC rows at ε = 10⁻² and
  10⁻³ sit 2.25× and 1.77× above it; 3.6 mm = 5.5× at ε = 10⁻¹).

### Work-precision (`figures/workprecision.pdf`, `figures/speed_bars.pdf`)

Wall time per simulated second vs requested accuracy, δt_max = 0.1 s;
N = 1 rows are 3-trial medians; no timeouts, no budget exhaustion.

* MuJoCo error control is cheaper than ICF error control at every ε on both
  scenes: 1.1–3.3× for a single hard-clutter scene (near parity at
  ε = 10⁻³–10⁻⁴: 1.13–1.17×), 8–22× at 1024 scenes (soft: 1.7–4.2× and
  32–61×) — a batch pays for its slowest world every iteration, and ICF's
  iteration is the expensive one. Per march iteration ICF costs 2.7–6.9 ms
  against MuJoCo's 1.6–2.1 ms (three convex solves vs one soft-constraint
  solve per attempt), and both take comparable step counts
  (`tables/march_cost.md`).
* Error control reaches any requested ε at a cost growing as ε^(-1/2); the
  fixed-step levels show what the same solver costs at 10 ms and 1 ms.

### Error control pays only when something happens (`figures/realtime_trace_n64.pdf`)

Real-time rate, solver steps per boundary and cumulative wall along a 5 s
hard-clutter drop, 64 scenes. Fixed step's substep count is flat by
construction (its per-boundary wall still eases ~3× as the pile settles);
error control at ε = 10⁻² starts at ~10 % real time during the impacts and
climbs past 100 % once the pile settles, taking ~10 steps per 100 ms where
fixed 1 ms takes 100. Over the 5 s, ICF error control at ε = 10⁻² costs
about half of fixed ICF at 1 ms.

### Energy convergence (`figures/ball_energy.pdf`, `figures/ball_workprecision.pdf`)

Energy is read at the last apex of the 10 s run (the flight energy of the
final flight; a ball that never leaves the ground is read at the end), so
neither a mid-impact instant nor an earlier flight enters the number.

* Fixed ICF converges at first order once the impact is resolved (from
  δt = 0.1 ms each halving of δt halves the loss: −30 %, −16 %, −6.2 %,
  −3.2 % at 100, 50, 20, 10 µs) and rebounds 11 times in 10 s at δt ≤
  50 µs (12 at 0.1 ms), the count~\cite{cenic} states for this scene —
  intermediate steps overcount (13 at 0.2 ms, 21 at 0.5 ms: chatter at a
  barely-resolved impact reads as extra sign flips). At δt ≥ 1 ms the
  ball comes to rest within the run.
* MuJoCo's undamped direct-format constraint keeps the ball's energy to
  within 0.03 % at every δt ≤ 1 ms (−0.02 % at 1 ms, −0.004 % at 0.5 ms,
  ≤ 0.002 % below) with 10 rebounds; at coarse steps it loses 7 % (10 and
  5 ms) and gains 0.8 % at 2 ms. On a conservative single impact the
  implicit soft constraint is the better integrator, and the figure says
  so.
* Error control on positions does not see the energy a soft impact loses:
  ICF resolves the bounce (11 rebounds) only at ε ≤ 10⁻⁵, where the
  4096-substep march budget exhausts and the point is marked. A property of
  the position-only norm of Sec. V-E in~\cite{cenic} on a soft bounce,
  stated as such.
* MuJoCo error control at ε ≥ 10⁻² stays at δt_max = 10 ms (+0.8 %, 9
  rebounds). At ε ≤ 10⁻³ it **gains** energy, about 5 % per impact (+57 %
  after nine bounces at ε = 10⁻³; +22 %, +13 %, +4.0 % at 10⁻⁴, 10⁻⁵,
  10⁻⁶), while fixed MuJoCo at the same steps conserves: the gain is in our
  adaptive wrapper's step changes through the undamped constraint, not in
  MuJoCo's step. Open defect of the `SolverMuJoCoAdaptive` arm, reported as
  measured.

### Wall vs worlds (`figures/scaling_per_world_*.pdf`, `figures/scaling_*.pdf`)

Median of three independent runs per point (spread as the band), fixed step
at δt = 10 ms, error control at ε = 10⁻³, 2 s timed window; no exhaustion;
tables in `tables/results_tables.md`.

* Cost per world falls with batch size until the GPU saturates. At 2¹³
  worlds on hard clutter, per 100 ms boundary: MuJoCo fixed 11 µs per
  world, MuJoCo error control 279 µs, fixed ICF 484 µs, ICF error control
  1.35 ms (soft: 5, 27, 284, 759 µs); fixed ICF and ICF error control
  saturate from 2¹⁰ worlds.
* Under point contact our ICF step costs ~44× MuJoCo's per world at 2¹³
  worlds (fixed step) and ~5× under error control. Not the Newton tolerance
  (10⁻⁵…10⁻⁸ changes wall by ≤ 5 % at 1024–4096 worlds, though up to +30 %
  in the 64-world 1 ms cells, `tables/newton_tolerance_probe.md`): it
  is the cost of resolving stiff point contact to the model's compliance
  with a convex Newton solve, and a batch pays for its slowest world.
* Run-to-run spread over the three trials: ≤ 2 % for fixed MuJoCo, ≤ 8 %
  for fixed ICF, ≤ 15 % under error control.

### Realized stiffness (`figures/stiffness_sweep.pdf`)

One 65 g sphere at rest, k requested from 10³ to 10⁸ N/m, penetration over
the model's m·g/k (1 = the model), the axis of Fig. 18 in the ICF paper.

* ICF realizes the requested stiffness up to 10⁷ N/m (ratio 0.99) at
  δt = 10 ms, at 1 ms and under ε = 10⁻³ alike — the curves coincide — and
  reads 0.87 at 10⁸, the float32 floor of the Newton solve. The stiffness
  is a property of the model, not of the step.
* MuJoCo realizes k only while τ(k) ≥ 2δt: up to ~10³ N/m at δt = 10 ms and
  10⁵ N/m at 1 ms; beyond, penetration floors at the clamp (57× the model
  at k = 10⁵ and 10 ms) and grows ∝ k. Error control at ε = 10⁻³ does not
  recover it (17× at k = 10⁵): the controller sizes steps by position error,
  the clamped contact is self-consistent at those steps, and the softening
  is invisible to the norm. At ε = 10⁻⁵ it recovers k = 10⁵ (1.2×) and then
  floors where fixed 1 ms does — tighter tolerance buys back stiffness only
  as far as the steps it drives the solver to.

### Determinism (`tables/determinism_probe.md`)

Two identical arms from the same state: the ball reproduces bit for bit on
every arm; on clutter neither contact solver does — GPU reduction order in
the contact solve differs run to run and the pile amplifies it, to
millimetres within 0.3 s on soft clutter for ICF (micrometres for MuJoCo)
and to centimetres within 0.5 s on hard clutter for both (24 mm / 2.7 µm
soft, 150 / 94 mm hard after 1 s). Two training runs with the same seed are
therefore not the same run under clutter contact on either backend, and any
comparison against a reference trajectory has this noise as its floor: the
consistency bench measures that floor as its reference-restart row (exactly
zero on the ball for both backends) and its self-check asserts the floor's
magnitude reproduces within 10× run to run (exact determinism is not a
property this system has) and sits ≥ 10× below the coarsest knob's
deviation.

### Momentum (`tables/momentum_probe.md`)

Two spheres collide head-on with gravity off: every arm conserves the pair's
linear momentum to ≤ 10⁻⁵ (ICF ≤ 1.1×10⁻⁷ fixed, exactly zero under error
control) — the
per-world step controller injects none.

### Self-consistency (`figures/consistency.pdf`)

Position deviation from a δt = 0.1 ms reference of the same model after
0.1 s windows restarted from the reference — the ℓ∞ over bodies the error
controller itself uses, averaged over 20 windows of the 2 s drop, 8 scenes
— against wall time per simulated second, every point labeled. Each arm is
compared with its own model's reference, so the figure ranks convergence
and cost, not fidelity to the physical model (that is
`figures/stiffness_sweep.pdf` and the artifact rows). The δt = 0.1 ms row
(hollow marker, dotted line) is the reference restarted against itself:
the instrument's floor, the solvers' run-to-run noise amplified over the
window (`tables/determinism_probe.md`) — 4.7 µm (ICF) and 0.4 µm (MuJoCo)
mean on soft clutter, 1.8 mm and 0.4 mm on hard clutter. A deviation within
a few × of the floor is not a step-size measurement. Idle GPU, one run.

* Soft clutter (floor ≤ 5 µm): both fixed-step solvers converge —
  ICF 5.2 mm at 10 ms → 0.62 mm at 0.5 ms, MuJoCo 1.7 → 0.086 mm — and
  under error control the requested ε tracks the measured deviation
  (ICF: 1.8 mm at ε = 10⁻³, 0.15 mm at 10⁻⁵). At matched cost the two
  ICF modes are close (ε = 10⁻³: 1.8 mm at 0.89 s vs fixed 1 ms 1.3 mm at
  1.06 s; ε = 10⁻⁴: 0.64 mm at 2.0 s vs fixed 0.5 ms 0.62 mm at 1.9 s):
  for ICF, error control matches, and does not beat, the fixed ladder on
  this bench — its saving is elsewhere (the settled phase,
  `figures/realtime_trace_n64.pdf`). MuJoCo error control undercuts its
  own fixed line at tight ε (ε = 10⁻⁴: 79 µm at 0.37 s, where the fixed
  ladder's cost–deviation line gives ~0.21 mm — a 2.6× win, growing to
  ~3× at 10⁻⁵).
* Hard clutter (chaotic, floor 0.4–1.8 mm mean): the coarse end is a
  step-size measurement — ICF 21 mm at 10 ms → 9.2 mm at 1 ms → 5.6 mm at
  0.5 ms, MuJoCo 8.4 → 2.6 → 1.4 mm, MuJoCo at 1.8–2.7× lower cost for the
  same δt; the requested ε is not the measured deviation there (ICF 5.1 mm
  at ε = 10⁻³, amplified by the pile). The tight end sits within 2–3× of
  the floor (ICF ε = 10⁻⁵: 3.7 mm at 13.5 s; MuJoCo ε = 10⁻⁵: 1.0 mm at
  6.9 s, no better than its ε = 10⁻⁴) and ranks nothing. In the middle,
  ICF error control at ε = 10⁻³ (5.1 mm, 1.75 s) sits on fixed ICF's
  0.5 ms point (5.6 mm, 3.1 s) at 1.8× less cost — the one clear EC win on
  this scene — while MuJoCo error control at ε = 10⁻³ (2.2 mm, 1.6 s)
  matches fixed 1 ms (2.6 mm, 0.9 s) at higher cost: an impact-dominated
  window forces small steps everywhere, and the saving is in the settled
  phase.

### Actuated push (`figures/actuated.pdf`, `figures/actuated_chatter.pdf`; trace in `tables/actuated_trace.md`)

One world, k = 10⁵ N/m, μ = 0.5, 300 mm/s; targets held at the 100 Hz
boundary as a policy's would be. Data in `part1_actuated.csv` (80 cells:
5 gains × 2 backends × 4 fixed steps and 4 tolerances).

* **Stability.** ICF is stable in all 40 cells. MuJoCo blows up in 6:
  K_p = 10⁵ at δt = 10 and 5 ms, K_p = 10⁶ at 10, 5 and 2 ms and under
  error control at ε = 10⁻¹ — the joint gain is explicit in MuJoCo's step
  (√(K_p/m)·δt ≳ 2 diverges: 10⁵ needs δt ≤ 2 ms, 10⁶ δt ≤ 1 ms). Error
  control at ε = 10⁻¹ on K_p = 10⁵ survives but throws the box 1.6 m
  (lift 19 cm).
* **The pushed box.** ICF slides it flat at every gain, step and tolerance:
  lift ≤ 0 (it stays at its 25 µm resting depth, m·g/(4k) exactly), pitch
  rate ≤ 0.02 rad/s, vertical velocity ≤ 0.4 mm/s (the K_p = 10⁶ cells;
  < 0.2 below), displacement 0.280 m as
  commanded for K_p ≥ 10³ (0.235 m at K_p = 10², where the 100 N/m
  controller cannot exceed friction until it lags 5 cm). MuJoCo's box rocks
  and hops in every stable cell — lift 2–21 mm and pitch rate 0.7–3.4 rad/s
  at K_p ≤ 10⁴, 3.8–21 mm at 10⁵ (the 21 mm cell is EC ε = 10⁻²),
  10–58 mm at 10⁶, with the tip climbing onto
  the box at K_p = 10² (δt = 5, 2 ms) — and error control does not remove
  it (ε = 10⁻⁴: 1.7–10 mm). A 10 cm cube pushed at mid-height with μ = 0.5
  slides flat (tipping needs the push above its top face); the hop is a
  sliding-contact behaviour of the soft constraint (`tables/actuated_trace.md`:
  with the push frozen neither backend moves the box).
* **Tip penetration.** ICF ≤ 0.41 mm at every cell against a quasi-static
  push depth of 49 µm (the maximum is the ramming impact, 0.3 m/s into a
  1 kg box). MuJoCo ≤ 0.6 mm where its box stays near flat (K_p ≥ 10⁴,
  δt ≤ 2 ms); at K_p ≤ 10³ the reading (up to 11 mm) is the horizontal
  overlap of the tip with a pitched, lifted box, not a compliance.
* **Resolved chatter under held targets.** At K_p ≥ 10⁵ each 3 mm target
  step is a ≥ 300 N kick on the 0.1 kg tip. Both solvers resolve the
  resulting tip–box chatter as the step shrinks — ICF 0 at 10 ms, 0.08 m/s
  RMS at 5 ms, 0.20 at 2 ms, 0.27 at 1 ms for K_p = 10⁵ (0.28–0.30 at 10⁶);
  MuJoCo 0.36 at 1 ms — and the 10 ms step integrates it away entirely:
  a policy trained at 10 ms never sees the contact its own gains excite.
  ICF error control at ε ≤ 10⁻³ sits at the 5 ms level (0.08) and resolves
  it only at ε = 10⁻⁴ (0.26): a position norm does not see the velocity
  chatter of a light tip.
* **Cost.** One world, 0.06–0.5 s per simulated second in every cell — the
  launch-latency floor; this scene does not reproduce the 2048-environment,
  7-DoF regime in which MuJoCo error control took ~10× longer per iteration
  than ICF error control in training, and makes no claim about it.
