# cenic

Research code for per-world adaptive time stepping in GPU rigid-body simulation, and for training
manipulation policies on it. Each parallel world advances with its own inner time step between fixed
control boundaries, chosen by a step-doubling error controller (CENIC, arXiv:2511.08771) around the ICF
convex contact solver (arXiv:2312.03908).

The repository holds the whole stack in one tree and one Python environment: the simulator pieces, the
tasks, the training entry points, and the experiments.

## Layout

| Path | Contents | Based on |
|---|---|---|
| `IsaacLab/` | Isaac Lab fork: tasks, training and evaluation entry points, the bridge from the environment to Newton, probes, launchers | `isaac-sim/IsaacLab` main at `47bf8f6aeb` |
| `newton-adaptive/` | Newton fork: collision detection, `SolverMuJoCoAdaptive` | `newton-physics/newton` main at `71fe5e6388` |
| `icf_warp_adaptive/` | ICF contact solver (`SolverICF`) and its adaptive stepping (`SolverICFAdaptive`) | `vincekurtz/icf_warp` dev at `7b324b2ad0` (a private repository) |
| `sap_warp/` | SAP contact solver (`SolverSAP`), which the Newton fork wraps as `SolverSAPAdaptive` | `sap-sim/sap_warp` main at `c0c861cd37` |
| `install/` | `install.sh`, `verify.py`, pinned versions, patches to installed packages | |
| `part1/` | Solver-only experiments: benchmarks, result tables, figures | |
| `part2/` | Training-campaign results and the constants behind them | |
| `pyproject.toml`, `uv.lock` | The locked part of the environment | |

The four component folders keep the names of the repositories they came from. Each import commit
records its source commit and lists what was left out; see `git log`. The complete history of those
repositories, every branch, is attached to the `history-2026-12-16` release as one git bundle each.

## Install

Needs Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), git-lfs, and about 60 GB of disk (the
environment alone is 29 GB). `install.sh` warns when the NVIDIA driver is older than 580.

```shell
git lfs install
git clone <this repository> cenic
cd cenic
bash install/install.sh
```

The script builds `.venv` at the repository root and ends by running `install/verify.py`, which fails
unless `newton`, `icf_warp`, the SAP solver and the Isaac Lab packages all load from this tree, the
USD assets are real files rather than LFS pointers, and the three patches are applied. It is safe to
re-run.

After the install, a plain `uv sync` removes the Isaac Lab packages, because the lock does not name
them. Use `uv sync --inexact`, or run `install/install.sh` again.

The component folders still carry the `pyproject.toml` and `uv.lock` of their upstreams. Running
`uv sync` or `uv run` inside one of them builds a second environment there, resolved from that
folder's own pins instead of this repository's; use the root `.venv` for everything.

### What the environment is made of

| Layer | Fixed by | Contents |
|---|---|---|
| Locked | `uv.lock` | Isaac Sim 6.0.0.1, PyTorch 2.10.0 (cu128), Warp 1.16.0, MuJoCo and MuJoCo Warp 3.11.0, the Newton fork as an editable install, pytest, pre-commit, pandas, python-docx |
| Isaac Lab | `install/constraints.txt` | The packages `IsaacLab/isaaclab.sh -i` installs: the Isaac Lab packages as editable installs from `IsaacLab/source`, rsl-rl-lib 5.4.1, gymnasium, wandb and the rest |
| Patches | `install/patches/` | Three edits to installed packages, below |

| Patch | Changes | Reason |
|---|---|---|
| `rsl_rl_lcp.patch` | `rsl_rl/algorithms/ppo.py`: adds a gradient penalty on the policy's log-probability with respect to the observations to the PPO loss, coefficient 0.002 (Lipschitz-constrained policies, arXiv:2410.11825) | Smoother actions. The PPO update is therefore not stock rsl_rl |
| `kit_usd_config_thread_limit.patch`, `kit_simulation_app_thread_limit.patch` | Two places where Kit sets `PXR_WORK_THREAD_LIMIT` | They overwrote the value a launcher exports; with the patches the caller's value wins |

The ICF and SAP solvers have no installed package. The Isaac Lab physics bridge and the `part1`
benchmarks put `icf_warp_adaptive/` on `sys.path`, and the Newton fork does the same for `sap_warp/`;
`ICF_WARP_PATH` and `SAP_WARP_PATH` point them at other checkouts.

## Train a policy

Launchers live in `IsaacLab/scripts/experiments/` and are run from the `IsaacLab` folder; they default
to the environment at `../.venv`. `trossen_rig_standard.sh` is the current one, and its header lists
every option.

```shell
cd IsaacLab
SMOKE=1 TASK=tree scripts/experiments/trossen_rig_standard.sh    # 64 worlds, 2 iterations, TensorBoard
TASK=board scripts/experiments/trossen_rig_standard.sh           # full run, logs to Weights & Biases
```

A full run needs `wandb login` first. Run folders go to `IsaacLab/logs/rsl_rl/`; with `DETACH=1` the
console log goes to `runlogs/` at the repository root. Neither is tracked.

`--solver` selects the physics stepping (`IsaacLab/source/isaaclab_tasks/isaaclab_tasks/utils/physics_presets.py`):

| Value | Stepping |
|---|---|
| `mujoco` | MuJoCo Warp, fixed step |
| `mujoco-adaptive` | MuJoCo Warp under the per-world step-doubling controller |
| `icf` | ICF, fixed step |
| `icf-adaptive` | ICF under the per-world step-doubling controller |
| `sap` | SAP, fixed step |
| `sap-adaptive` | SAP under the per-world step-doubling controller |

## Where a training step spends its time

One training iteration goes through these files, outermost first:

1. `IsaacLab/scripts/experiments/trossen_rig_standard.sh` sets the task options and calls
   `IsaacLab/scripts/reinforcement_learning/train.py`.
2. `IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py` resolves the task
   config, applies `--solver`, builds the environment and calls `OnPolicyRunner.learn` from rsl_rl.
3. The environment is Isaac Lab's manager-based RL environment
   (`IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py`). The tasks, with their
   observation, reward, reset and action terms, are in
   `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_*`.
4. `IsaacLab/source/isaaclab_newton/isaaclab_newton/physics/newton_manager.py` steps the physics:
   `NewtonManager.step` runs collision detection and then the solver step. `mjwarp_manager.py` beside
   it builds the solver that `--solver` names.
5. Collision detection is Newton's `CollisionPipeline`
   (`newton-adaptive/newton/_src/sim/collide.py`, `newton-adaptive/newton/_src/geometry/`).
6. The contact solve is `icf_warp_adaptive/icf_warp/`: `solver.py` (the fixed-step pipeline),
   `solver_adaptive.py` (the step-doubling controller around it), `solve.py` and `kernels_*.py` (the
   Newton iterations of the convex solve), `patches.py` (contact patches), `blocked_cholesky.py` (the
   linear solve).

rsl_rl prints the split for every iteration in the training log: `Collection time` is the rollout
(policy inference plus steps 3 to 6), `Learning time` is the PPO update.

The solver can be worked on without Isaac Lab; see `icf_warp_adaptive/README.md` and
`icf_warp_adaptive/docs/benchmarking.md`. Use the root environment for it:

```shell
cd icf_warp_adaptive
../.venv/bin/python -m pytest
../.venv/bin/python benchmark_newton.py --example robot_cartpole --solvers icf,mujoco
```

## What differs from upstream

For the three public upstreams, the changes are one command away:

```shell
git fetch --depth 1 https://github.com/isaac-sim/IsaacLab.git 47bf8f6aeb80b2a5dbe272b0f3bf180bfe83c125
git diff --stat FETCH_HEAD HEAD:IsaacLab

git fetch --depth 1 https://github.com/newton-physics/newton.git 71fe5e63889e1368e186882dfb000623b4c9a434
git diff --stat FETCH_HEAD HEAD:newton-adaptive

git fetch --depth 1 https://github.com/sap-sim/sap_warp.git c0c861cd37b23b3213062f3fcecf7a3c05b17787
git diff --stat FETCH_HEAD HEAD:sap_warp
```

In short:

- `IsaacLab/`: the Trossen and G1 tasks (`contrib/trossen_*`, `contrib/g1_29_dofs`,
  `contrib/g1_spatula_lift`), `scripts/probes`, `scripts/experiments`, the `--solver` option, and
  changes to the Newton bridge in `source/isaaclab_newton`.
- `newton-adaptive/`: `newton/_src/solvers/mujoco/solver_mujoco_adaptive.py`,
  `newton/_src/solvers/adaptive_boundary.py`, the SAP shim in `newton/_src/solvers/sap/`, changes to
  the collision pipeline (`broad_phase_sap.py`, `narrow_phase.py`, `contact_reduction_global.py`,
  `sdf_contact.py`, `sim/collide.py`), probes in `tools/probes`, and the LBM asset sources in
  `scripts/assets/lbm`.
- `icf_warp_adaptive/`: `icf_warp/solver_adaptive.py` and `adaptive_params.py`, changes across the
  solve kernels, and `DEVIATIONS.md`, which lists where the adaptive solver departs from the CENIC
  paper.
- `sap_warp/`: changes to the solver kernels and its Newton runtime under `sim/`, and to
  `sap_with_newton.py`.

## Experiments

- `part1/`: solver-only comparisons. `part1/bench/benchmarks/` holds the benchmark scripts,
  `part1/bench/results/` their CSVs, figures and `PART1.md`, which states how to regenerate the
  figures and numbers from the CSVs.
- `part2/`: the training campaign. `part2/README.md` says where each piece lives;
  `part2/results/campaign_2026-09-05_v3/` holds the exported learning curves.
- Rig-standard tasks (cutting board out of the rack, mug onto the tree): the recipe is documented in
  `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_mug_slide/RIG_STANDARD.md`.

## Not in this repository

- The robot-side runtime and the exported policies for the Trossen rig.
- Training run folders, checkpoints and console logs.
- The system-identification pipeline and the paper, which have their own repositories.

## Known gaps

- The pre-commit configurations inside `IsaacLab/` and `newton-adaptive/` assume their folder is the
  repository root (license header path, helper scripts) and fail when run from here. There is no
  root configuration yet.
- The GitHub workflows inside the component folders do not run from a subfolder.
- `part1/report/build_p1_design_doc.py` links to commits of the former `icra2027` repository on
  GitHub; those links no longer resolve.
- Four tests of the Newton fork fail, here and in the fork's own repository: two each in
  `newton/tests/test_adaptive_dt_histogram.py` and `newton/tests/test_adaptive_sap.py`. They exercise a
  `landed_fraction` option that the adaptive solvers on this branch do not have. Reproduce with
  `cd newton-adaptive; ../.venv/bin/python -m pytest newton/tests/test_adaptive_dt_histogram.py newton/tests/test_adaptive_sap.py`.

## Licenses

Each component folder carries the license of its upstream: `IsaacLab/LICENSE`,
`newton-adaptive/LICENSE.md`, `icf_warp_adaptive/LICENSE`, `sap_warp/LICENSE`.
`newton-adaptive/scripts/assets/lbm` holds third-party object models; `fetch_lbm_spatula.py` under `contrib/g1_spatula_lift/assets` names their
source, the `lbm_eval` release of the Toyota Research Institute.
