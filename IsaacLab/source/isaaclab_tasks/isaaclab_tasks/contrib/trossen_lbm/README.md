# TRI LBM Eval tasks for the Trossen left arm

These are fixed-placement, state-observed simulation tasks. PPO controls all six joints and the latched parallel gripper from the rig home pose through release. Each reset restores the scene from the same initial conditions. The policy gets three observation frames. No demonstration, action override, practice state, vision model or domain randomization is used.

| TASK | Gym ID | Episode | End-of-episode test |
| --- | --- | --- | --- |
| `pour` | `IsaacContrib-PourHang-Trossen-v0` | 32 s | The kiwi stays in the upright receiver and the released source hangs stably on the free tree. |
| `sort` | `IsaacContrib-UtensilSort-Trossen-v0` | 40 s | Both tools were extracted by the gripper, are settled in their assigned bins and the gripper has opened and withdrawn. |
| `fruit` | `IsaacContrib-FruitTransfer-Trossen-v0` | 20 s | All three fruits rolled off the manipulated board, are settled inside the receiver and the board rests on its support after withdrawal. |

Every ID also has a `-Play-v0` variant with 32 environments. The contact and object state used here require simulation. A real-robot policy would need an appropriate observation front end and separate hardware validation.

## Run

Run from `IsaacLab/` in the configured repository. Pull Git LFS assets first. Use the repository virtual environment, a CUDA GPU and an authenticated W&B session. Each training command starts a new model and logs to `hardware-experiments` with video. Set `WANDB_PROJECT` to choose another project.

```bash
TASK=pour SMOKE=1 scripts/experiments/trossen_lbm.sh
TASK=sort scripts/experiments/trossen_lbm.sh
TASK=fruit scripts/experiments/trossen_lbm.sh
```

Choose one task per run. `SMOKE=1` uses 64 worlds, two updates and a 24-frame clip. Normal runs accept `NUM_ENVS`, `ITERS`, `SEED`, `RUN_SUFFIX`, `SOLVER`, `LBM_SUBSTEPS` and `VIDEO_INTERVAL` (control steps). The recorded world uses mean actions while the other worlds explore. Training clips can cross a reset or PPO update. Metrics average the latest finished episode per world and can lag a new behavior by one episode. Checkpoints and the motion contract are in `logs/rsl_rl/trossen_lbm/<run>/`.

Use `settle` to inspect an untouched fixture. Use `eval` to measure the saved mean policy for one full episode from home per world. No optimization occurs in either mode.

```bash
TASK=fruit NUM_ENVS=32 scripts/experiments/trossen_lbm.sh settle --seconds 5 --output /tmp/fixture.json --video
export CKPT="logs/rsl_rl/trossen_lbm/<run>/model_<iteration>.pt"
TASK=sort scripts/experiments/trossen_lbm.sh eval --output /tmp/sort.json --trace /tmp/sort.npz --video
unset CKPT
```

The JSON contains final counts, task metrics, faults, motion limits and measured peaks. `--seconds` shortens a diagnostic and suppresses the full success result. `--sample` draws actions from the trained distribution. A trace saves per-world outcomes and the first eight worlds' pre-step object poses, velocities, pads, actions and joints. Set `--trace_worlds` to change that count. Quaternions are XYZW. A motion-audit failure exits with an error after saving the diagnostic. `--video` saves an MP4 next to the JSON in a `.video` directory. Add `--wandb_project hardware-experiments` to upload the evaluation and video as a separate run.

## Measure sensitivity to the integration step

The controller period is 1/30 s and the command delay is 1/90 s. The number of physics substeps per control tick must be a positive multiple of three so the delay is represented exactly. The default is 15 (450 Hz). The slow rig limits are 0.5 rad/s, 1 rad/s² and 0.3 rad command lead. These are command limits. The measured joint speeds in contact can differ.

Use one frozen checkpoint with the same seed, scene, world count, action mode and episode duration. Check its training motion contract before changing the physics resolution. The following example uses a checkpoint trained on the default fixed step.

```bash
export TASK=pour CKPT="logs/rsl_rl/trossen_lbm/<run>/model_<iteration>.pt" NUM_ENVS=128
LBM_SUBSTEPS=15 scripts/experiments/trossen_lbm.sh eval --output /tmp/k15.json
LBM_SUBSTEPS=30 scripts/experiments/trossen_lbm.sh eval --output /tmp/k30.json
LBM_SUBSTEPS=60 scripts/experiments/trossen_lbm.sh eval --output /tmp/k60.json
SOLVER=icf-adaptive LBM_SUBSTEPS=15 scripts/experiments/trossen_lbm.sh eval --output /tmp/adaptive.json
../.venv/bin/python scripts/probes/compare_lbm_results.py /tmp/k15.json /tmp/k30.json /tmp/k60.json /tmp/adaptive.json
unset TASK CKPT NUM_ENVS
```

The probe compares each new TRI hull with Newton’s imported collider and fails if a supporting plane differs by more than 0.01 mm. The comparison rejects different checkpoint hashes, hulls, initial poses, runtime object masses, action modes, seeds and controller settings. Lost and gained counts refer to the same world indices in the first file. The separate fault column covers pairs with a fault in either run. Inspect which event first changes as the step is refined. Check convergence of the fine-step runs and review their motion audits before attributing a difference to integration. Repeated fixed placements measure numerical repeatability. They cannot establish accuracy on hardware or generalization to new placements.

## Passive integration check

Keep both utensils in the mug with the arm parked. Capture every world for six seconds. These trials expose step sensitivity before the actor can amplify a small difference through feedback.

```bash
export TASK=sort NUM_ENVS=64
for solver in icf icf-adaptive; do
    steps="3 15 30 60"
    if [[ "$solver" = icf-adaptive ]]; then steps="3 15"; fi
    for k in $steps; do
        for rep in 1 2; do
            name="/tmp/still-$solver-$k-$rep"
            SOLVER=$solver LBM_SUBSTEPS=$k scripts/experiments/trossen_lbm.sh settle --seconds 6 \
                --trace_worlds 64 --trace "$name.npz" --output "$name.json"
        done
    done
done
../.venv/bin/python scripts/probes/compare_lbm_settling.py /tmp/still-icf-*.json --start_s 1 --output /tmp/early.json
../.venv/bin/python scripts/probes/compare_lbm_settling.py /tmp/still-icf-*.json --output /tmp/late.json
unset TASK NUM_ENVS
```

The comparison reports root speed and handle or rim motion over one second at 30 Hz. It defaults to the final second. `--start_s 1` examines the interval from one to two seconds after reset. It computes a separate temporal RMS for each world, then takes the median across worlds. Each handle sample is 45 mm along the utensil’s local X axis, near the end of the plastic grip.

The second table compares mean tip positions at matching world indices. It pools distances from every distinct pair of trials at the specified solver and resolution settings. Two replicates per setting give one pair within each setting and four across settings. These pairs share trials. The reported percentiles and fractions describe the observed differences. ICF's GPU reductions can differ in floating point order, so a fixed seed alone does not guarantee identical contacts. None of the solvers is assumed to be ground truth.

For example, on the RTX 5090 with the full hulls from `fff70be`, seed 42 and two runs of 64 worlds per setting, the matched medians from 1 to 2 s were as follows. The frequencies refer to physics steps. The arm was parked throughout.

| Trial pair | Fork tip (mm) | Spoon tip (mm) | Mug rim (mm) |
| --- | ---: | ---: | ---: |
| ICF 450 Hz repeat | 2.35 | 1.67 | 0.11 |
| ICF 90 vs 450 Hz | 19.33 | 11.24 | 1.90 |
| ICF 450 vs 900 Hz | 6.91 | 2.22 | 0.18 |
| ICF 900 vs 1800 Hz | 5.43 | 2.69 | 0.15 |
| ICF 1800 Hz repeat | 1.18 | 0.98 | 0.05 |
| Adaptive 450 Hz repeat | 1.83 | 1.39 | 0.17 |
| Adaptive 90 vs 450 Hz | 5.18 | 8.07 | 0.98 |
| Adaptive 450 vs ICF 1800 Hz | 5.28 | 3.35 | 0.17 |

The differences arise before the hand arrives. Even the change from 900 to 1800 Hz exceeds the repeat variation on the fork. These measurements alone cannot tell which grip is closer to the lab setup.

## Fixtures and scoring

Positions below are in metres in the [rig frame](../trossen_mug_lift/REAL_SETUP.md). The left base plate centre is at (−0.020, 0.4575). Positive X points away from the camera masts, positive Y toward the left arm, and the tabletop is at Z = 0.020. All task objects move under physics. A fallen tree, mug or bin does not terminate an episode. Early resets are reserved for robot, command and physics faults.

**Pour and Hang.** The white Inomata source at (−0.020, 0.000) has its handle toward −Y. The loose fake ripe kiwi starts inside it. The receiving Inomata mug is at (−0.145, −0.155) with its handle toward +Y. The Dorhors tree at (0.200, −0.200) has the TRI mass. The source must lift with the kiwi aboard. The kiwi must cross the source rim outward under a tilted grasp and then cross the moving receiver rim inward. Table contact and a toppled receiver invalidate the transfer. Nine quiet contact samples are needed in the receiver before the handle can earn branch-entry credit. A valid entry, release, tree support and a continuous one-second hang are required. The tilt reward depends on how far the inner finger projects into the mug under load and whether that finger leaves the downhill side free. Check `loaded_lift`, `pinch_depth_mm`, `shallow_lift`, `free_outlet`, `pad_pressing_kiwi`, `pour_exit`, `rim_entry`, `catch`, `kiwi_retained`, `thread_attempt` and `hang_success`. Returning home is tracked separately by `hung_and_home`.

**Utensil Sorting.** Stand the two Cambridge Jubilee blue-handled tools head down in one Inomata mug at (−0.020, 0.060), fork toward −X and dinner spoon toward +X. Both Amuse large bins have their long axis along Y. The fork belongs in the blue bin at (−0.205, 0.045) and the spoon in the red bin at (0.165, 0.045). Either order is allowed. The approach score counts the better handle until a utensil settles in its bin. The grasp must start with the head inside the upright mug. A secure grip requires a latched close, a gap below 26 mm and opposing pad forces for four consecutive samples. An open gripper can otherwise jam the tilted shaft against both fingers. The clean-clearance metric checks for ten samples with the holder steady and the other tool still inside or already sorted. A centre point over a bin is insufficient. Every extreme point of its collision geometry must fit inside the tilted walls and below the lip. Each tool needs 12 quiet, supported, released samples followed by 18 samples of simultaneous completion with the cup upright. Check the per-tool metrics, `one_sorted`, `both_in` and `success_rate`.

**Fruit Transfer.** Rest the OXO plastic board at (−0.020, −0.140) with its long edge along X. The red Amuse large support is at (−0.020, −0.150) and the blue receiver at (−0.020, −0.320). Both face up, long sides along X. The board overlaps the receiver's near rim by about 31 mm. Lay a red sweet Crispin apple, a ripe kiwi and a second apple on their sides across the board at Y = −0.152 and X = −0.091, −0.020 and 0.051. The arm must lift the accessible edge. Each fruit needs both travel and rotation toward the outlet near the deck, then a stable landing inside the bin. Direct arm contact with fruit invalidates the episode. Check `pad_depth_mm`, `deep_support`, `board_lift`, `board_tilt`, `direct_touch`, per-fruit roll and containment, `three_in` and `success_rate`.

## Asset provenance and tests

The mugs and tree use the existing Trossen task assets. The additional USDA assets are derived from the [TRI LBM Eval 1.1.0 release](https://github.com/ToyotaResearchInstitute/lbm_eval/releases/tag/1.1.0). The converter verifies the wheel digest, reads SDF inertias and collision geometry, then writes convex parts in the original frames. The fork uses TRI’s medium-resolution collision mesh because the low version joins its tips. The four fork tines, spoon sections, floor and four bin walls remain separate. Contact geometry is a convex approximation. Each part explicitly permits enough vertices for Newton to preserve its hull. The default 64-vertex limit can change both a grip and a rolling surface by millimetres. The two upstream license files are in `assets/`.

```bash
pkg=source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_lbm
../.venv/bin/python "$pkg/assets/build.py" /path/to/lbm_eval_models-1.1.0-py3-none-any.whl --output /tmp/lbm-assets
scripts/experiments/trossen_lbm.sh test
```

### Shared OXO board

BoardPick in the dish rack and Fruit Transfer reference the same TRI OXO plastic cutting board hull. Its dimensions are 376 × 265 × 12.75 mm. The source SDF assigns 69.7 g and friction 0.15. Check the mass against the physical lab board before hardware use. The previous BoardPick box used a density estimate of about 946 g for the whole board.

For a separate mass sensitivity check, use the same Fruit Transfer checkpoint with and without `--board_mass_kg 0.945516` on the evaluation command. The probe scales inertia proportionally and records the actual masses. The resolution comparison rejects mixed masses. This option is unavailable for training.

The upright USD references the original hull and rotates the principal axes with it. BoardPick keeps its centred frame with the long edge horizontal and the short edge vertical. The grasp test uses the new thickness. When loading legacy BoardPick starts, the two carriages accommodate the extra thickness and the board centre rises 0.5 mm to keep the lower edge on the wire supports. The three LBM tasks never use those recordings.

With the slow rig profile loaded, check that the OXO stays in the original slot using the nominal material, unperturbed rack placement, home pose and no mid-episode resets.

```bash
./isaaclab.sh -p scripts/probes/probe_board_settle.py --solver icf --num_envs 64 --seconds 4 physics=newton_mjwarp
./isaaclab.sh -p scripts/probes/probe_board_settle.py --solver icf-adaptive --num_envs 64 --seconds 4 physics=newton_mjwarp
```
