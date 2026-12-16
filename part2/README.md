# Part 2: the training campaign

Per task, the campaign trains under fixed-step ICF at three step sizes (K1, K2, K4) and under adaptive
ICF, three seeds each. The MuJoCo arms run only with `SKIP_MUJOCO=0`.

| What | Where |
|---|---|
| Task packages (lift, slide, plate rack, flip, mug rack, mug tree) | `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_*` |
| Campaign launcher | `IsaacLab/scripts/experiments/trossen_campaign.sh` |
| Probes | `IsaacLab/scripts/probes/` |
| Exported learning curves | `part2/results/campaign_2026-09-05_v3/` |
| Constants and run list | `part2/P2_constants_and_comparisons.md`, written by `part2/build_p2_constants.py`; `part2/HYPERPARAMETERS.md` |
| Run records | `IsaacLab/logs/rsl_rl/<task>/` on the training machine; W&B projects `icra2027-<task>` |
