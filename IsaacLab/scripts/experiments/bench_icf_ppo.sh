#!/usr/bin/env bash
# Run the standard tree task twice with identical physics limits and PPO settings.
# From the repo root, bash IsaacLab/scripts/experiments/bench_icf_ppo.sh
# Set PPO_ONLY=1 to keep physics, observation handling and batch caching
# identical and isolate the single-forward update against the previous patch.
set -euo pipefail
ppo_only=${PPO_ONLY:-0}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root=$(cd .. && pwd)
base=${BASE_REF:-22450f4123e207ab5bbc6c7c85e023aeb87a8fcd}
n=${NUM_ENVS:-4096}
iterations=${ITERS:-13}
seed=${SEED:-42}
export CENIC_PPO_WARMUP=${CENIC_PPO_WARMUP:-3}
if (( iterations <= CENIC_PPO_WARMUP )); then echo "ITERS must exceed CENIC_PPO_WARMUP" >&2; exit 2; fi
export VIRTUAL_ENV=${VIRTUAL_ENV:-$root/.venv}
export ICF_MAX_RIGID_CONTACT=1024 TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1
export S2R_CMD_VEL_CAP=${S2R_CMD_VEL_CAP:-1.0} S2R_CMD_ACC_CAP=${S2R_CMD_ACC_CAP:-4.0} S2R_GRIP_BINARY=${S2R_GRIP_BINARY:-1}
# Keep the held-state initialization of the standard launcher, including row zero.
export S2R_DEV_VIDEO=1 S2R_DEV_VIDEO_NUM_ENVS="$n"
unset S2R_ARM_RELATIVE_STEP
out=${RESULTS_DIR:-$root/runlogs/ppo-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
out=$(cd "$out" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
if [[ "$ppo_only" == 1 ]]; then
    git -C "$root" rev-parse HEAD HEAD > "$out/revisions.txt"
else
    git -C "$root" archive "$base" icf_warp_adaptive/icf_warp | tar -x -C "$tmp"
    git -C "$root" rev-parse "$base" HEAD > "$out/revisions.txt"
fi
for version in before after; do
    export CENIC_PPO_SHARE=1
    if [[ "$version" == before ]]; then export CENIC_PPO_SHARE=0; fi
    if [[ "$version" == before && "$ppo_only" != 1 ]]; then
        export ICF_WARP_PATH="$tmp/icf_warp_adaptive" CENIC_FAST_PPO=0 CENIC_TREE_CONSTANTS=0
    else
        export ICF_WARP_PATH="$root/icf_warp_adaptive" CENIC_FAST_PPO=1 CENIC_TREE_CONSTANTS=1
    fi
    export CENIC_PPO_PROFILE="$out/$version.json"
    ./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl \
        --task IsaacContrib-MugHang-Trossen-Std-v0 --num_envs "$n" --seed "$seed" \
        --max_iterations "$iterations" --solver icf-adaptive physics=newton \
        --run_name "bench-icf-$version-$n-s$seed" --logger tensorboard --viz none \
        2>&1 | tee "$out/$version.log"
done
"$VIRTUAL_ENV/bin/python" - "$out" "$ppo_only" <<'PY'
import json, sys
from pathlib import Path
from statistics import mean

out = Path(sys.argv[1])
a, b = [json.loads((out / f"{v}.json").read_text()) for v in ("before","after")]
for key in ("worlds", "iterations", "steps_per_env", "task", "device", "transitions"):
    assert a[key] == b[key], key
assert a["fast_ppo"] == (sys.argv[2] == "1") and b["fast_ppo"]
assert not a["shared_actor"] and b["shared_actor"], "Check PPO patch installation and actor eligibility."
for name, report in zip(("Before","After"), (a,b)):
    print(name, round(report["transitions_per_s"],1), "transitions/s")
    for field in ("rollout_ms","gae_ms","update_ms"):
        print(field, round(mean(x[field] for x in report["samples"]),2))
print("PPO update speedup", round(sum(x["update_ms"] for x in a["samples"]) /
                                   sum(x["update_ms"] for x in b["samples"]), 3), "x")
print("Overall speedup",round(a["wall_s"]/b["wall_s"],3), "x")
print("Results in", out)
PY
