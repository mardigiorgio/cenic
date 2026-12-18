#!/bin/bash
# Fresh, full-episode PPO from home. Run TASK=pour|sort|fruit scripts/experiments/trossen_lbm.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$(printf '%s:' "$PWD"/source/*/)$PWD/../newton-adaptive:$PWD/../icf_warp_adaptive:$PWD/../sap_warp${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
export S2R_RIG_PROFILE=slow S2R_HANG_DISCOVERY=1 S2R_HANG_HELD_FRACTION=0
source scripts/experiments/trossen_rig_profile.sh
if [[ "${1:-}" == test ]]; then
    shift
    exec ./isaaclab.sh -p -m pytest -q source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_lbm/tests "$@"
fi
case "${TASK:?choose TASK=pour, sort or fruit}" in
  pour) task=PourHang; frames=960 ;;
  sort) task=UtensilSort; frames=1200 ;;
  fruit) task=FruitTransfer; frames=600 ;;
  *) echo "unknown TASK=$TASK" >&2; exit 2 ;;
esac
solver=${SOLVER:-icf}
seed=${SEED:-42}
if [[ "${1:-}" == eval || "${1:-}" == settle ]]; then
    mode=$1
    shift
    unset S2R_MEAN_ACTION_ENVS S2R_DEV_VIDEO S2R_DEV_VIDEO_NUM_ENVS
    args=(--settle)
    if [[ "$mode" == eval ]]; then
        args=(--checkpoint "${CKPT:?set CKPT to a trained model_N.pt file}")
    fi
    if [[ -n "${LBM_SUBSTEPS:-}" ]]; then
        args+=(--substeps "$LBM_SUBSTEPS")
    fi
    exec ./isaaclab.sh -p scripts/probes/probe_lbm_policy.py --task "IsaacContrib-${task}-Trossen-v0" \
        --num_envs "${NUM_ENVS:-128}" --solver "$solver" --seed "$seed" physics=newton_mjwarp "${args[@]}" "$@"
fi
if [[ -n "${CKPT:-}" || -n "${RESUME_RUN:-}" ]]; then
    echo "Training starts from scratch. Use the eval subcommand with CKPT to inspect a policy." >&2
    exit 2
fi
export S2R_MEAN_ACTION_ENVS=1 S2R_DEV_VIDEO=1
export RSL_STD_CEILING_SCHEDULE="${RSL_STD_CEILING_SCHEDULE:-0.30@450,0.16@800,0.08@1400}"
export LBM_SUBSTEPS="${LBM_SUBSTEPS:-15}"
worlds=${NUM_ENVS:-4096}
iters=${ITERS:-2400}
name="lbm-${TASK}-${solver}-k${LBM_SUBSTEPS}${RUN_SUFFIX:-}-s${seed}"
if [[ "${SMOKE:-0}" == 1 ]]; then
    worlds=64
    frames=24
    iters=2
    name="$name-smoke"
fi
export S2R_DEV_VIDEO_NUM_ENVS="$worlds"
echo "== $name on $(git rev-parse --short HEAD), worlds=$worlds, steps=$iters, video=$frames"
exec ./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task "IsaacContrib-${task}-Trossen-v0" --num_envs "$worlds" --seed "$seed" \
    --max_iterations "$iters" --solver "$solver" physics=newton_mjwarp --run_name "$name" \
    --logger wandb --log_project_name "${WANDB_PROJECT:-hardware-experiments}" \
    --video --video_length "$frames" --video_interval "${VIDEO_INTERVAL:-2400}" --viz newton "$@"
