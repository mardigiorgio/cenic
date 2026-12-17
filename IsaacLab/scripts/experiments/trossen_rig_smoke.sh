#!/usr/bin/env bash
# Local simulation only. Check the trajectory generator, then exercise all four training configs.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024 S2R_RIG_PROFILE=slow
unset RESUME_RUN RESUME_CKPT S2R_DEV_VIDEO S2R_DEV_VIDEO_NUM_ENVS
source scripts/experiments/trossen_rig_profile.sh
"$VIRTUAL_ENV/bin/python" scripts/deploy/test_rig_command_profile.py
"$VIRTUAL_ENV/bin/python" scripts/deploy/test_rig_runtime.py
for delta in 2.6 -2.6; do
  ./isaaclab.sh -p scripts/probes/probe_limiter_speed.py --moves 2 --delta "$delta" --check \
    --solver "${SOLVER:-icf}" physics=newton
done
for task in slide lift tree board; do
  TASK="$task" SMOKE=1 scripts/experiments/trossen_rig_standard.sh
done
