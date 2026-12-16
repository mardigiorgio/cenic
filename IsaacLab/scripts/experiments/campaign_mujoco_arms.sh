#!/bin/bash
# MuJoCo comparison arms of the Part 2 campaign (fixed K1/K2/K4 and
# mujoco-adaptive, seed 42, slide/lift/plate/tree), started only once the
# process given as $1 (the running hardware pipeline) has exited: one
# trainer at a time on this GPU. Same log dir and wave as the ICF ladder,
# so the launcher's resume guard skips every finished ICF rung and only the
# MuJoCo rungs run.
#   setsid nohup scripts/experiments/campaign_mujoco_arms.sh <pid> > <logdir>/mujoco_arms.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
WAIT_PID=${1:-}
if [ -n "$WAIT_PID" ]; then
  echo "[mj $(date '+%m-%d %H:%M:%S')] waiting for pid $WAIT_PID to exit"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
  echo "[mj $(date '+%m-%d %H:%M:%S')] pid $WAIT_PID gone, starting the MuJoCo arms"
fi
export CAMPAIGN_LOG_DIR=${CAMPAIGN_LOG_DIR:-$HOME/Documents/code/icra2027/runlogs/campaign_2026-09-05_restart}
export CAMPAIGN_WAVE=${CAMPAIGN_WAVE:-hull16-v3}
export CAMPAIGN_TASKS=${CAMPAIGN_TASKS:-slide lift plate tree}
export SKIP_MUJOCO=0
exec scripts/experiments/trossen_campaign.sh
