#!/bin/bash
# The flip rung of the CENIC campaign at a longer horizon (FLIP_ITERS,
# default 3000). The flip's FSM economy finishes walking its curriculum
# phases at ~900 iterations and completion compounds after that
# (b4620a842f: 20% -> 60%), so the campaign's 1000-iteration horizon leaves
# every flip arm mid-climb (task_complete 0.17-0.30 at 1000 in hull16-v3).
# Same ladder, seeds, rungs and tags as trossen_campaign.sh; run names carry
# a "-<N>k" suffix and the wave defaults to flip<N>k-v1 (the stamp loop reads
# a wave from a tag ending in -vN), so nothing collides with the
# 1000-iteration flip runs already on W&B.
#
# Launch (detached, own log dir):
#   CAMPAIGN_LOG_DIR=$HOME/Documents/code/icra2027/runlogs/campaign_2026-09-08_flip3k \
#     setsid nohup scripts/experiments/trossen_campaign_flip_long.sh > /dev/null 2>&1 &
#
# Derived from trossen_campaign.sh, whose notes follow.
# The CENIC campaign, encoded: per task, {K1, K2, K4} x seeds {42, 43, 44},
# then adaptive x the same seeds (Marco, 2026-09-05). Multi-seed because same-seed GPU runs are samples (the 08-31
# audit); the wall-matched arm was cut (Marco, 2026-09-02); the MuJoCo arms
# are skipped unless SKIP_MUJOCO=0 (Marco, 2026-09-05); K6 gave way to K4 as
# the finest rung (Marco, 2026-09-05).
# Tasks in Marco's order (2026-09-05): slide, lift, plate, tree, flip.
#
# NOT LAUNCHED BY ANYTHING AUTOMATICALLY. Preflight, in order, before
# invoking:
#   1. scripts/probes/probe_campaign_coefficients.py exits 0 (invariants),
#   2. Marco's mug-lift scene pass is merged,
#   3. flip settle + reward-smoke gates have passed,
#   4. GOAL_SPEED in the slide cfg is Marco-confirmed,
#   5. no other trainer owns the GPU.
#
# Invariants encoded here, asserted by the probe: seed 42, 2048 envs, no
# DR, 30 Hz control at every rung, single W&B project, per-task contact
# caps (mug scenes 1024, plate 8192 — plate-in-rack peak demand measured
# 3624 contacts/env).
set -u
cd "$(dirname "$0")/../.."
FLIP_ITERS=${FLIP_ITERS:-3000}
SFX="-$(( FLIP_ITERS / 1000 ))k"
SP=${CAMPAIGN_LOG_DIR:-/tmp/trossen_campaign_flip${SFX#-}}
CAMPAIGN_WAVE=${CAMPAIGN_WAVE:-flip${SFX#-}-v1}
mkdir -p "$SP"
export VIRTUAL_ENV="$HOME/Documents/code/icra2027/.venv"
export TROSSEN_RAILS=1
# OpenUSD's UsdPhysics.LoadUsdPhysicsFromRange segfaults nondeterministically
# in Newton's USD import when its worker pool is unlimited (the plate scene
# most often; the mug scene occasionally). One worker thread parses the same
# stage a few seconds slower and does not crash.
export PXR_WORK_THREAD_LIMIT=1
Q=$SP/campaign.log

# The K ladder is the set of time steps a practitioner would plausibly
# guess: n uniform physics steps per 1/30 s control boundary, n = 1..5.
# The paper's claim is that NO guessed rung trains the hard tasks and the
# adaptive arm does, at the same control boundary, untuned.
K1="env.sim.dt=0.03333333333333333 env.decimation=1 env.sim.render_interval=1"
K2="env.sim.dt=0.016666666666666666 env.decimation=2 env.sim.render_interval=2"
K3="env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3"
K4="env.sim.dt=0.008333333333333333 env.decimation=4 env.sim.render_interval=4"
K6="env.sim.dt=0.005555555555555556 env.decimation=6 env.sim.render_interval=6"
# Every task runs the SAME rungs (Marco, 2026-08-30). Flip and tree are
# authored at 1/450 x 15, so every rung overrides the step explicitly; the
# adaptive arm's boundary is sim.dt x num_substeps, so flip/tree adaptive is
# pinned to the family's 1/90 x 3 boundary like everyone else's.
declare -A ADAPT_OVERRIDES
ADAPT_OVERRIDES[flip]="env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3"
ADAPT_OVERRIDES[tree]="env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3"

run() { # run <gym-task> <solver> <name> <log> <iters> <seed> [K overrides]
  local task=$1 solver=$2 name=$3 log=$4 iters=$5 seed=$6; shift 6
  local tsk=$(echo "$name" | grep -oE 'slide|lift|plate|flip|tree')
  local k=$(echo "$name" | grep -oE 'K[0-9]wall|K[0-9]' | head -1); k=${k:-adaptive}
  local sol="$solver"; case "$solver" in icf) sol=icf-fixed;; mujoco) sol=mujoco-fixed;; esac
  # Tags: exp/<task> and exp/<K>, the K tag carrying its rung name and dt.
  declare -A KDT=( [K1]=33.3ms [K2]=16.7ms [K3]=11.1ms [K4]=8.3ms [K6]=5.6ms [adaptive]=11.1ms )
  # econ-v2: the 2026-08-31 instrument revision (success-dominant slide
  # economy, per-task success law) — distinguishes this wave from the
  # 08-30 runs, whose slide instruments were pre-revision.
  export WANDB_TAGS="exp/$tsk,exp/${k}_dt${KDT[$k]:-na},$sol,campaign,${CAMPAIGN_WAVE:-econ-v2}"
  # Sidebar grouping at launch: run group = task, job type = rung (both are
  # plain wandb env vars). The config COLUMNS (exp_task, exp_k, exp_seed,
  # exp_solver, exp_wave) are stamped by scripts/experiments/wandb_stamp_loop.sh
  # within 10 min of a run appearing; wandb's WANDB_CONFIG_PATHS is rejected
  # by the installed version's settings validation, so it is not used.
  export WANDB_RUN_GROUP="$tsk"
  export WANDB_JOB_TYPE="$k"
  case "$tsk" in plate) export ICF_MAX_RIGID_CONTACT=8192;; *) export ICF_MAX_RIGID_CONTACT=1024;; esac
  # Resume guard: a rung already DONE in THIS campaign's log is not rerun,
  # so an interrupted campaign relaunches from where it died.
  grep -q "DONE  $name " "$Q" 2>/dev/null && { echo "[cq $(date '+%m-%d %H:%M:%S')] SKIP  $name: already DONE" >> "$Q"; return 0; }
  # Wait for the previous trainer's GPU teardown to drain (up to 10 min):
  # a fresh launch into a draining GPU dies at boot and burns retries. A
  # process gone from the compute-apps list can still hold its memory for
  # seconds, and a trainer started into that window segfaults in the USD
  # import (plate K2-s42 lost all five tries that way), so require the
  # memory released too and leave a fixed gap before every launch.
  for g in $(seq 1 60); do
    if [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" -eq 0 ] && \
       [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)" -lt 2000 ]; then break; fi
    sleep 10
  done
  sleep 30
  for attempt in 1 2 3 4 5; do
    echo "[cq $(date '+%m-%d %H:%M:%S')] START $name (try $attempt)" >> "$Q"
    # WALL_CAP kills a pathological run (mujoco-adaptive's refsafe/step-
    # doubling interaction can march at tiny steps); 0 = uncapped
    timeout "${RUN_WALL_CAP:-0}" ./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl \
      --task "$task" --num_envs 2048 --seed "$seed" --max_iterations "$iters" \
      --solver "$solver" physics=newton --logger wandb \
      --log_project_name "icra2027-$tsk" \
      --run_name "$name" --video --video_length 200 --video_interval 300 \
      --viz newton "$@" > "$SP/$log" 2>&1 &
    local pid=$!
    local ok=0
    local idle=0
    for w in $(seq 1 120); do
      sleep 30
      kill -0 $pid 2>/dev/null || break
      grep -qE "Traceback|SyntaxError" "$SP/$log" && break
      grep -q "Learning iteration" "$SP/$log" && { ok=1; break; }
      # Sum CPU over the whole process tree of this run: the direct child
      # of timeout is the isaaclab cli wrapper, which idles at ~0% while
      # the real trainer imports and compiles underneath it. Watching the
      # wrapper alone killed every launch that took >150 s to print its
      # first iteration (the mujoco-adaptive lift arm, three tries).
      cpu=$(ps -o %cpu= -p "$(pgrep -d, -f "run_name $name")" 2>/dev/null | awk '{s+=$1} END {print int(s)}')
      if [ "${cpu:-0}" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
      [ $idle -ge 10 ] && break
    done
    if [ $ok -eq 1 ]; then
      wait $pid
      echo "[cq $(date '+%m-%d %H:%M:%S')] DONE  $name exit $?" >> "$Q"
      return 0
    fi
    grep -qE "Traceback|SyntaxError" "$SP/$log" && { echo "[cq] REAL ERROR in $log, skipping" >> "$Q"; return 1; }
    kill -9 $pid 2>/dev/null
    pkill -9 -f "run_name $name" 2>/dev/null
    # Keep the failed try's log for forensics instead of overwriting it.
    cp "$SP/$log" "$SP/${log%.log}.try$attempt.log" 2>/dev/null
    sleep 5
    echo "[cq $(date '+%m-%d %H:%M:%S')] STALLED/CRASHED $name (try $attempt)" >> "$Q"
  done
  echo "[cq] GAVE UP on $name after 5 tries" >> "$Q"
  return 1
}

task_ladder() { # task_ladder <gym-task> <short-name> <iters>
  local gym=$1 t=$2 iters=$3 sd
  for sd in 42 43 44; do
    run "$gym" icf "icf-fixed-$t-K1-s$sd$SFX" "cq_${t}_K1_s$sd.log" "$iters" "$sd" $K1
    run "$gym" icf "icf-fixed-$t-K2-s$sd$SFX" "cq_${t}_K2_s$sd.log" "$iters" "$sd" $K2
    run "$gym" icf "icf-fixed-$t-K4-s$sd$SFX" "cq_${t}_K4_s$sd.log" "$iters" "$sd" $K4
  done
  for sd in 42 43 44; do
    run "$gym" icf-adaptive "icf-adaptive-$t-s$sd$SFX" "cq_${t}_adaptive_s$sd.log" "$iters" "$sd" ${ADAPT_OVERRIDES[$t]:-}
  done
  [ "${SKIP_MUJOCO:-1}" = "1" ] && return 0
  # MuJoCo comparisons (Marco, 2026-09-02): seed 42, same rungs; the
  # adaptive arm capped at 4 h (refsafe couples badly with step doubling)
  run "$gym" mujoco "mujoco-fixed-$t-K1-s42$SFX" "cq_${t}_mjK1_s42.log" "$iters" 42 $K1
  run "$gym" mujoco "mujoco-fixed-$t-K2-s42$SFX" "cq_${t}_mjK2_s42.log" "$iters" 42 $K2
  run "$gym" mujoco "mujoco-fixed-$t-K6-s42$SFX" "cq_${t}_mjK6_s42.log" "$iters" 42 $K6
  RUN_WALL_CAP=14400 run "$gym" mujoco-adaptive "mujoco-adaptive-$t-s42$SFX" "cq_${t}_mjadaptive_s42.log" "$iters" 42 ${ADAPT_OVERRIDES[$t]:-}
}

# Slide (08-24 recipe), lift, plate, tree, flip (Marco, 2026-09-05).
task_ladder IsaacContrib-Flip-Mug-Trossen-v0      flip  "$FLIP_ITERS"
echo "[cq $(date '+%m-%d %H:%M:%S')] CAMPAIGN COMPLETE" >> "$Q"
