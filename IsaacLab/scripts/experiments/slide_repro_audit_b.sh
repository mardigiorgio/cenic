#!/bin/bash
# B-arm of the slide reproducibility audit (2026-08-31): the deterministic
# contact-sort condition, with max_triangle_pairs clamped to the sorter's
# contact-id budget (2^25; the authored 192M segfaults Newton's deterministic
# reducer at scene replicate — the same clamp the SAP arm applies via
# _clamp_deterministic_triangle_pairs). Runs after the A-arm completes, so
# the A/B alternation is lost; temporal drift was separately excluded by the
# control-vs-K5 comparison (late-evening run reproducing an early-evening
# trajectory envelope).
#   A = shipped physics (collision_cfg.deterministic=False, contact buffer
#       order follows atomic arrival; FP summation order varies run-to-run)
#   B = deterministic contact ordering (Newton ContactSorter via
#       env.sim.physics.collision_cfg.deterministic=True)
# Order A B A B A B to decorrelate any temporal/system drift from condition.
# Every run asserts its dumped env.yaml actually carries the intended flag
# (a boolean override was silently dropped once tonight: update_rsl_rl_cfg
# stomps agent.resume after hydra; env.* has no such stomper, but trust
# nothing unasserted). NO deletion, NO overwrite of existing runs.
set -u
cd "$(dirname "$0")/../.."
SP=${CAMPAIGN_LOG_DIR:-/tmp/slide_repro_audit}
mkdir -p "$SP"
export VIRTUAL_ENV="$HOME/Documents/code/icra2027/.venv"
export TROSSEN_RAILS=1
export ICF_MAX_RIGID_CONTACT=1024
Q=$SP/audit.log
K5="env.sim.dt=0.006666666666666667 env.decimation=5 env.sim.render_interval=5"
DET="env.sim.physics.collision_cfg.deterministic=True env.sim.physics.collision_cfg.max_triangle_pairs=33554432"
GROUP=slide-repro-audit-2026-08-31

run_one() { # run_one <name> <cond-tag> [extra overrides]
  local name=$1 cond=$2; shift 2
  export WANDB_TAGS="exp/slide,repro-audit,$cond,seed42"
  for g in $(seq 1 30); do
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" -eq 0 ] && break
    sleep 10
  done
  echo "[audit $(date '+%m-%d %H:%M:%S')] START $name" >> "$Q"
  ./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task IsaacContrib-Slide-Mug-Trossen-v0 --num_envs 2048 --seed 42 \
    --max_iterations 700 --solver icf physics=newton --logger wandb \
    --log_project_name icra2027-repro-audit --run_group "$GROUP" \
    --run_name "$name" --video --video_length 200 --video_interval 300 \
    --viz newton $K5 "$@" > "$SP/$name.log" 2>&1 &
  local pid=$!
  # assert the resolved flag within the boot window, else kill and flag
  local want=false; case "$name" in *-B*) want=true;; esac
  for w in $(seq 1 60); do
    sleep 10
    local dumped
    dumped=$(ls -t logs/rsl_rl/trossen_mug_lift/*_${name}/params/env.yaml 2>/dev/null | head -1)
    if [ -n "$dumped" ]; then
      if grep -qE "deterministic: ${want}" "$dumped"; then
        echo "[audit] $name resolved deterministic=${want} OK" >> "$Q"; break
      elif grep -qE "deterministic:" "$dumped"; then
        echo "[audit] $name FLAG MISMATCH (wanted ${want}) - KILLED" >> "$Q"
        kill -9 $pid 2>/dev/null; pkill -9 -f "run_name $name"; return 1
      fi
    fi
    kill -0 $pid 2>/dev/null || break
  done
  wait $pid
  echo "[audit $(date '+%m-%d %H:%M:%S')] DONE  $name exit $?" >> "$Q"
}

run_one repro-B1-s42 cond/B $DET
run_one repro-B2-s42 cond/B $DET
run_one repro-B3-s42 cond/B $DET
echo "[audit $(date '+%m-%d %H:%M:%S')] B-ARM COMPLETE" >> "$Q"
