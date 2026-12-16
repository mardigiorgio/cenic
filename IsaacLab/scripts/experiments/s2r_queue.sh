#!/bin/bash
# Run hardware pipelines one after another (two at once on one GPU is far too slow,
# Marco 2026-09-08). Each argument is one pipeline: env assignments followed by the
# pipeline's own arguments.
#   scripts/experiments/s2r_queue.sh "TEACHER_ITERS=1200 tree all-vision" "TEACHER_ITERS=1500 slide all-vision"
cd "$(dirname "$0")/../.."
for spec in "$@"; do
  assigns=(); args=()
  for tok in $spec; do
    case $tok in *=*) assigns+=("$tok");; *) args+=("$tok");; esac
  done
  echo "[queue $(date '+%m-%d %H:%M:%S')] START ${assigns[*]} ${args[*]}"
  env "${assigns[@]}" scripts/experiments/trossen_s2r_pipeline.sh "${args[@]}"
  rc=$?
  echo "[queue $(date '+%m-%d %H:%M:%S')] DONE  ${args[*]} exit $rc"
done
