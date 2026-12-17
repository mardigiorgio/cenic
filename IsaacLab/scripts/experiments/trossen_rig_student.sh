#!/usr/bin/env bash
# The rig student of a rig-standard task (RIG_STANDARD.md, rule 2): a policy on what the arm itself measures, distilled
# from the task's trained teacher in the teacher's world with the arm's plant on its brackets
# (trossen_plant_cfg.apply_rig_student). TASK=slide, lift, board or tree.
#   TASK=board TEACHER_RUN=<run folder under logs/rsl_rl/trossen_mug_lift> TEACHER_CKPT=model_N.pt scripts/experiments/trossen_rig_student.sh
#   TASK=tree  TEACHER_RUN=<run folder> TEACHER_CKPT=model_N.pt scripts/experiments/trossen_rig_student.sh
# Knobs: ITERS (900), NUM_ENVS (2048), SEED (42), SOLVER (icf), RUN_SUFFIX, WANDB_PROJECT (hardware-experiments),
#        SMOKE=1 (64 envs, 2 iterations, no W&B, foreground: a pre-flight of the config and the teacher's load),
#        DETACH=0 (foreground), FORCE=1 (start beside another training run).
# The run is named std-<task>-student<suffix>-s<seed> and lands under logs/rsl_rl/trossen_mug_lift/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
export VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
source scripts/experiments/trossen_rig_profile.sh
unset S2R_ARM_RELATIVE_STEP
TASK=${TASK:?TASK=slide, lift, board or tree}
case "$TASK" in
  slide) TASK_ID=IsaacContrib-Slide-Mug-Trossen-Std-Distill-v0 ;;
  lift) TASK_ID=IsaacContrib-Lift-Mug-Trossen-Plant-Distill-v0 ;;
  board) TASK_ID=IsaacContrib-BoardPick-Trossen-Distill-v0 ;;
  tree) TASK_ID=IsaacContrib-MugHang-Trossen-Std-Distill-v0 ;;
  *) echo "TASK must be slide, lift, board or tree, got '$TASK'" >&2; exit 2 ;;
esac
TEACHER_RUN=${TEACHER_RUN:?TEACHER_RUN=<teacher run folder>}; TEACHER_CKPT=${TEACHER_CKPT:?TEACHER_CKPT=model_N.pt}
[ -f "logs/rsl_rl/trossen_mug_lift/$TEACHER_RUN/$TEACHER_CKPT" ] || { echo "no logs/rsl_rl/trossen_mug_lift/$TEACHER_RUN/$TEACHER_CKPT" >&2; exit 2; }
SOLVER=${SOLVER:-icf}; SEED=${SEED:-42}; NUM_ENVS=${NUM_ENVS:-2048}; ITERS=${ITERS:-900}
WANDB_PROJECT=${WANDB_PROJECT:-hardware-experiments}
NAME="std-$TASK-student${RUN_SUFFIX:-}-s$SEED"
if [ "${SMOKE:-0}" = "1" ]; then
  NUM_ENVS=64; ITERS=2; NAME="$NAME-smoke"; DETACH=0
  LOGGING=(--logger tensorboard)
else
  export S2R_DEV_VIDEO=1 S2R_DEV_VIDEO_NUM_ENVS="$NUM_ENVS"
  LOGGING=(--logger wandb --log_project_name "$WANDB_PROJECT" --video --video_length 420 --video_interval 2400 --viz newton)
  # the tasks are iterated one run at a time
  if [ "${FORCE:-0}" != "1" ] && pgrep -f "reinforcement_learning/train.py" > /dev/null; then
    echo "another train.py is running; stop it first or set FORCE=1" >&2; exit 3
  fi
fi
CMD=(./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl --task "$TASK_ID" --num_envs "$NUM_ENVS" --seed "$SEED" --max_iterations "$ITERS" --solver "$SOLVER" physics=newton --run_name "$NAME" --load_run "$TEACHER_RUN" --checkpoint "$TEACHER_CKPT" "${LOGGING[@]}" "$@")
echo "== $NAME: $TASK_ID, $NUM_ENVS envs, $ITERS iterations, solver $SOLVER, teacher $TEACHER_RUN/$TEACHER_CKPT"
echo "== knobs: $(env | grep -E '^(S2R_|TROSSEN_|ICF_|RSL_)' | sort | tr '\n' ' ')"
if [ "${DETACH:-1}" = "1" ]; then
  LOG_DIR=${LOG_DIR:-../runlogs/rig_standard}
  mkdir -p "$LOG_DIR"
  LOG="$LOG_DIR/$NAME-$(date +%Y-%m-%d_%H-%M-%S).log"
  { echo "== $NAME: $TASK_ID, $NUM_ENVS envs, $ITERS iterations, solver $SOLVER, teacher $TEACHER_RUN/$TEACHER_CKPT"; echo "== knobs: $(env | grep -E '^(S2R_|TROSSEN_|ICF_|RSL_)' | sort | tr '\n' ' ')"; echo "== command: ${CMD[*]}"; } > "$LOG"
  setsid nohup "${CMD[@]}" < /dev/null >> "$LOG" 2>&1 &
  echo "== detached, log: $(cd "$LOG_DIR" && pwd)/$(basename "$LOG")"
else
  "${CMD[@]}"
fi
