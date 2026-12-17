#!/usr/bin/env bash
# The rig students of both rig-standard tasks, one run at a time: the board's student from its teacher, then the
# tree's. Each student is evaluated from the task's starts and from home, exported as a rig bundle (the export holds
# the bundle's runtime to the sim step by step), and the bundle's runtime is run in the loop from home; last, each
# student is evaluated from home at other gripper clamp forces than the one it was trained at.
#
#   BOARD_TEACHER=<run>/<ckpt> TREE_TEACHER=<run>/<ckpt> O=<log folder> scripts/experiments/trossen_rig_student_chain.sh
#
# Runs and checkpoints are folders and files under logs/rsl_rl/trossen_mug_lift. Options (env vars):
#   TREE_CANDIDATE=<run>          a tree teacher still training when the chain starts: when the chain reaches the tree,
#                                 this run's last checkpoint is evaluated from home in the student's world and taken
#                                 as the teacher if it hangs at least TREE_CANDIDATE_MIN_HUNG (190) of 256; otherwise
#                                 TREE_TEACHER is. A file <log folder>/tree_teacher_override holding <run>/<ckpt>
#                                 decides instead of the rule.
#   ITERS=1200 (BOARD_ITERS, TREE_ITERS: one task's)  NUM_ENVS=2048  SUFFIX=-r1  DATE=<bundle date, today>
#   TO_RIG=~/Documents/code/to_rig
#   PLACEMENTS="0.25 0"           each student is also evaluated from home with the bodies' placement errors at these
#                                 fractions of the task's own (empty: skip)
#   GRIP_FORCES="25 35 100"       the clamp forces [N] of the last step (empty: skip it)
# The chain waits for a training run that is under way, and starts nothing beside one. It is resumable: a step whose
# marker stands in the log folder is skipped, so the same command picks up where a dropped session left off.
set -uo pipefail
cd "$(dirname "$0")/../.."
BOARD_TEACHER=${BOARD_TEACHER:?BOARD_TEACHER=<run>/<ckpt>}; TREE_TEACHER=${TREE_TEACHER:?TREE_TEACHER=<run>/<ckpt>}
O=${O:?O=<log folder>}; mkdir -p "$O"; O=$(cd "$O" && pwd)
ITERS=${ITERS:-1200}; NUM_ENVS=${NUM_ENVS:-2048}; SUFFIX=${SUFFIX:--r1}; DATE=${DATE:-$(date +%Y-%m-%d)}
TO_RIG=${TO_RIG:-$HOME/Documents/code/to_rig}; GRIP_FORCES=${GRIP_FORCES-25 35 100}
PLACEMENTS=${PLACEMENTS-0.25 0}
LOGS=logs/rsl_rl/trossen_mug_lift
# the tasks' knobs come from the config and the launchers, not from the shell this was started in
for v in $(env | grep -oE "^(S2R_|RSL_|ICF_HC)[A-Z0-9_]*"); do unset "$v"; done
source scripts/experiments/trossen_rig_profile.sh
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$O/progress.txt"; }
last_ckpt() { ls "$1" | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1; }
held_home_count() { "${VIRTUAL_ENV:-$PWD/../.venv}/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1]))['levels']['pre-grasp']['success_at_end'])" "$1"; }

student() { # task, teacher <run>/<ckpt>: distill, evaluate, export; each part once
  local task=$1 teacher=$2 starts=$3
  local name="std-$task-student$SUFFIX-s42"
  if [ ! -f "$O/done_${task}_distill" ]; then
    while pgrep -f "reinforcement_learning/train.py" > /dev/null; do sleep 20; done
    local iters=$ITERS; [ "$task" = "board" ] && iters=${BOARD_ITERS:-$ITERS}; [ "$task" = "tree" ] && iters=${TREE_ITERS:-$ITERS}
    say "$task: distilling $name from $teacher ($iters iterations, $NUM_ENVS envs)"
    DETACH=0 TASK=$task TEACHER_RUN=$(dirname "$teacher") TEACHER_CKPT=$(basename "$teacher") ITERS=$iters NUM_ENVS=$NUM_ENVS RUN_SUFFIX=$SUFFIX \
      scripts/experiments/trossen_rig_student.sh < /dev/null > "$O/${task}_distill.log" 2>&1
    local rc=$?
    say "$task: distillation ended, rc=$rc"
    [ $rc -eq 0 ] || return 1
    touch "$O/done_${task}_distill"
  fi
  local run; run=$(ls -d $LOGS/*"$name" 2> /dev/null | sort | tail -1)
  [ -n "$run" ] || { say "$task: no run folder for $name"; return 1; }
  local ckpt; ckpt=$(last_ckpt "$run")
  say "$task: student $(basename "$run")/$ckpt"
  if [ ! -f "$O/done_${task}_eval" ]; then
    STUDENT=1 STARTS="$starts" TASK=$task CKPT="$run/$ckpt" OUT_DIR="$O" scripts/experiments/trossen_rig_standard_eval.sh >> "$O/${task}_eval.txt" 2>&1 || return 1
    say "$task evaluated ($O/${task}_eval.txt)"
    # the rig has no measurement of where the bodies stand: from home with every body within a quarter of the task's
    # placement errors, and on its mark
    for K in $PLACEMENTS; do
      echo "== placement errors x $K" >> "$O/${task}_eval.txt"
      PLACEMENT_SCALE=$K STUDENT=1 STARTS=home TAG_SUFFIX="_place$K" TASK=$task CKPT="$run/$ckpt" OUT_DIR="$O" scripts/experiments/trossen_rig_standard_eval.sh >> "$O/${task}_eval.txt" 2>&1 || return 1
    done
    say "$task: student evaluated at placement scales '$PLACEMENTS'"
    touch "$O/done_${task}_eval"
  fi
  if [ ! -f "$O/done_${task}_export" ]; then
    TASK=$task STUDENT_RUN=$(basename "$run") CKPT=$ckpt NAME="${task}_student_$DATE" TO_RIG="$TO_RIG" OUT_DIR="$O" scripts/experiments/trossen_rig_student_export.sh >> "$O/${task}_export.txt" 2>&1
    local rc=$?
    say "$task: bundle $TO_RIG/${task}_student_$DATE, export and runtime in the loop rc=$rc ($O/${task}_export.txt)"
    [ $rc -eq 0 ] && touch "$O/done_${task}_export"
  fi
}

say "chain start: board teacher $BOARD_TEACHER, tree teacher $TREE_TEACHER, candidate ${TREE_CANDIDATE:-none}"
student board "$BOARD_TEACHER" "pregrasp home" || say "board: stopped before its bundle"

# the tree's teacher
if [ ! -f "$O/tree_teacher" ]; then
  while pgrep -f "reinforcement_learning/train.py" > /dev/null; do sleep 20; done
  PICK=$TREE_TEACHER
  if [ -f "$O/tree_teacher_override" ]; then
    PICK=$(cat "$O/tree_teacher_override"); say "tree: teacher from the override file: $PICK"
  elif [ -n "${TREE_CANDIDATE:-}" ] && [ -d "$LOGS/$TREE_CANDIDATE" ]; then
    CK=$(last_ckpt "$LOGS/$TREE_CANDIDATE")
    H=-1
    if STUDENT=1 POLICY=teacher TAG_SUFFIX=_candidate STARTS=home TASK=tree CKPT="$LOGS/$TREE_CANDIDATE/$CK" OUT_DIR="$O" scripts/experiments/trossen_rig_standard_eval.sh >> "$O/tree_candidate_eval.txt" 2>&1; then
      H=$(held_home_count "$O/${TREE_CANDIDATE}_${CK%.pt}_candidate_home.json" 2> /dev/null || echo -1)
    fi
    say "tree candidate $TREE_CANDIDATE/$CK held and home at end $H (needs ${TREE_CANDIDATE_MIN_HUNG:-190})"
    [ "$H" -ge "${TREE_CANDIDATE_MIN_HUNG:-190}" ] && PICK="$TREE_CANDIDATE/$CK"
  fi
  echo "$PICK" > "$O/tree_teacher"
fi
say "tree: teacher $(cat "$O/tree_teacher")"
student tree "$(cat "$O/tree_teacher")" "handover home" || say "tree: stopped before its bundle"

# each student from home at other clamp forces than the trained one
if [ -n "$GRIP_FORCES" ] && [ ! -f "$O/done_grip_forces" ]; then
  for task in board tree; do
    run=$(ls -d $LOGS/*"std-$task-student$SUFFIX-s42" 2> /dev/null | sort | tail -1)
    [ -n "$run" ] || continue
    ckpt=$(last_ckpt "$run")
    for F in $GRIP_FORCES; do
      echo "== $task student, gripper clamp $F N" >> "$O/grip_forces.txt"
      S2R_GRIP_FORCE_N=$F STUDENT=1 STARTS=home TAG_SUFFIX="_grip$F" TASK=$task CKPT="$run/$ckpt" OUT_DIR="$O" scripts/experiments/trossen_rig_standard_eval.sh >> "$O/grip_forces.txt" 2>&1 || exit 1
    done
  done
  say "clamp-force evaluations done ($O/grip_forces.txt)"
  touch "$O/done_grip_forces"
fi
say ALLDONE
