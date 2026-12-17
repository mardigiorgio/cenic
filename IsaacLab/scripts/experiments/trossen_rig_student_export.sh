#!/usr/bin/env bash
# Export a rig student (trossen_rig_student.sh) as the bundle the rig runs, and hold the bundle to the sim:
#   1. export_vision_student.py --rig_standard writes <to_rig>/<name>/{policy.pt, spec.json, vision_student_runtime.py, rig_command_profile.py}
#      and checks the runtime against the sim step by step (raw actions, arm targets, gripper state);
#   2. the from-home evaluation runs with the bundle's runtime acting, fed joint positions only.
#   TASK=board STUDENT_RUN=<run folder under logs/rsl_rl/trossen_mug_lift> CKPT=model_N.pt NAME=<bundle name> scripts/experiments/trossen_rig_student_export.sh
# The handover written into the bundle is the from-home evaluation's (trossen_rig_standard_eval.sh): the tree's move
# to a hover above the mug in 3 s, down to the handover pose in 1.5 s and 0.5 s at rest, the policy then starting as at
# an episode start; the board's one limited move to the pre-grasp with the gripper open.
# Knobs: SOLVER (icf), NUM_ENVS (256, the evaluation's), TO_RIG (~/Documents/code/to_rig), OUT_DIR (the evaluation's),
# EXPORT_ENVS (64): the worlds of the step-by-step check; the tree's scene does not build at the exporter's own 4.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
export VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
source scripts/experiments/trossen_rig_profile.sh
unset S2R_ARM_RELATIVE_STEP S2R_DEV_VIDEO S2R_DEV_VIDEO_NUM_ENVS
TASK=${TASK:?TASK=slide, lift, board or tree}
STUDENT_RUN=${STUDENT_RUN:?STUDENT_RUN=<student run folder>}; CKPT=${CKPT:?CKPT=model_N.pt}; NAME=${NAME:?NAME=<bundle name>}
[ -f "logs/rsl_rl/trossen_mug_lift/$STUDENT_RUN/$CKPT" ] || { echo "no logs/rsl_rl/trossen_mug_lift/$STUDENT_RUN/$CKPT" >&2; exit 2; }
SOLVER=${SOLVER:-icf}; TO_RIG=${TO_RIG:-$HOME/Documents/code/to_rig}; OUT_DIR=${OUT_DIR:-../runlogs/rig_standard/eval}
mkdir -p "$OUT_DIR"
TREE_HOVER="0.042 1.9697 1.8122 -0.9875 0.0 -0.043"
TREE_HANDOVER="0.042 1.9561 1.6759 -0.8648 0.0 -0.043"
case "$TASK" in
  slide) TASK_ID=IsaacContrib-Slide-Mug-Trossen-Std-Distill-Play-v0; HANDOVER=() ;;
  lift) TASK_ID=IsaacContrib-Lift-Mug-Trossen-Plant-Distill-Play-v0; HANDOVER=() ;;
  board) TASK_ID=IsaacContrib-BoardPick-Trossen-Distill-Play-v0; HANDOVER=(--handover_s 5.0 --handover_gripper 2.0) ;;
  tree) TASK_ID=IsaacContrib-MugHang-Trossen-Std-Distill-Play-v0; HANDOVER=(--handover_s 5.0 --approach_q $TREE_HOVER $TREE_HANDOVER $TREE_HANDOVER --approach_s 3.0 1.5 0.5 1.0 --fresh_handover) ;;
  *) echo "TASK must be slide, lift, board or tree, got '$TASK'" >&2; exit 2 ;;
esac
BUNDLE="$TO_RIG/$NAME"
LOG="$OUT_DIR/${NAME}_export.log"
echo "== export $STUDENT_RUN/$CKPT -> $BUNDLE"
"$VIRTUAL_ENV/bin/python" scripts/probes/export_vision_student.py --rig_standard --task "$TASK_ID" --load_run "$STUDENT_RUN" --checkpoint "$CKPT" --out "$BUNDLE" --solver "$SOLVER" --num_envs "${EXPORT_ENVS:-64}" --steps "${STEPS:-480}" "${HANDOVER[@]}" physics=newton < /dev/null > "$LOG" 2>&1 || { grep -a "\[export\]" "$LOG" | tail -6; echo "   export failed, see $LOG" >&2; exit 1; }
grep -a "\[export\]" "$LOG" | tail -6
echo "== from home with the bundle's runtime acting"
STUDENT=1 BUNDLE="$BUNDLE" STARTS=home TAG_SUFFIX="_runtime" TASK="$TASK" CKPT="logs/rsl_rl/trossen_mug_lift/$STUDENT_RUN/$CKPT" SOLVER="$SOLVER" OUT_DIR="$OUT_DIR" scripts/experiments/trossen_rig_standard_eval.sh
