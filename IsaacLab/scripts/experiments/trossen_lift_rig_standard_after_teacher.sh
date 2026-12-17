#!/bin/bash
# After the slow from-scratch lift teacher: distill the rig state student in the same limited world, export it
# for the rig (with the exporter's contract check), and score teacher and student from home in sim.
#   trossen_lift_rig_standard_after_teacher.sh <systemd unit of the teacher> <teacher run name> <log dir> <export name>
set -euo pipefail
UNIT=$1
TEACHER_NAME=$2
O=$3
EXPORT=$4
mkdir -p "$O"
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES VIRTUAL_ENV=$PWD/../.venv TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 \
  ICF_MAX_RIGID_CONTACT=1024 S2R_LIFT_ANNEAL=100,700
source scripts/experiments/trossen_rig_profile.sh
while systemctl --user is-active --quiet "$UNIT"; do sleep 15; done
LOGS=logs/rsl_rl/trossen_mug_lift
T=$(ls -d $LOGS/*"$TEACHER_NAME" | sort | tail -1)
TCK=$(ls "$T" | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1)
echo "teacher $T $TCK" > "$O/after_teacher_progress.txt"
./isaaclab.sh -p scripts/probes/probe_lift_plant_eval.py --checkpoint "$T/$TCK" --solver icf-adaptive --out "$O/eval_teacher_scratch_home.json" \
  physics=newton env.episode_length_s=10.0 < /dev/null > "$O/eval_teacher_scratch_home.log" 2>&1
echo "teacher eval rc=$?" >> "$O/after_teacher_progress.txt"
./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl --task IsaacContrib-Lift-Mug-Trossen-Plant-Distill-v0 \
  --num_envs 2048 --seed 42 --max_iterations 900 --solver icf-adaptive physics=newton \
  --run_name "s2r-distill-$TEACHER_NAME" --logger wandb --log_project_name hardware-experiments \
  --load_run "$(basename "$T")" --checkpoint "$TCK" env.episode_length_s=10.0 < /dev/null > "$O/distill_slow.log" 2>&1
echo "distill rc=$?" >> "$O/after_teacher_progress.txt"
S=$(ls -d $LOGS/*"s2r-distill-$TEACHER_NAME" | sort | tail -1)
SCK=$(ls "$S" | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1)
echo "student $S $SCK" >> "$O/after_teacher_progress.txt"
./isaaclab.sh -p scripts/probes/export_vision_student.py --rig_standard --task IsaacContrib-Lift-Mug-Trossen-Plant-Distill-Play-v0 --load_run "$(basename "$S")" \
  --steps 300 --checkpoint "$SCK" --out "$HOME/Documents/code/to_rig/$EXPORT" --solver icf-adaptive \
  physics=newton env.episode_length_s=10.0 < /dev/null > "$O/export_slow.log" 2>&1
echo "export rc=$?" >> "$O/after_teacher_progress.txt"
./isaaclab.sh -p scripts/probes/probe_lift_rig_conditions.py --task IsaacContrib-Lift-Mug-Trossen-Plant-Distill-Play-v0 --checkpoint "$S/$SCK" \
  --solver icf-adaptive --out "$O/eval_student_slow_home.json" physics=newton env.episode_length_s=10.0 < /dev/null > "$O/eval_student_slow_home.log" 2>&1
echo "student eval rc=$?" >> "$O/after_teacher_progress.txt"
echo ALLDONE >> "$O/after_teacher_progress.txt"
