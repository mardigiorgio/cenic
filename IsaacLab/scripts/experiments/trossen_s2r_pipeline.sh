#!/bin/bash
# The hardware-ready training run: teacher -> student (distillation) ->
# finetune, for the slide or the flip, in the teacher's domain-randomized
# world (Marco's G1 pipeline ruling, 2026-08-30). Each stage is one
# train.py call; "all" chains them, finding each stage's run folder by name.
#
#   scripts/experiments/trossen_s2r_pipeline.sh <slide|flip|tree> <teacher|distill|finetune|all|distill-vision|finetune-vision|all-vision> [options]
#
#   tree = the mug hang, the hardware task (Marco, 2026-09-08).
#
#   The *-vision stages are the deployable student: three RGB cameras (cam_high,
#   cam_low, gripper cam), CNN student, run through train_vision.py (Kit first,
#   NUM_ENVS_VISION envs, retried on the flaky Kit-side USD import abort). They
#   record the three camera streams as video, what the student sees, every 250 steps.
#
# Options (env vars):
#   SOLVER=icf-adaptive     physics arm for every stage (icf | icf-adaptive | mujoco | mujoco-adaptive)
#   RUN_SUFFIX=             appended to the solver in every run name (a fixed arm's step size: -k2)
#   SEED=42
#   NUM_ENVS=2048  NUM_ENVS_VISION=256
#   TEACHER_ITERS=1000  DISTILL_ITERS=2000  FINETUNE_ITERS=500
#   INIT_RUN=<run folder>  INIT_CKPT=model_999.pt
#   STUDENT_INIT_RUN=<vision distill run>  STUDENT_INIT_CKPT=model_1999.pt   (distill-vision: student warm start, teacher from TEACHER_RUN)
#       optional warm start: a trained campaign checkpoint the teacher fine-tunes
#       in the DR world instead of training from scratch. Run folders live under
#       logs/rsl_rl/trossen_mug_flip/ (flip) or logs/rsl_rl/trossen_mug_lift/ (slide).
#   TEACHER_RUN / DISTILL_RUN  run folders to start distill / finetune from when
#       running a single later stage; "all" fills them in itself; finetune-vision
#       defaults to the newest vision distill run of the task.
#   RESUME_RUN / RESUME_CKPT  distill-vision only: resume that run from that checkpoint
#       (DISTILL_ITERS = iterations remaining) instead of starting from the teacher.
#   WANDB_PROJECT=hardware-experiments   (Marco, 2026-09-08: every sim2real run goes here)
#   TRAIN_EXTRA="<hydra overrides>"  appended to every stage's command line;
#       defaults to the servo velocity caps (S2R_CAPS below). The smoothing
#       weights and the LCP penalty need nothing here: the teacher cfgs carry
#       the weights and the venv's rsl_rl carries the penalty.
#
# Examples
#   Both hardware tasks, from scratch, side by side (Marco, 2026-09-08: the campaign
#   policies converged with their exploration std on the floor and are jerky; a warm
#   start only fine-tunes that, and the slide's is a flick the hold gate makes worthless):
#   TEACHER_ITERS=1500 scripts/experiments/trossen_s2r_pipeline.sh tree all-vision
#   TEACHER_ITERS=1500 scripts/experiments/trossen_s2r_pipeline.sh slide all-vision
#   scripts/experiments/trossen_s2r_pipeline.sh flip all-vision
#   INIT_RUN=2026-09-08_03-10-00_icf-adaptive-flip-s42 scripts/experiments/trossen_s2r_pipeline.sh flip all-vision
#   TEACHER_RUN=2026-09-07_10-00-00_slide-teacher-s42 scripts/experiments/trossen_s2r_pipeline.sh slide distill
set -euo pipefail
cd "$(dirname "$0")/../.."
TASK=${1:?slide|flip|tree}; STAGE=${2:?teacher|distill|finetune|all|distill-vision|finetune-vision|all-vision}
SOLVER=${SOLVER:-icf-adaptive}; SEED=${SEED:-42}; NUM_ENVS=${NUM_ENVS:-2048}; NUM_ENVS_VISION=${NUM_ENVS_VISION:-256}
TEACHER_ITERS=${TEACHER_ITERS:-1000}; DISTILL_ITERS=${DISTILL_ITERS:-2000}; FINETUNE_ITERS=${FINETUNE_ITERS:-500}
WANDB_PROJECT=${WANDB_PROJECT:-hardware-experiments}
export VIRTUAL_ENV="${VIRTUAL_ENV:-$HOME/Documents/code/icra2027/.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
case "$TASK" in
  slide) GYM=IsaacContrib-Slide-Mug-Trossen; LOGTREE=logs/rsl_rl/trossen_mug_lift; EXTRA="";;
  reach) GYM=IsaacContrib-Reach-Trossen;     LOGTREE=logs/rsl_rl/trossen_reach; EXTRA="";;
  flip)  GYM=IsaacContrib-Flip-Mug-Trossen;  LOGTREE=logs/rsl_rl/trossen_mug_flip; EXTRA="env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3";;
  # the hang is authored at 1/450 x 15; every campaign arm ran it at the family's 1/90 x 3 boundary
  tree)  GYM=IsaacContrib-MugHang-Trossen;   LOGTREE=logs/rsl_rl/trossen_mug_lift; EXTRA="env.sim.dt=0.011111111111111112 env.decimation=3 env.sim.render_interval=3";;
  *) echo "task must be slide, flip or tree"; exit 2;;
esac
# Servo-realistic joint velocity caps (Marco, 2026-09-08): the vendor caps
# (3.375 / 7.0 rad/s) exceed the XM540 / XM430 servos (3.14 / 4.82 no-load,
# ~65% under load) and Newton enforces the cap as a target rate limit.
# Command-line overrides, no asset change; TRAIN_EXTRA replaces them.
S2R_CAPS="env.scene.robot.actuators.left_shoulder.velocity_limit_sim=0.5 env.scene.robot.actuators.left_wrist_pitch.velocity_limit_sim=0.75 env.scene.robot.actuators.left_wrist_distal.velocity_limit_sim=0.75"
EXTRA="$EXTRA ${TRAIN_EXTRA:-$S2R_CAPS}"
TAG="$TASK-$SOLVER${RUN_SUFFIX:-}-s$SEED"  # RUN_SUFFIX names a step-size variant of a solver, e.g. -k2

train() { # train <gym id> <run name> <iters> [extra args...]
  local id=$1 name=$2 iters=$3; shift 3
  echo "== $name: $id, $iters iterations, solver $SOLVER"
  ./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task "$id" --num_envs "$NUM_ENVS" --seed "$SEED" --max_iterations "$iters" \
    --solver "$SOLVER" physics=newton --logger wandb --log_project_name "$WANDB_PROJECT" \
    --run_name "$name" --video --video_length 200 --video_interval 250 --viz newton $EXTRA "$@"
}
train_vision() { # train_vision <gym id> <run name> <iters> [extra args...]; retried on Kit's flaky USD-import abort
  local id=$1 name=$2 iters=$3; shift 3
  local rc=1
  for attempt in 1 2 3 4 5 6 7 8; do # Kit's USD physics import aborts on roughly half the boots (16-thread work pool)
    echo "== $name: $id, $iters iterations, solver $SOLVER, $NUM_ENVS_VISION envs, cameras on (try $attempt)"
    "$VIRTUAL_ENV/bin/python" scripts/reinforcement_learning/train_vision.py \
      --task "$id" --num_envs "$NUM_ENVS_VISION" --seed "$SEED" --max_iterations "$iters" \
      --solver "$SOLVER" physics=newton --logger wandb --log_project_name "$WANDB_PROJECT" \
      --run_name "$name" --video --video_length 200 --video_interval 250 $EXTRA "$@" && return 0
    rc=$? # reached only on failure: set -e spares a command that feeds && / ||
    case $rc in 134|139|245|250) echo "   startup abort (exit $rc), retrying"; sleep 10;; *) return $rc;; esac
  done
  return $rc
}
newest_run() { ls -td "$LOGTREE"/*"$1" 2>/dev/null | head -1 | xargs -r basename; }
last_ckpt() { ls "$LOGTREE/$1"/model_*.pt | sort -V | tail -1 | xargs basename; }

do_teacher() {
  if [ -n "${INIT_RUN:-}" ]; then # warm start: fine-tune a trained checkpoint in the DR world
    train "$GYM-Teacher-v0" "s2r-teacher-$TAG" "$TEACHER_ITERS" --resume --load_run "$INIT_RUN" --checkpoint "${INIT_CKPT:-$(last_ckpt "$INIT_RUN")}"
  else # from scratch in the DR world
    train "$GYM-Teacher-v0" "s2r-teacher-$TAG" "$TEACHER_ITERS"
  fi
  TEACHER_RUN=$(newest_run "s2r-teacher-$TAG")
}
do_distill() { # the Distillation runner loads the teacher's actor from the given checkpoint
  : "${TEACHER_RUN:?set TEACHER_RUN (teacher run folder under $LOGTREE)}"
  train "$GYM-Distill-v0" "s2r-distill-$TAG" "$DISTILL_ITERS" --load_run "$TEACHER_RUN" --checkpoint "$(last_ckpt "$TEACHER_RUN")"
  DISTILL_RUN=$(newest_run "s2r-distill-$TAG")
}
do_finetune() {
  : "${DISTILL_RUN:?set DISTILL_RUN (distill run folder under $LOGTREE)}"
  train "$GYM-Finetune-v0" "s2r-finetune-$TAG" "$FINETUNE_ITERS" --resume --load_run "$DISTILL_RUN" --checkpoint "$(last_ckpt "$DISTILL_RUN")"
}
do_distill_vision() {
  if [ -n "${RESUME_RUN:-}" ]; then
    # Resume an interrupted distillation from its last checkpoint (student, teacher,
    # optimizer and iteration count come back); DISTILL_ITERS is the REMAINING count.
    train_vision "$GYM-DistillVision-v0" "s2r-distill-vision-$TAG" "$DISTILL_ITERS" --resume --load_run "$RESUME_RUN" --checkpoint "${RESUME_CKPT:-$(last_ckpt "$RESUME_RUN")}"
  else
    : "${TEACHER_RUN:?set TEACHER_RUN (teacher run folder under $LOGTREE)}"
    # STUDENT_INIT_RUN: warm-start the student from an earlier vision distillation's
    # checkpoint while the teacher comes from TEACHER_RUN (a re-trained teacher).
    train_vision "$GYM-DistillVision-v0" "s2r-distill-vision-$TAG" "$DISTILL_ITERS" --load_run "$TEACHER_RUN" --checkpoint "$(last_ckpt "$TEACHER_RUN")" \
      ${STUDENT_INIT_RUN:+--student_init_run "$STUDENT_INIT_RUN" --student_init_checkpoint "${STUDENT_INIT_CKPT:-$(last_ckpt "$STUDENT_INIT_RUN")}"}
  fi
  DISTILL_RUN=$(newest_run "s2r-distill-vision-$TAG")
}
do_finetune_vision() {
  # Standalone stage: the newest vision distill run of this task unless DISTILL_RUN says otherwise.
  DISTILL_RUN=${DISTILL_RUN:-$(newest_run "s2r-distill-vision-$TAG")}
  : "${DISTILL_RUN:?no vision distill run found for $TAG under $LOGTREE}"
  train_vision "$GYM-FinetuneVision-v0" "s2r-finetune-vision-$TAG" "$FINETUNE_ITERS" --resume --load_run "$DISTILL_RUN" --checkpoint "$(last_ckpt "$DISTILL_RUN")"
}
case "$STAGE" in
  teacher)  do_teacher;;
  distill)  do_distill;;
  finetune) do_finetune;;
  all)      do_teacher; do_distill; do_finetune;;
  distill-vision)  do_distill_vision;;
  finetune-vision) do_finetune_vision;;
  all-vision)      do_teacher; do_distill_vision; do_finetune_vision;;
  *) echo "stage must be teacher, distill, finetune, all, distill-vision, finetune-vision or all-vision"; exit 2;;
esac
echo "== done: $TASK $STAGE (runs under $LOGTREE, W&B project $WANDB_PROJECT)"
