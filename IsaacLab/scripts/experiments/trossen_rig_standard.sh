#!/bin/bash
# The four rig tasks are slide, lift, board and tree. TASK=tree-outcome selects
# the alternative mug tree reward from trossen_mug_tree/hang_outcome.py.
# One train.py call, from scratch unless RESUME_RUN is set.
#
#   TASK=board scripts/experiments/trossen_rig_standard.sh
#   TASK=tree SEED=43 scripts/experiments/trossen_rig_standard.sh
#   TASK=tree-outcome scripts/experiments/trossen_rig_standard.sh
#   SMOKE=1 TASK=tree scripts/experiments/trossen_rig_standard.sh    # 64 envs, 2 iterations, W&B video, foreground
#   TASK=tree RESUME_RUN=<run folder> RESUME_CKPT=model_1950.pt ITERS=1200 S2R_TREE_DIFFICULTY=0.45 scripts/experiments/trossen_rig_standard.sh
#
# TASK=slide|lift|board|tree|tree-outcome. Slow profile by default. SOLVER=icf SEED=42 NUM_ENVS=4096.
#   WANDB_PROJECT=hardware-experiments  RUN_SUFFIX=  (appended to the run name)
#   RESUME_RUN=<run folder under logs/rsl_rl/trossen_mug_lift>  RESUME_CKPT=model_N.pt   (ITERS then counts on from N)
#   DETACH=1   the run survives the terminal; its log goes to LOG_DIR (default ../runlogs/rig_standard)
#   FORCE=1    start although another train.py is running
# SOLVER=icf is fixed-step ICF at the tasks' own physics step (apply_standard_step); icf-adaptive is the comparison arm.
# Task knobs, read by the env configs (the values below are the ones the launch sets when the shell leaves them unset):
#   S2R_CMD_VEL_CAP=0.5 S2R_CMD_ACC_CAP=1.0   six arm joints, discrete braking, 30 Hz
#   S2R_RIG_PROFILE=legacy                     old checkpoint replay only
#   S2R_LIFT_RIM_GRASP=1                       slow plant lift, train from home and verify pad contact
#   S2R_LIFT_WIDE_GRASP_COST=10              one-time cost for clamping across the cup, 0 disables it
#   S2R_LIFT_SHARED_GRIPPER=1                  match the single driver command on the slow lift
#   S2R_GRIP_BINARY=1                            latched open/close gripper on board and tree
#   S2R_TREE_DIFFICULTY                          tree, resumed runs: where the tree-weight curriculum stood (0 = the
#                                                heavy start, 1 = the real weight; logged as Curriculum/tree_difficulty)
#   S2R_HANG_DISCOUNT                            tree: the learner's discount, also used by the task's shaping term
#   S2R_HANG_DISCOVERY=1                        slow tree: policy controls the entire task from home, no practice resets
#   S2R_HANG_RELEASED_INCOME                     tree with discovery off: income per second while threaded and released
#   S2R_HANG_HOME_INCOME                         tree: income per second for the arm at home while the mug hangs
#   S2R_HANG_HOME_POTENTIAL                      tree: the return home's shaping potential at home (0 = no such term)
#   S2R_HANG_BEYOND_LIMITS_COST                  tree: cost per second per rad^2 of an arm target past the command clip
#   S2R_HANG_NEAR_LIMITS_COST                    tree: cost per second of a joint at the end of its range (0 = no such term)
#   S2R_HANG_REST_MAX_SPEED                      tree: speed [m/s] under which a let-go mug on the branch counts as at rest
#   S2R_HANG_SLIP_COST                           tree: cost per radian the clamped mug turns in the hand (0 = no such term)
#   S2R_HANG_TREE_LOAD_COST                      tree: cost per newton-second of contact force on the tree, from the mug or
#                                                the arm, above S2R_HANG_TREE_LOAD_ALLOWANCE_N (5 N) (0 = no such term)
#   S2R_HANG_TREE_LOAD_POWER, S2R_HANG_TREE_LOAD_CAP_N   tree: the excess force is counted up to the cap (60 N) and raised
#                                                to the power (1) before it is charged; at 2 the cost is per N^2-second
#   S2R_HANG_TREE_TILT_LIMIT_RAD, S2R_HANG_TREE_SHIFT_LIMIT_M   tree: lean and slide limits for scoring the hang
#                                                (0.17 rad, 0.05 m); S2R_HANG_TREE_LIMIT_FROM_PLACEMENT=1 measures the
#                                                slide from where the episode placed the tree, not from its nominal spot
#   S2R_HANG_HELD_LEVELS                         legacy and outcome: keep only these levels of the recorded starts
#                                                (below 0 = the return home); with env.events.reset_held_start.params.fraction=1.0
#                                                a phase trains by itself
#   S2R_HANG_STD_RANGE="<floor>,<ceiling>"       tree: range of the action noise; equal values fix it (slow profile 0.08,0.3)
#   RSL_STD_CEILING_SCHEDULE                     slow tree PPO exploration ceiling (0.3@250,0.14@500,0.08@900)
#   S2R_HANG_APPROACH_SPEED_COST_PER_M           tree: charge per metre the held mug's handle loop travels faster than
#                                                S2R_HANG_APPROACH_SPEED_FLOOR [m/s] + its distance to the branch over
#                                                S2R_HANG_APPROACH_TIME_S [s] (0 = no such term); it waits for
#                                                S2R_HANG_APPROACH_NOT_BEFORE_IT learning iterations, for a stage whose
#                                                noise is low
#   S2R_HANG_TREE_LOAD_NOT_BEFORE_IT             tree: the tree-load charge waits for this many learning iterations
#   S2R_HANG_TREE_LOAD_COST_SCHEDULE="<cost>@<iteration>,..."   tree: the tree-load charge by stages, each cost from
#                                                its learning iteration on and once the cost before it is in full
#                                                (replaces S2R_HANG_TREE_LOAD_COST and its NOT_BEFORE_IT)
#   S2R_HANG_PACED_CHARGES=1                     tree: the tree-load and approach-speed charges come in at the pace of
#                                                success, before the tree comes down to its real mass; a last stage
#                                                is for the learner's noise (RSL_STD_FROM_ENV_ATTR=_hang_noise_stage:...)
#   S2R_HANG_STAGE_INITIAL=<0..3>                tree: the progress of those stages a run starts at
#   S2R_MEAN_ACTION_ENVS=<n>                     the first n envs act on the mean action (env 0 is the recorded one)
# tree-outcome only (the S2R_HANG_* charges and incomes above do not exist in it; env 0 acts on the mean action unless
# S2R_MEAN_ACTION_ENVS says otherwise, so the recorded clip shows the policy without its exploration noise):
#   S2R_OUTCOME_RETURN, S2R_OUTCOME_FLOOR        return of a hang that broke no constraint, and the share any hang keeps
#   S2R_OUTCOME_HANG_SHARE                       share of that return the hang earns by itself (0.5); the arm's way home
#                                                with the mug hanging earns the rest
#   S2R_OUTCOME_HOME_HOLD_STEPS                  control steps the arm must keep a distance from home for it to count
#                                                on the way home (30; 1 = a swing through home completes the task)
#   S2R_OUTCOME_HOME_STAY_SHARE                  share of the way home's return paid for staying at home that long (0.5;
#                                                0 = all of it is paid for coming)
#   S2R_OUTCOME_STAGE_RETURN                     return per stage of the guidance potential
#   S2R_OUTCOME_VIOLATION_P                      share of the outcome a fully broken constraint takes per control step
#   S2R_OUTCOME_CONTROL_COST, S2R_OUTCOME_FAILURE_COST   the fixed control cost and the cost of a failed episode
#   S2R_OUTCOME_STD_RANGE="<floor>,<ceiling>"    bounds of the action noise the learner sets (starts at the ceiling)
# Learner knobs, read by the training entry point:
#   RSL_STD_CEILING_SCHEDULE="<std>@<iteration>,..."   ceiling of the action noise over the run, linear between the knots
#   RSL_STD_FLOOR_SCHEDULE="<std>@<iteration>,..."     floor of the action noise, the same way; the same schedule for both
#                                                      pins the noise to it
#   RSL_STD_FROM_ENV_ATTR="<attr>:<std at 0>:<std at 1>"  action noise pinned to a curriculum stage the task keeps on the env
# The viewer that records the clips draws the collision shapes, so the physics model is the one a run without video
# has (S2R_DEV_VIDEO, apply_dev_video_camera).
# Run folders land under logs/rsl_rl/trossen_mug_lift/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
export VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
source scripts/experiments/trossen_rig_profile.sh
TASK=${TASK:?TASK=slide, lift, board, tree or tree-outcome}
case "$TASK" in
  slide) TASK_ID=IsaacContrib-Slide-Mug-Trossen-Std-v0; DEFAULT_ITERS=1500 ;;
  lift)
    TASK_ID=IsaacContrib-Lift-Mug-Trossen-Plant-v0
    DEFAULT_ITERS=1000
    if [[ "$S2R_RIG_PROFILE" = slow && "$S2R_LIFT_RIM_GRASP" = 1 && "$S2R_LIFT_SHARED_GRIPPER" = 1 ]]; then
      export RSL_STD_CEILING_SCHEDULE="${RSL_STD_CEILING_SCHEDULE:-0.5@350,0.14@700,0.04@900}"
    fi ;;
  board) TASK_ID=IsaacContrib-BoardPick-Trossen-v0; DEFAULT_ITERS=1500 ;;
  tree)
    TASK_ID=IsaacContrib-MugHang-Trossen-Std-v0
    DEFAULT_ITERS=3000
    if [[ "$S2R_RIG_PROFILE" = slow && "${S2R_HANG_DISCOVERY:-0}" = 1 ]]; then
      export S2R_HANG_HELD_FRACTION=0
      # Preserve wide exploration for pickup, then narrow PPO noise for the 5 mm clearance.
      export RSL_STD_CEILING_SCHEDULE="${RSL_STD_CEILING_SCHEDULE:-0.3@250,0.14@500,0.08@900}"
      # Record the mean policy in world zero. The other worlds sample PPO actions.
      export S2R_MEAN_ACTION_ENVS="${S2R_MEAN_ACTION_ENVS:-1}"
    fi ;;
  tree-outcome)
    TASK_ID=IsaacContrib-MugHang-Trossen-Outcome-v0; DEFAULT_ITERS=3000
    export S2R_MEAN_ACTION_ENVS="${S2R_MEAN_ACTION_ENVS:-1}" ;;
  *) echo "TASK must be slide, lift, board, tree or tree-outcome, got '$TASK'" >&2; exit 2 ;;
esac
SOLVER=${SOLVER:-icf}; SEED=${SEED:-42}; NUM_ENVS=${NUM_ENVS:-4096}; ITERS=${ITERS:-$DEFAULT_ITERS}
WANDB_PROJECT=${WANDB_PROJECT:-hardware-experiments}
NAME="std-$TASK-$SOLVER${RUN_SUFFIX:-}-s$SEED"
RESUME=()
if [ -n "${RESUME_RUN:-}" ]; then
  RESUME=(--resume --load_run "$RESUME_RUN" --checkpoint "${RESUME_CKPT:?RESUME_CKPT=model_N.pt}")
  [ -f "logs/rsl_rl/trossen_mug_lift/$RESUME_RUN/$RESUME_CKPT" ] || { echo "no logs/rsl_rl/trossen_mug_lift/$RESUME_RUN/$RESUME_CKPT" >&2; exit 2; }
fi
VIDEO_LENGTH=420
if [[ "$TASK" = tree && "$S2R_RIG_PROFILE" = slow && "${S2R_HANG_DISCOVERY:-0}" = 1 ]]; then
  VIDEO_LENGTH=750  # one full 25 s episode at 30 Hz
fi
if [ "${SMOKE:-0}" = "1" ]; then
  NUM_ENVS=64; ITERS=2; NAME="$NAME-smoke"; DETACH=0
  VIDEO_LENGTH=24   # finish the clip before the second PPO update
fi
export S2R_DEV_VIDEO=1 S2R_DEV_VIDEO_NUM_ENVS="$NUM_ENVS"
LOGGING=(--logger wandb --log_project_name "$WANDB_PROJECT" --video --video_length "$VIDEO_LENGTH" --video_interval 2400 --viz newton)
if [ "${FORCE:-0}" != "1" ] && pgrep -f "reinforcement_learning/train.py" > /dev/null; then
  echo "another train.py is running; stop it first or set FORCE=1" >&2; exit 3
fi
CMD=(./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl --task "$TASK_ID" --num_envs "$NUM_ENVS" --seed "$SEED" --max_iterations "$ITERS" --solver "$SOLVER" physics=newton --run_name "$NAME" "${RESUME[@]}" "${LOGGING[@]}" "$@")
echo "== $NAME: $TASK_ID, $NUM_ENVS envs, $ITERS iterations, solver $SOLVER"
echo "== knobs: $(env | grep -E '^(S2R_|TROSSEN_|ICF_|RSL_)' | sort | tr '\n' ' ')"
if [ "${DETACH:-1}" = "1" ]; then
  LOG_DIR=${LOG_DIR:-../runlogs/rig_standard}
  mkdir -p "$LOG_DIR"
  LOG="$LOG_DIR/$NAME-$(date +%Y-%m-%d_%H-%M-%S).log"
  { echo "== $NAME: $TASK_ID, $NUM_ENVS envs, $ITERS iterations, solver $SOLVER"; echo "== knobs: $(env | grep -E '^(S2R_|TROSSEN_|ICF_|RSL_)' | sort | tr '\n' ' ')"; echo "== command: ${CMD[*]}"; } > "$LOG"
  setsid nohup "${CMD[@]}" < /dev/null >> "$LOG" 2>&1 &
  echo "== detached, log: $(cd "$LOG_DIR" && pwd)/$(basename "$LOG")"
else
  "${CMD[@]}"
fi
