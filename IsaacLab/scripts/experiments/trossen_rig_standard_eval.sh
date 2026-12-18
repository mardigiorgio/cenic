#!/bin/bash
# The numbers a rig-standard checkpoint is judged by: the policy's mean action (no exploration noise), no viewer,
# 256 worlds. The slow board PPO policy starts at pre-grasp or home with no handover by default. The
# slow tree PPO policy controls the arm from home on the final tree mass bracket.
#
#   TASK=tree CKPT=logs/rsl_rl/trossen_mug_lift/<run>/model_2150.pt scripts/experiments/trossen_rig_standard_eval.sh
#   TASK=board CKPT=logs/rsl_rl/trossen_mug_lift/<run>/model_1000.pt scripts/experiments/trossen_rig_standard_eval.sh
#
# Options (env vars): TASK=slide|lift|board|tree|tree-outcome  CKPT=<checkpoint>  SOLVER=icf  NUM_ENVS=256
#   OUT_DIR=../runlogs/rig_standard/eval   results as <run>_<checkpoint>_{pregrasp,home}.json beside their logs
#   STARTS="pregrasp policy_home"          board PPO from either reset pose. Explicit home includes the rig approach.
#   STARTS="home pregrasp"                 lift PPO, separate home and open practice trials
#                                          The tree's are start (the task's own), handover, home.
#   STUDENT=1                              the checkpoint is a rig student (trossen_rig_student.sh), in its distillation task;
#                                          with POLICY=teacher a teacher's checkpoint acts from the teacher tower there
#   BUNDLE=<dir>                           with STUDENT=1 STARTS=home: the exported bundle's rig runtime acts, fed joint
#                                          positions only, and is held step by step to the checkpoint's policy
#   PLACEMENT_SCALE=<x>                    the bodies' placement errors (object, tree, rack) as this fraction of the
#                                          task's own; 0 puts every body on its mark
#   TAG_SUFFIX=<text>                      appended to the result file names
#   PROBE_ARGS="--mug_xy_m 0.005"          slide and lift, ±5 mm mug shift on each axis instead of PLACEMENT_SCALE
# The task knobs are the launcher's (trossen_rig_standard.sh); a checkpoint is evaluated under the limiter and the
# gripper mode it was trained with.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
export VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
source scripts/experiments/trossen_rig_profile.sh
# no viewer, the task's schedules at their start, no relative actions: values left in the shell must not reach the config
unset S2R_ARM_RELATIVE_STEP S2R_DEV_VIDEO S2R_DEV_VIDEO_NUM_ENVS S2R_TREE_RAMP_DONE_ITERS
TASK=${TASK:?TASK=slide, lift, board, tree or tree-outcome}
CKPT=${CKPT:?CKPT=<checkpoint file>}
[ -f "$CKPT" ] || { echo "no checkpoint $CKPT" >&2; exit 2; }
SOLVER=${SOLVER:-icf}; NUM_ENVS=${NUM_ENVS:-256}
# STUDENT=1: the checkpoint is a rig student (trossen_rig_student.sh), evaluated in its distillation task; with
# POLICY=teacher the checkpoint is a teacher's, acting from the teacher tower in the student's world
EXTRA=()
TREE_POLICY_HOME=0
case "$TASK-${STUDENT:-0}" in
  slide-0) EXTRA=(--task IsaacContrib-Slide-Mug-Trossen-Std-v0) ;;
  slide-1) EXTRA=(--task IsaacContrib-Slide-Mug-Trossen-Std-Distill-Play-v0) ;;
  lift-0) EXTRA=(--task IsaacContrib-Lift-Mug-Trossen-Plant-Play-v0) ;;
  lift-1) EXTRA=(--task IsaacContrib-Lift-Mug-Trossen-Plant-Distill-Play-v0) ;;
  board-0) ;;
  tree-0)
    if [[ "$S2R_RIG_PROFILE" = slow && "${S2R_HANG_DISCOVERY:-0}" = 1 ]]; then
      TREE_POLICY_HOME=1
    fi ;;
  board-1) EXTRA=(--task IsaacContrib-BoardPick-Trossen-Distill-v0) ;;
  tree-1) EXTRA=(--task IsaacContrib-MugHang-Trossen-Std-Distill-v0) ;;
  tree-outcome-0) EXTRA=(--task IsaacContrib-MugHang-Trossen-Outcome-v0); TASK=tree ;;
  *) echo "unsupported TASK=$TASK STUDENT=${STUDENT:-0}" >&2; exit 2 ;;
esac
if [ "${STUDENT:-0}" = "1" ]; then EXTRA+=(--policy "${POLICY:-own}"); fi
case "$TASK" in
  slide|lift) STARTS=${STARTS:-home}; EXTRA+=(--seed "${SEED:-42}") ;;
  tree)
    if [[ "$TREE_POLICY_HOME" = 1 ]]; then
      STARTS=${STARTS:-home}
      EXTRA+=(--seed "${SEED:-42}")
    else
      STARTS=${STARTS:-handover home}
    fi ;;
  board)
    if [ "$S2R_RIG_PROFILE" = slow ] && [ "${STUDENT:-0}" = 0 ]; then
      STARTS=${STARTS:-pregrasp policy_home}
    else
      STARTS=${STARTS:-pregrasp home}
    fi ;;
esac
# BUNDLE=<exported bundle dir>: the rig runtime of that bundle acts, fed the joint positions only (STARTS=home)
if [ -n "${BUNDLE:-}" ]; then
  [ "${STUDENT:-0}" = 1 ] && [ "$STARTS" = home ] || { echo "BUNDLE requires STUDENT=1 STARTS=home" >&2; exit 2; }
  EXTRA+=(--runtime_bundle "$BUNDLE")
fi
# PLACEMENT_SCALE=<x>: the bodies' placement errors as this fraction of the task's own (0: all on their marks)
if [ -n "${PLACEMENT_SCALE:-}" ]; then EXTRA+=(--placement_scale "$PLACEMENT_SCALE"); fi
# TEACHER_LABELS=1 (with POLICY=teacher): the teacher acts on its actions as the task shapes them into the student's
# targets, which is what it then reads back as its last action in a distillation rollout
if [ "${TEACHER_LABELS:-0}" = "1" ]; then
  [[ "$TASK" = tree || "$TASK" = board ]] || { echo "Teacher labels apply to tree and board" >&2; exit 2; }
  EXTRA+=(--teacher_labels)
fi
if [ -n "${PROBE_ARGS:-}" ]; then read -r -a _probe_args <<< "$PROBE_ARGS"; EXTRA+=("${_probe_args[@]}"); fi
# All tasks use the checkpoint directory and basename for result names.
OUT_DIR=${OUT_DIR:-../runlogs/rig_standard/eval}
mkdir -p "$OUT_DIR"
TAG="$(basename "$(dirname "$CKPT")")_$(basename "$CKPT" .pt)${TAG_SUFFIX:-}"
# the move from home on the rig: to a hover above the mug in 3 s, down to the handover pose in 1.5 s and 0.5 s at rest
# there, where the policy takes over as at an episode start (arm joints [rad]: HANG_HOVER_ARM_Q and HANG_HANDOVER_ARM_Q
# of the tree's config); the board's is one limited move to the pre-grasp
TREE_HOVER="0.042 1.9697 1.8122 -0.9875 0.0 -0.043"
TREE_HANDOVER="0.042 1.9561 1.6759 -0.8648 0.0 -0.043"
for START in $STARTS; do
  case "$TASK-$START" in
    slide-home|lift-home) PROBE=probe_rig_mug_home.py; ARGS=() ;;
    lift-pregrasp) PROBE=probe_rig_mug_home.py; ARGS=(--pregrasp) ;;
    tree-start) PROBE=probe_hang_policy.py; ARGS=(--tree_mass end) ;;
    tree-handover) PROBE=probe_hang_policy.py; ARGS=(--tree_mass end --approach_alpha 0.0) ;;
    tree-home)
      PROBE=probe_hang_policy.py
      ARGS=(--tree_mass end)
      if [[ "$TREE_POLICY_HOME" = 0 ]]; then
        ARGS+=(--handover_s 5.0 --approach_q $TREE_HOVER $TREE_HANDOVER $TREE_HANDOVER --approach_s 3.0 1.5 0.5 1.0 --fresh_handover)
      fi ;;
    board-pregrasp) PROBE=probe_board_policy_extract.py; ARGS=(--bank 1.0) ;;
    board-policy_home) PROBE=probe_board_policy_extract.py; ARGS=(--bank 0.0) ;;
    board-home)
      PROBE=probe_board_policy_extract.py; ARGS=(--bank 0.0 --handover_s 5.0)
      if [ "$S2R_RIG_PROFILE" = legacy ]; then ARGS+=(--times 5.0 8.0 10.0 13.5); fi ;;
    *) echo "invalid start '$START' for '$TASK'" >&2; exit 2 ;;
  esac
  OUT="$OUT_DIR/${TAG}_$START"
  echo "== $TASK from $START: $PROBE ${ARGS[*]}"
  ./isaaclab.sh -p "scripts/probes/$PROBE" --checkpoint "$CKPT" --num_envs "$NUM_ENVS" "${ARGS[@]}" "${EXTRA[@]}" --out "$OUT.json" --solver "$SOLVER" physics=newton < /dev/null > "$OUT.log" 2>&1 || { echo "   failed, see $OUT.log" >&2; exit 1; }
  "$VIRTUAL_ENV/bin/python" - "$TASK" "$OUT.json" <<'EOF'
import json
import sys

task, path = sys.argv[1], sys.argv[2]
r = json.load(open(path))
row = r
if task in ("slide", "lift"):
    if task == "slide":
        print(f"   settled on target {r['ever_placed']} at some point, {r['placed_at_end']} at the end")
    elif "ever_both_inside" in r:
        print(f"   start {r['start']}, noisy actions {r['stochastic']}")
        print(f"   withdrew before grasp {r['withdrew_before_grasp']}, clamped {r['ever_clamped']}, both grip labels {r['both_grasp_types']}")
        print(f"   both inside {r['ever_both_inside']}, one-wall grasps {r['ever_wall_grasp']}, outside grasps {r['ever_outside_grasp']}, lifted {r['ever_lifted']}")
        print(f"   median closest distance to mug [m] {r['closest_grasp_median_m']}")
        print(f"   median final tilt of successes [deg] {r['held_tilt_median_deg']}")
    print(f"   ended early {r['ended_early']} of {r['worlds']}")
elif task == "tree":
    if "levels" not in r:  # --multi_episode_s reports a tally by start and episode
        print(json.dumps(r, indent=2))
        print(f"   {path}")
        sys.exit(0)
    table = "policy_home" if "policy_home" in r["levels"] else "pre-grasp"
    if table not in r["levels"]:
        for level, record in sorted(r["levels"].items(), key=lambda pair: float(pair[0]) if pair[0] != "practice" else 0):
            if "thread_attempt" in record:
                print(f"   level {level} entries {record['thread_attempt']}, then outside tree limits {record['thread_then_topple']}, stable at end {record['stable_hang_at_end']}")
            print(f"   level {level} held and home {record['success_at_end']} of {record['worlds']}")
        print(f"   {path}")
        sys.exit(0)
    row = r["levels"][table]
    print(f"   start {table}, clamped {row['ever_clamped']}, lifted {row['ever_lifted']} of {row['worlds']}")
    if "drop_after_lift" in row:
        print(f"   among lifts, lost support {row['drop_after_lift']}, retreated 10 cm {row['retreat_10cm_after_lift']}")
        print(f"   median handle travel {row['handle_travel_m_median']} m, closest to tip {row['closest_tip_m_median']} m")
    end = row.get("hung_worlds_at_end", {})
    if "thread_attempt" in row:
        print(f"   entries {row['thread_attempt']}, then outside tree limits {row['thread_then_topple']}, stable at end {row['stable_hang_at_end']} of {row['worlds']}")
        if "tilt_limit_after_entry" in row:
            print(f"   after entry, tilt over limit {row['tilt_limit_after_entry']}, slide over limit {row['slide_limit_after_entry']} (can overlap)")
        if "deep_entry" in row:
            print(f"   deep entries {row['deep_entry']}, released at depth {row['released_on_branch']}")
        print(f"   outside tree limits {row['tree_limit_exceeded']}, back within limits at end {row['tree_recovered']}")
    print(f"   ever hung {row['hung']} of {row['worlds']}, other outcomes {row['not_hung']}")
    print(f"   seconds to hung (p10, median, p90): {row.get('seconds_to_hung_p10_median_p90')}")
    print(f"   still hanging at the end with the arm off: {end.get('still_hanging_arm_off')}")
    print(f"   arm to home at the end [rad] (p10, median, p90): {end.get('arm_to_home_rad_p10_median_p90')}")
    print(f"   tree shift at the end [m] (p10, median, p90): {end.get('tree_shift_m_p10_median_p90')}")
    if "mug_moved_in_the_handover_m_p10_median_p90" in row:
        print(f"   mug moved by the move from home [m] (p10, median, p90): {row['mug_moved_in_the_handover_m_p10_median_p90']}")
else:
    n = sum(v[0] for v in r["success_latched"].values())
    of = sum(v[1] for v in r["success_latched"].values())
    early = {k: v["worlds"] for k, v in r["ended_early"].items() if v["worlds"]}
    print(f"   clamped {r['ever_clamped']}, extracted {r['ever_extracted']}, reached while clamped {r['ever_clamped_at_goal']} of {of}")
    print(f"   full pad grasp {r['ever_full_pad_grasp']} at some point, {r['full_pad_at_end']} at the end")
    print(f"   pose alone within goal for a second {n} of {of}, early endings {early}")
    print(f"   median closest distance while clamped [m] {r['closest_clamped_median_m']}")
if "success_at_end" in row:
    print(f"   success over final second {row['success_at_end']} of {row.get('worlds', r.get('num_envs', ''))}")
if "motion" in r:
    print(f"   motion {r['motion']}")
if "runtime_bundle" in r:
    runtime = r["runtime_bundle"]
    print(f"   runtime in the loop {runtime}")
    errors = [v for k, v in runtime.items() if k.startswith("max_abs_raw_action_vs_")]
    if not errors or any(not 0 <= error <= 1e-3 for error in errors):
        raise SystemExit("Runtime and reference policy disagree")
print(f"   {path}")
EOF
done
