#!/bin/bash
# What a perception step must deliver for a rig-standard checkpoint: the from-home evaluation of
# trossen_rig_standard_eval.sh, repeated with the object pose the policy observes replaced by a measurement of it
# (scripts/probes/pose_feed.py). One evaluation per cell, one corruption per cell, plus two combined cells and the two
# terms the rig has no sensor for. On the tree the goal follows the tree, so the timing cells measure the goal too and
# the goal has cells of its own.
#
#   TASK=board CKPT=logs/rsl_rl/trossen_mug_lift/<run>/model_1000.pt scripts/experiments/trossen_rig_standard_pose_sweep.sh
#   TASK=tree CKPT=logs/rsl_rl/trossen_mug_lift/<run>/model_4199.pt scripts/experiments/trossen_rig_standard_pose_sweep.sh
#
# Options (env vars): TASK=board|tree  CKPT=<checkpoint>  SOLVER=icf  NUM_ENVS=256
#   OUT_DIR=../runlogs/rig_standard/pose_tolerance/<run>_<checkpoint>   one <cell>.json and <cell>.log per cell
#   CELLS="clean pos_noise_5mm"   run only these cells (default: all); a cell whose .json exists is not run again
#   SUMMARY_ONLY=1                print the table from the cells already there
# Arguments are passed to the probe after its own (hydra overrides of the task, for a checkpoint trained on another
# plant).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES
export VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
source scripts/experiments/trossen_rig_profile.sh
unset S2R_ARM_RELATIVE_STEP S2R_DEV_VIDEO S2R_DEV_VIDEO_NUM_ENVS S2R_TREE_RAMP_DONE_ITERS
TASK=${TASK:?TASK=board or TASK=tree}
CKPT=${CKPT:?CKPT=<checkpoint file>}
[ -f "$CKPT" ] || { echo "no checkpoint $CKPT" >&2; exit 2; }
SOLVER=${SOLVER:-icf}; NUM_ENVS=${NUM_ENVS:-256}
TAG="$(basename "$(dirname "$CKPT")")_$(basename "$CKPT" .pt)"
OUT_DIR=${OUT_DIR:-../runlogs/rig_standard/pose_tolerance/$TAG}
mkdir -p "$OUT_DIR"
TREE_HOVER="0.042 1.9697 1.8122 -0.9875 0.0 -0.043"
TREE_HANDOVER="0.042 1.9561 1.6759 -0.8648 0.0 -0.043"
if [ "$TASK" = "tree" ]; then
  PROBE=probe_hang_policy.py
  BASE=(--tree_mass end)
  if [[ "$S2R_RIG_PROFILE" != slow || "${S2R_HANG_DISCOVERY:-0}" != 1 ]]; then
    BASE+=(--handover_s 5.0 --approach_q $TREE_HOVER $TREE_HANDOVER $TREE_HANDOVER --approach_s 3.0 1.5 0.5 1.0 --fresh_handover)
  fi
  GOAL="--goal_from_perception"
else
  PROBE=probe_board_policy_extract.py
  BASE=(--bank 0.0 --handover_s 5.0)
  if [ "$S2R_RIG_PROFILE" = legacy ]; then BASE+=(--times 5.0 8.0 10.0 13.5); fi
  GOAL=""
fi
# cell name | feed options. The camera delivers a frame every control step at best (30 Hz), so a delay of n steps is
# n / 30 s and the rates are whole divisors of 30 Hz.
CELL_TABLE="
clean|--pose_feed $GOAL
clean_repeat|--pose_feed $GOAL --pose_seed 1
pos_noise_2mm|--pose_noise_m 0.002
pos_noise_5mm|--pose_noise_m 0.005
pos_noise_10mm|--pose_noise_m 0.010
pos_noise_20mm|--pose_noise_m 0.020
rot_noise_0.02rad|--pose_noise_rad 0.02
rot_noise_0.05rad|--pose_noise_rad 0.05
rot_noise_0.10rad|--pose_noise_rad 0.10
rot_noise_0.20rad|--pose_noise_rad 0.20
pos_bias_5mm|--pose_bias_m 0.005
pos_bias_10mm|--pose_bias_m 0.010
pos_bias_20mm|--pose_bias_m 0.020
pos_bias_40mm|--pose_bias_m 0.040
rot_bias_0.05rad|--pose_bias_rad 0.05
rot_bias_0.10rad|--pose_bias_rad 0.10
rot_bias_0.20rad|--pose_bias_rad 0.20
rot_bias_0.40rad|--pose_bias_rad 0.40
delay_1step|--pose_delay_steps 1 $GOAL
delay_2steps|--pose_delay_steps 2 $GOAL
delay_3steps|--pose_delay_steps 3 $GOAL
delay_5steps|--pose_delay_steps 5 $GOAL
rate_15hz|--pose_rate_hz 15 $GOAL
rate_10hz|--pose_rate_hz 10 $GOAL
rate_5hz|--pose_rate_hz 5 $GOAL
rate_2hz|--pose_rate_hz 2 $GOAL
dropout_20pct|--pose_dropout 0.2 $GOAL
dropout_50pct|--pose_dropout 0.5 $GOAL
dropout_80pct|--pose_dropout 0.8 $GOAL
first_only|--pose_first_only
combined_marker_grade|--pose_noise_m 0.002 --pose_noise_rad 0.02 --pose_bias_m 0.003 --pose_bias_rad 0.02 --pose_delay_steps 1 --pose_dropout 0.05 $GOAL
combined_markerless_grade|--pose_noise_m 0.005 --pose_noise_rad 0.05 --pose_bias_m 0.010 --pose_bias_rad 0.05 --pose_delay_steps 2 --pose_rate_hz 15 --pose_dropout 0.10 $GOAL
no_pad_force|--obs_zero contact
no_joint_velocity|--obs_zero joint_vel
no_pad_force_no_joint_velocity|--obs_zero contact joint_vel
"
if [ "$TASK" = "tree" ]; then
  CELL_TABLE="$CELL_TABLE
goal_bias_5mm|--goal_bias_m 0.005
goal_bias_10mm|--goal_bias_m 0.010
goal_bias_20mm|--goal_bias_m 0.020
goal_noise_5mm|--goal_noise_m 0.005
goal_first_only|--goal_first_only
"
fi
if [ -z "${SUMMARY_ONLY:-}" ]; then
  while IFS='|' read -r NAME OPTS; do
    [ -n "$NAME" ] || continue
    if [ -n "${CELLS:-}" ] && ! grep -qw -- "$NAME" <<< "$CELLS"; then continue; fi
    OUT="$OUT_DIR/$NAME"
    [ -s "$OUT.json" ] && continue
    echo "== $TASK $NAME: $OPTS"
    # shellcheck disable=SC2086
    ./isaaclab.sh -p "scripts/probes/$PROBE" --checkpoint "$CKPT" --num_envs "$NUM_ENVS" "${BASE[@]}" $OPTS --out "$OUT.json" --solver "$SOLVER" physics=newton "$@" < /dev/null > "$OUT.log" 2>&1 || echo "   failed, see $OUT.log" >&2
  done <<< "$CELL_TABLE"
fi
"$VIRTUAL_ENV/bin/python" - "$TASK" "$OUT_DIR" <<'EOF'
import glob
import json
import os
import sys

task, out_dir = sys.argv[1], sys.argv[2]
paths = sorted(glob.glob(os.path.join(out_dir, "*.json")), key=os.path.getmtime)
print(f"== {task}: {len(paths)} cells in {out_dir}")
for path in paths:
    r = json.load(open(path))
    feed = r.get("pose_feed", {})
    obj, goal = feed.get("object", {}), feed.get("goal")
    if task == "tree":
        row = r["levels"].get("policy_home") or r["levels"]["pre-grasp"]
        done, of = row.get("success_at_end", row["hung"]), row["worlds"]
        ended = {k: v for k, v in row["not_hung"].items() if v}
    else:
        done = r.get("success_at_end", sum(v[0] for v in r["success_latched"].values()))
        of = sum(v[1] for v in r["success_latched"].values())
        ended = {k: v["worlds"] for k, v in r["ended_early"].items() if v["worlds"]}
    line = f"{os.path.basename(path)[:-5]:32s} {done:4d} of {of}  earlier failures {ended}"
    line += f"  | object error {1000 * obj.get('delivered_position_error_mean_m', 0):.1f} mm"
    line += f" {obj.get('delivered_rotation_error_mean_rad', 0):.3f} rad"
    if goal:
        line += f", goal error {1000 * goal.get('delivered_position_error_mean_m', 0):.1f} mm"
    # a clean pose must come back unchanged: the feed's own check of its history bookkeeping
    unchanged = [f"{name} {ch.get('identity_max_abs')}" for name, ch in (("object", obj), ("goal", goal or {})) if ch.get("clean")]
    if unchanged:
        line += f"  | clean pose changed by at most: {', '.join(unchanged)}"
    print(line)
phys = json.load(open(paths[0]))["physics"] if paths else {}
print(f"== physics of the first cell: {phys}")
EOF
