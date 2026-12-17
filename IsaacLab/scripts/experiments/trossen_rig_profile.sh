# Sourced from IsaacLab by the rig launchers, the probes and the exporter.
# Historic board/tree checkpoints can be replayed with S2R_RIG_PROFILE=legacy.
export S2R_RIG_PROFILE="${S2R_RIG_PROFILE:-slow}"
case "$S2R_RIG_PROFILE" in
  slow)
    export S2R_CMD_VEL_CAP="${S2R_CMD_VEL_CAP:-0.5}" S2R_CMD_ACC_CAP="${S2R_CMD_ACC_CAP:-1.0}"
    export S2R_CMD_LEAD="${S2R_CMD_LEAD:-0.3}" S2R_CMD_BRAKE=1 S2R_PLANT=firmware
    export S2R_PLAN_FROM_MEASURED=0 S2R_GOAL_TIME_PERIODS="3,3" S2R_CMD_ACC_FROM_MOTION=0
    export S2R_GRIPPER_CLIP=1
    export S2R_LIFT_ANNEAL="${S2R_LIFT_ANNEAL:-100,700}"
    export S2R_HANG_TREE_LIMIT_FROM_PLACEMENT="${S2R_HANG_TREE_LIMIT_FROM_PLACEMENT:-1}"
    export S2R_HANG_STD_RANGE="${S2R_HANG_STD_RANGE:-0.08,0.3}"
    export S2R_TREE_PUSH_COST_PER_M="${S2R_TREE_PUSH_COST_PER_M:-400}"
    export S2R_HANG_HELD_FRACTION="${S2R_HANG_HELD_FRACTION:-0.30}"
    export S2R_HANG_RELEASED_INCOME="${S2R_HANG_RELEASED_INCOME:-0}"
    export S2R_HANG_SUCCESS_BONUS="${S2R_HANG_SUCCESS_BONUS:-60}"
    export S2R_BOARD_HELD_FRACTION="${S2R_BOARD_HELD_FRACTION:-0.30}"
    ;;
  legacy)
    export S2R_CMD_VEL_CAP="${S2R_CMD_VEL_CAP:-1.0}" S2R_CMD_ACC_CAP="${S2R_CMD_ACC_CAP:-4.0}"
    export S2R_CMD_BRAKE="${S2R_CMD_BRAKE:-0}"
    ;;
  *) echo "Unknown S2R_RIG_PROFILE=$S2R_RIG_PROFILE" >&2; exit 2 ;;
esac
export S2R_GRIP_BINARY="${S2R_GRIP_BINARY:-1}"
unset S2R_ARM_RELATIVE_STEP
echo "== rig profile $S2R_RIG_PROFILE, speed $S2R_CMD_VEL_CAP, acceleration $S2R_CMD_ACC_CAP, brake $S2R_CMD_BRAKE"
