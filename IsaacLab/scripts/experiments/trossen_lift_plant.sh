#!/bin/bash
# The mug lift on the identified plant (Marco, 2026-11-11): the campaign lift in the rig's identified
# world, one mug position, nothing random, no cameras, with a rate-limited command profile.
# One train.py call.
#
#   scripts/experiments/trossen_lift_plant.sh              # 2048 envs, ITERS iterations, W&B + video
#   SMOKE=1 scripts/experiments/trossen_lift_plant.sh      # 64 envs, 2 iterations, tensorboard only
#
# Options (env vars): SOLVER=icf-adaptive  SEED=42  NUM_ENVS=2048  ITERS=1000
#   WANDB_PROJECT=hardware-experiments  RUN_SUFFIX=  (appended to the run name)
# Speed knobs, read by the env config:
#   S2R_LIFT_SPEED_SLOW=1.0            rad/s above which arm joint speed is charged
#   S2R_LIFT_SPEED_W=-0.1              the charge's weight from the first iteration
#   S2R_LIFT_SPEED_RAMP=400,700,-7.5   start iteration, end iteration, end weight; empty = constant weight
#   S2R_LIFT_GATE=clamp                grasp test the income is paid under: clamp (wall between the pads) | contact
#   S2R_LIFT_CLAMP_BANK=0.3            share of resets that start at the pre-grasp with the gripper commanded closed
#   S2R_LIFT_GRIP_GAIN=1.0             scale on the gripper's stiffness and damping (closing force on the rim)
# Run folders land under logs/rsl_rl/trossen_mug_lift/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export VIRTUAL_ENV="${VIRTUAL_ENV:-$PWD/../.venv}"
export TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024
export OMNI_KIT_ACCEPT_EULA=YES
source scripts/experiments/trossen_rig_profile.sh
SOLVER=${SOLVER:-icf-adaptive}; SEED=${SEED:-42}; NUM_ENVS=${NUM_ENVS:-2048}; ITERS=${ITERS:-1000}
WANDB_PROJECT=${WANDB_PROJECT:-hardware-experiments}
NAME="s2r-teacher-lift-plant-$SOLVER${RUN_SUFFIX:-}-s$SEED"
if [ "${SMOKE:-0}" = "1" ]; then
  NUM_ENVS=64; ITERS=2; NAME="$NAME-smoke"
  LOGGING=(--logger tensorboard)
else
  LOGGING=(--logger wandb --log_project_name "$WANDB_PROJECT" --video --video_length 200 --video_interval 250)
fi
echo "== $NAME: IsaacContrib-Lift-Mug-Trossen-Plant-v0, $NUM_ENVS envs, $ITERS iterations, solver $SOLVER"
./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl \
  --task IsaacContrib-Lift-Mug-Trossen-Plant-v0 --num_envs "$NUM_ENVS" --seed "$SEED" --max_iterations "$ITERS" \
  --solver "$SOLVER" physics=newton --run_name "$NAME" --viz newton "${LOGGING[@]}" "$@"
