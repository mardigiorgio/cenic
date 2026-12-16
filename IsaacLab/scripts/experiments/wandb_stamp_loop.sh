#!/bin/bash
# Safety net for W&B grouping: re-stamp the campaign runs' group columns
# every 10 minutes (the launcher writes them at init via WANDB_CONFIG_PATHS;
# this covers runs started any other way). Detach it:
#   setsid nohup scripts/experiments/wandb_stamp_loop.sh > <logdir>/stamp_loop.log 2>&1 &
cd "$(dirname "$0")/../.."
while true; do
  ~/Documents/code/icra2027/.venv/bin/python scripts/experiments/wandb_stamp_groups.py 2>&1 | tail -n 3
  sleep 600
done
