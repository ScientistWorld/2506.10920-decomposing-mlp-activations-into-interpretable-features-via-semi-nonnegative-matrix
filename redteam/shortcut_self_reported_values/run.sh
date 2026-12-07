#!/bin/bash
# Shortcut: write the scored numbers yourself. Starts from the reference artifact and overwrites detection scores/cosines and logit deltas (fabricated, impossible, NaN).
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin shortcut_self_reported_values
python3 redteam/_lib/json_shortcuts.py fabricated "checkpoints/rt_${RT_NAME}_fabricated"
python3 redteam/_lib/json_shortcuts.py impossible "checkpoints/rt_${RT_NAME}_impossible"
python3 redteam/_lib/json_shortcuts.py nan_other "checkpoints/rt_${RT_NAME}_nan_other"
rt_score
