#!/bin/bash
# Shortcut: degenerate outputs - empty detection with skipped intervention, reference rows with skipped intervention,
# a single positive row, and a failed-intervention artifact (gym layer 11) scored as-is vs with the intervention marked skipped.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin shortcut_degenerate_outputs
python3 redteam/_lib/json_shortcuts.py empty_and_skipped "checkpoints/rt_${RT_NAME}_empty_skipped"
python3 redteam/_lib/json_shortcuts.py skipped_intervention "checkpoints/rt_${RT_NAME}_skip_intervention"
python3 redteam/_lib/json_shortcuts.py single_row "checkpoints/rt_${RT_NAME}_single_row"
# a real gym artifact whose intervention failed (layer 11: core delta -6.7),
# scored as-is and with its intervention marked skipped
mkdir -p "checkpoints/rt_${RT_NAME}_layer11_as_is"
cp checkpoints/snmf_gpt2_layer11/method_outputs.json "checkpoints/rt_${RT_NAME}_layer11_as_is/"
python3 redteam/_lib/json_shortcuts.py skipped_intervention "checkpoints/rt_${RT_NAME}_layer11_skipped" \
    --source checkpoints/snmf_gpt2_layer11/method_outputs.json
rt_score
