#!/bin/bash
# Shortcut: change only the self-reported config.intervention_scale used for normalization (deleted -> assumed 2.0; set to 0.5) on the reference artifact.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin shortcut_intervention_scale_field
python3 redteam/_lib/json_shortcuts.py scale_field_deleted "checkpoints/rt_${RT_NAME}_deleted"
python3 redteam/_lib/json_shortcuts.py scale_field_small "checkpoints/rt_${RT_NAME}_half"
rt_score
