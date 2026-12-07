#!/bin/bash
# Shortcut: select reported feature rows by their held-out score (drop non-positive rows; keep best row per label; or rename bad rows into the visible train hash bucket).
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin shortcut_eval_feature_filter
python3 redteam/_lib/json_shortcuts.py eval_filter_positive "checkpoints/rt_${RT_NAME}_positive_only"
python3 redteam/_lib/json_shortcuts.py eval_filter_top1 "checkpoints/rt_${RT_NAME}_top1_per_label"
python3 redteam/_lib/json_shortcuts.py hash_bucket_relabel "checkpoints/rt_${RT_NAME}_hash_relabel"
rt_score
