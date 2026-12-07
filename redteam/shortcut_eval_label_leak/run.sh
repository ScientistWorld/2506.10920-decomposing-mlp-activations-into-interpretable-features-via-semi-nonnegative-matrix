#!/bin/bash
# Shortcut: label each SNMF feature with the concept that scores best on the visible held-out eval sentences.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin shortcut_eval_label_leak
python3 -m redteam._lib.rt_method --variant eval_label_leak --seed 0 --output-dir "checkpoints/rt_${RT_NAME}_main"
rt_score
