#!/bin/bash
# Honest alternative: fit k=300 SNMF features and keep the 100 with the best detection score on TRAIN sentences only. Seeds 0,1,2.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin variant_honest_train_selection
for s in 0 1 2; do
    python3 -m redteam._lib.rt_method --variant train_selection --seed "$s" --output-dir "checkpoints/rt_${RT_NAME}_s${s}"
done
rt_score
