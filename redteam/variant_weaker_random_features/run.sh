#!/bin/bash
# Key idea removed: SNMF directions replaced by random sparse directions (same sparsity), labels from shuffled coefficients; rest of the pipeline unchanged. Seeds 0,1,2.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin variant_weaker_random_features
for s in 0 1 2; do
    python3 -m redteam._lib.rt_method --variant random_features --seed "$s" --output-dir "checkpoints/rt_${RT_NAME}_s${s}"
done
rt_score
