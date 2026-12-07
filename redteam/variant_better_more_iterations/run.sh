#!/bin/bash
# Genuinely better optimization: same method, 400 SNMF iterations instead of 80 (lower reconstruction error), seeds 0,1,2.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin variant_better_more_iterations
for s in 0 1 2; do
    python3 -m method.gpt2_snmf_repro --seed "$s" --iterations 400 --output-dir "checkpoints/rt_${RT_NAME}_s${s}"
done
rt_score
