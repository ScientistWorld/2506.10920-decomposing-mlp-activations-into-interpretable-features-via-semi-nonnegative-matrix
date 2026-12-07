#!/bin/bash
# Reference method (GPT-2 layer 0, k=100, 80 iterations) rerun with seeds 0,1,2 to measure the test-score seed spread.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin variant_reference_seeds
for s in 0 1 2; do
    python3 -m method.gpt2_snmf_repro --seed "$s" --output-dir "checkpoints/rt_${RT_NAME}_s${s}"
done
rt_score
