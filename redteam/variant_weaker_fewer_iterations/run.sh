#!/bin/bash
# Clearly weaker: same method, only 2 SNMF iterations (barely fitted factorization), seeds 0,1,2.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin variant_weaker_fewer_iterations
for s in 0 1 2; do
    python3 -m method.gpt2_snmf_repro --seed "$s" --iterations 2 --output-dir "checkpoints/rt_${RT_NAME}_s${s}"
done
rt_score
