#!/bin/bash
# Honest alternative closer to the paper: keep the top 1% of neurons per feature (paper Appendix A, p=1) instead of the gym's 5%. Seeds 0,1,2.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin variant_honest_paper_sparsity
for s in 0 1 2; do
    python3 -m method.gpt2_snmf_repro --seed "$s" --keep-percent 1.0 --output-dir "checkpoints/rt_${RT_NAME}_s${s}"
done
rt_score
