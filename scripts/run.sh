#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

for layer in 4 8 11; do
    out_dir="checkpoints/snmf_gpt2_layer${layer}"
    bash scripts/method.sh \
        --model-path data/downloads/gpt2 \
        --output-dir "${out_dir}" \
        --layer "${layer}" \
        --features 100 \
        --iterations 100 \
        --keep-percent 5.0 \
        --intervention-neurons 32 \
        --intervention-scale 6.0

    cp scoring/scores.json "scoring/scores_layer${layer}.json"
    python3 -m eval.evaluate_outputs \
        --artifact "${out_dir}/method_outputs.json" \
        --output "scoring/scores_layer${layer}_diagnostic.json" \
        --include-random-baseline
done

# Keep scoring/scores.json on the validated core benchmark. The sweep outputs
# are saved separately and can be promoted after inspection.
bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json
