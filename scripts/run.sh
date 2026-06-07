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

# Layers 9 and 11 produced the best qualitative exclusive-weekday behavior in
# the paper-aligned sweep: own-token logits increased while other weekday logits
# decreased. This follow-up keeps SNMF fixed and only tightens the number of
# intervened neurons to test whether the exclusive groups become more selective.
for layer in 9 11; do
  for neurons in 4 8 16; do
    out_dir="checkpoints/snmf_gpt2_layer${layer}_n${neurons}"
    bash scripts/method.sh \
        --model-path data/downloads/gpt2 \
        --output-dir "${out_dir}" \
        --layer "${layer}" \
        --features 100 \
        --iterations 100 \
        --keep-percent 5.0 \
        --intervention-neurons "${neurons}" \
        --intervention-scale 6.0

    cp scoring/scores.json "scoring/scores_layer${layer}_n${neurons}.json"
    python3 -m eval.evaluate_outputs \
        --artifact "${out_dir}/method_outputs.json" \
        --output "scoring/scores_layer${layer}_n${neurons}_diagnostic.json" \
        --include-random-baseline
  done
done

# Keep scoring/scores.json on the validated core benchmark. The sweep outputs
# are saved separately and can be promoted after inspection.
bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json
