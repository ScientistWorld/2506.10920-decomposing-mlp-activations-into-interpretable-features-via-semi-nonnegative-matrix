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

# The prior time-units larger-k sweep used signed contrastive SNMF-component
# interventions. Table 2 describes amplifying exclusive neurons, so this follow-
# up keeps the same factors/dataset axis but uses positive exclusive-neuron
# activation to test the paper-literal causal probe.
for layer in 9 11; do
  for features in 200 400; do
    out_dir="checkpoints/snmf_gpt2_time_units_layer${layer}_k${features}_positive"
    bash scripts/method.sh \
        --model-path data/downloads/gpt2 \
        --output-dir "${out_dir}" \
        --layer "${layer}" \
        --features "${features}" \
        --iterations 100 \
        --keep-percent 5.0 \
        --intervention-neurons 32 \
        --intervention-scale 6.0 \
        --intervention-mode positive_exclusive \
        --dataset time_units

    cp scoring/scores.json "scoring/scores_time_units_layer${layer}_k${features}_positive.json"
    python3 -m eval.evaluate_outputs \
        --artifact "${out_dir}/method_outputs.json" \
        --output "scoring/scores_time_units_layer${layer}_k${features}_positive_diagnostic.json" \
        --include-random-baseline
  done
done

# Keep scoring/scores.json on the validated core benchmark. The sweep outputs
# are saved separately and can be promoted after inspection.
bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json
