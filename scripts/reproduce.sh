#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/method.sh
python3 -m eval.evaluate_outputs \
  --artifact checkpoints/snmf_gpt2_core/method_outputs.json \
  --output scoring/scores_diagnostic.json \
  --include-random-baseline

bash scripts/method.sh \
  --model-path data/downloads/gpt2 \
  --output-dir checkpoints/snmf_gpt2_layer2 \
  --layer 2 \
  --features 100 \
  --iterations 80 \
  --keep-percent 5.0 \
  --intervention-neurons 32 \
  --intervention-scale 6.0

cp scoring/scores.json scoring/scores_layer2.json
python3 -m eval.evaluate_outputs \
  --artifact checkpoints/snmf_gpt2_layer2/method_outputs.json \
  --output scoring/scores_layer2_diagnostic.json \
  --include-random-baseline

# Keep the primary score file on the validated layer-0 core setting while
# preserving the layer-2 expansion in scoring/scores_layer2*.json.
bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json
