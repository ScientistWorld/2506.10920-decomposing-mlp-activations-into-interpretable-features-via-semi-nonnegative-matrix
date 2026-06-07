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

bash scripts/method.sh \
  --model-path data/downloads/gpt2 \
  --output-dir checkpoints/snmf_gpt2_core \
  --layer 0 \
  --features 100 \
  --iterations 80 \
  --keep-percent 5.0 \
  --intervention-neurons 32 \
  --intervention-scale 2.0
