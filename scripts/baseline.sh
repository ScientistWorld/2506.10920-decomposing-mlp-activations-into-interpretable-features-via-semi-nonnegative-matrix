#!/bin/bash
# Random sparse feature baseline: same shape and per-feature sparsity budget as
# the method's features, random neuron sets, no factorization.
#
# Usage: bash scripts/baseline.sh [output-dir]

set -e

cd /home/user

out="${1:-checkpoints/random_sparse_baseline}"
python3 -m baseline.random_sparse --output-dir "$out" --seed 0
