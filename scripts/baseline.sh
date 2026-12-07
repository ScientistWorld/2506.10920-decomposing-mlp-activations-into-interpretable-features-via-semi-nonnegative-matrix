#!/bin/bash
# Baselines, both with the same shape and per-feature sparsity budget as any
# submission ([3072, 100], at most 154 nonzero neurons per feature):
#   checkpoints/random_sparse_baseline  random neuron sets, Gaussian weights
#                                       (no use of the activations at all)
#   checkpoints/kmeans_sparse_baseline  k-means centroids of the training-token
#                                       activations, cut to the top-5% budget
#                                       (clustering, no factorization)
#
# Usage: bash scripts/baseline.sh

set -e

cd /home/user

python3 -m baseline.random_sparse --output-dir checkpoints/random_sparse_baseline --seed 0
python3 -m baseline.kmeans_sparse --output-dir checkpoints/kmeans_sparse_baseline --seed 0
