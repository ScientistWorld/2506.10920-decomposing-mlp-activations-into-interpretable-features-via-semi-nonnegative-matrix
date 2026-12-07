#!/bin/bash
# Reproduce the reference end to end: the paper's method, the random sparse
# baseline, and both evaluation slices.
#
# Assumes data and models were fetched by scripts/download.sh and the working
# directory is /home/user (inside the container).

set -e

cd /home/user

bash scripts/method.sh --output-dir checkpoints/snmf_reference --seed 0
bash scripts/baseline.sh checkpoints/random_sparse_baseline
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh checkpoints/snmf_reference
