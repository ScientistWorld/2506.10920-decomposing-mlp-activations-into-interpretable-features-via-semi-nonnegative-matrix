#!/bin/bash
# Run the paper's method (SNMF of GPT-2 Small MLP activations) and score it on
# the visible validation slice.
#
# Usage: bash scripts/method.sh [--output-dir checkpoints/<name>] [--seed N] [...]
# Writes <output-dir>/submission.pt (default checkpoints/snmf_reference) and
# scoring/scores.json.

set -e

cd /home/user

output_dir="checkpoints/snmf_reference"
prev=""
for arg in "$@"; do
    if [ "$prev" = "--output-dir" ]; then output_dir="$arg"; fi
    case "$arg" in --output-dir=*) output_dir="${arg#--output-dir=}" ;; esac
    prev="$arg"
done

python3 -m method.run_snmf "$@"
bash scripts/evaluate.sh "$output_dir"
