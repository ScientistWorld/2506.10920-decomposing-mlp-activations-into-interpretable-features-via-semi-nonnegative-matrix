#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python3 -m method.gpt2_snmf_repro "$@"
bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json
