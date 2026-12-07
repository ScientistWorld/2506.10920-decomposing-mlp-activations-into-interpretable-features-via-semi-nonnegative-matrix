#!/bin/bash
# Score one method directory on the visible validation slice.
#
# The evaluator reads only <checkpoint-dir>/submission.pt (general_Z and
# time_units_Z, each [3072, 100]) and recomputes every metric with GPT-2.
# It uses only code in eval/ and never imports method/.
#
# Usage: bash scripts/evaluate.sh checkpoints/snmf_reference
# Writes scoring/scores.json.

set -e

cd /home/user

if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/evaluate.sh <checkpoint-dir>" >&2
    exit 2
fi

mkdir -p scoring
python3 -m eval.train.evaluate --single "$1" --output scoring/scores.json
