#!/bin/bash
# Visible train-slice evaluator.
#
# Reads saved method artifact(s) and writes scoring/scores_train.json.
# With no argument, all checkpoints/**/method_outputs.json artifacts are scored.
# With one argument, that artifact file or directory is scored.

set -e

cd /home/user

mkdir -p scoring

artifacts="${1:-checkpoints}"

python3 -m eval.train.evaluate --artifacts "$artifacts" --output scoring/scores_train.json
