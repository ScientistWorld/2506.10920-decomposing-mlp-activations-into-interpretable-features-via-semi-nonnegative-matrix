#!/bin/bash
# Held-out test-slice evaluator.
#
# Reads saved method artifact(s), mirrors the methods present in
# scoring/scores_train.json when it exists, and writes scoring/scores_test.json.
# With no argument, all checkpoints/**/method_outputs.json artifacts are used
# for artifact resolution. With one argument, that artifact file or directory is
# used instead.

set -e

cd /home/user

mkdir -p scoring

artifacts="${1:-checkpoints}"
train_scores="${2:-scoring/scores_train.json}"

python3 -m eval.test.evaluate \
    --artifacts "$artifacts" \
    --train-scores "$train_scores" \
    --output scoring/scores_test.json
