#!/bin/bash
# Visible train-side evaluator. Scores every method directory under
# checkpoints/ (each must hold submission.pt) on the visible validation inputs
# and writes scoring/scores_train.json. Takes no arguments.

set -e

cd /home/user

mkdir -p scoring
python3 -m eval.train.evaluate --checkpoints checkpoints --output scoring/scores_train.json
