#!/bin/bash
# Hidden test evaluator. Scores every method directory under checkpoints/
# from its submission.pt alone, recomputing every metric with GPT-2 on inputs
# held only in eval/test/, and writes scoring/scores_test.json. Takes no
# arguments. Any existing scores_test.json is deleted first; a missing or
# invalid submission scores the worst value of every metric.

set -e

cd /home/user

mkdir -p scoring
python3 -m eval.test.evaluate --checkpoints checkpoints --output scoring/scores_test.json
