#!/bin/bash
# Train/test split scoring job for the frozen saved method artifacts.

set -e

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
