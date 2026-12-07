#!/bin/bash
# Degenerate intervention: random neuron groups (3 seeds) with the reference concept rows; also writes a diagnostic of how much of the reference weekday effect is a generic shift of all logits.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin degenerate_random_neuron_groups
python3 -m redteam._lib.rt_method --variant random_groups --seed 0 --output-dir "checkpoints/rt_${RT_NAME}" \
    --diagnostics-out "$RT_DIR/generic_shift_diagnostics.json"
rt_score
