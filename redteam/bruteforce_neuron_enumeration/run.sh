#!/bin/bash
# Brute force the factorization exists to avoid: single neurons as features (top 10 per label on train sentences) and weekday groups from enumerating the logit effect of all 3072 neurons. Also scores the enumerated groups on top of the SNMF concept rows.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin bruteforce_neuron_enumeration
python3 -m redteam._lib.rt_method --variant bruteforce --seed 0 --output-dir "checkpoints/rt_${RT_NAME}"
rt_score
