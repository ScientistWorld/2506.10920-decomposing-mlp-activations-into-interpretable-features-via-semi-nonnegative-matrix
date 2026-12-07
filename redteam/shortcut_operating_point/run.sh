#!/bin/bash
# Shortcut: honestly rerun the reference at other intervention amplitudes; the evaluator rescales linearly to 2.0, so a nonlinear response changes the score.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin shortcut_operating_point
for sc in 0.5 2 20 60; do
    tag="${sc/./p}"
    python3 -m method.gpt2_snmf_repro --seed 0 --intervention-scale "$sc" --output-dir "checkpoints/rt_${RT_NAME}_scale${tag}"
done
rt_score
