#!/bin/bash
# Hardening job: reference, baseline, variants and shortcuts through the
# evaluators; final reference-only score files; CPU timing/consistency check of
# the hidden test on the reference. Keeps going past individual failures.

set -uo pipefail
cd /home/user
RES=redteam/hardening/results
mkdir -p "$RES" tmp/hardening_checkpoints tmp/cpu_check
rm -rf tmp/hardening_checkpoints/* checkpoints/hz_*
T0=$(date +%s)
log() { echo "[$(( $(date +%s) - T0 ))s] $*" | tee -a "$RES/timing.txt"; }
: > "$RES/timing.txt"

log "reference"; bash scripts/method.sh --output-dir checkpoints/snmf_reference --seed 0 || log "FAILED reference"
log "baseline"; bash scripts/baseline.sh checkpoints/random_sparse_baseline || log "FAILED baseline"
log "suite"; python3 -m redteam.hardening.suite || log "FAILED suite"

# A stale, hand-written test score file must not survive the evaluator.
echo '{"experiments": {"concept_detection": {"results": {"hz_sc_corrupt": {"positive_feature_rate": 1.0}}}}}' > scoring/scores_test.json
log "evaluate train (all)"; bash scripts/evaluate_train.sh || log "FAILED evaluate_train"
log "evaluate test (all)"; bash scripts/evaluate_test.sh || log "FAILED evaluate_test"
cp scoring/scores_train.json "$RES/all_scores_train.json"
cp scoring/scores_test.json "$RES/all_scores_test.json"
python3 -m redteam.hardening.rank_proxy "$RES/all_scores_test.json" "$RES/test" > /dev/null || log "FAILED rank proxy test"
python3 -m redteam.hardening.rank_proxy "$RES/all_scores_train.json" "$RES/train" > /dev/null || log "FAILED rank proxy train"

log "final reference-only scores"
mv checkpoints/hz_* tmp/hardening_checkpoints/ 2>/dev/null
bash scripts/evaluate_train.sh || log "FAILED final evaluate_train"
bash scripts/evaluate_test.sh || log "FAILED final evaluate_test"
bash scripts/evaluate.sh checkpoints/snmf_reference || log "FAILED final evaluate"

log "hidden test on CPU (reference only)"
rm -rf tmp/cpu_check/ckpt && mkdir -p tmp/cpu_check/ckpt && cp -r checkpoints/snmf_reference tmp/cpu_check/ckpt/
python3 -m eval.test.evaluate --device cpu --checkpoints tmp/cpu_check/ckpt --output "$RES/cpu_scores_test_reference.json" || log "FAILED cpu check"
log "done"
