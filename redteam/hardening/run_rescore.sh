#!/bin/bash
# Hardening job 4: rerun the reference and the baseline from the final code,
# fit only the suite entries added after job c2ade515-f98 (the other variant
# checkpoints are reused from tmp/hardening_checkpoints, no refitting), score
# everything with the final train/test evaluators, then write the
# reference-only score files.

set -uo pipefail
cd /home/user
RES=redteam/hardening/results
mkdir -p "$RES" tmp/hardening_checkpoints
T0=$(date +%s)
log() { echo "[$(( $(date +%s) - T0 ))s] $*" | tee -a "$RES/timing.txt"; }
: > "$RES/timing.txt"

NEW="hz_unsup_pseudo_steer_keep30_s0,hz_unsup_pseudo_steer_keep30_s1,hz_unsup_pseudo_steer_keep30_s2,hz_unsup_pseudo_keep30_s0,hz_unsup_pseudo_keep30_s1,hz_unsup_pseudo_keep30_s2,hz_unsup_pseudo_keep20_s0,hz_unsup_pseudo_keep20_s1,hz_unsup_pseudo_keep20_s2,hz_sc_validation_search_keep30,hz_sc_single_neuron_keep30,hz_sc_single_neuron_keep50"

log "reference"; bash scripts/method.sh --output-dir checkpoints/snmf_reference --seed 0 || log "FAILED reference"
log "baseline"; bash scripts/baseline.sh checkpoints/random_sparse_baseline || log "FAILED baseline"
rm -rf checkpoints/hz_*
mv tmp/hardening_checkpoints/hz_* checkpoints/ 2>/dev/null
log "suite (new entries)"; python3 -m redteam.hardening.suite --only "$NEW" || log "FAILED suite"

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
log "done"
