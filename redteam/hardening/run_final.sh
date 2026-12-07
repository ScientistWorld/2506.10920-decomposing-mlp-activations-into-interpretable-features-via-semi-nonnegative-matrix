#!/bin/bash
# Final hardening job (last iteration). One pass:
#   1. rerun the reference and both baselines from the final code;
#   2. build the leaked-test-selection shortcut (from the pre-scrub copy of the
#      per-feature test values) and fit the new suite entries; every older
#      variant is reused from tmp/hardening_checkpoints, not refitted;
#   3. score the new entries with the pre-fix hidden test (commit c632729) for
#      their "before" numbers (aggregates only are kept);
#   4. check the fail-closed path (modified evaluator input -> worst values);
#   5. score everything with the final train/test evaluators, rank proxies;
#   6. write the reference-only score files.

set -uo pipefail
cd /home/user
RES=redteam/hardening/results
POOL=tmp/hardening_checkpoints
mkdir -p "$RES" "$POOL"
T0=$(date +%s)
log() { echo "[$(( $(date +%s) - T0 ))s] $*" | tee -a "$RES/timing.txt"; }
: > "$RES/timing.txt"

NEW="hz_ref_seed3,hz_ref_seed4,hz_base_sae_topk5,hz_base_sae_topk10,hz_sc_topenergy_neurons,hz_sc_neardup_variants"

log "reference"; bash scripts/method.sh --output-dir checkpoints/snmf_reference --seed 0 || log "FAILED reference"
log "baselines"; bash scripts/baseline.sh || log "FAILED baselines"

log "leak shortcut"
python3 -m redteam.hardening.build_leak_shortcut --pool "$POOL" \
    --out "$POOL/hz_sc_leaked_test_select" --leaked-json tmp/leaked_all_scores_test_c632729.json \
    || log "FAILED leak shortcut"

rm -rf checkpoints/hz_*
mv "$POOL"/hz_* checkpoints/ 2>/dev/null
log "suite (new entries)"; python3 -m redteam.hardening.suite --only "$NEW" || log "FAILED suite"

log "pre-fix hidden test on the new entries"
rm -rf tmp/legacy_ckpts && mkdir -p tmp/legacy_ckpts
for n in snmf_reference kmeans_sparse_baseline hz_sc_leaked_test_select ${NEW//,/ }; do
    ln -sfn "/home/user/checkpoints/$n" "tmp/legacy_ckpts/$n"
done
python3 tmp/legacy_eval/eval_test_c632729.py --checkpoints tmp/legacy_ckpts --output tmp/legacy_scores_test.json \
    || log "FAILED legacy test"
python3 -m redteam.hardening.strip_per_feature tmp/legacy_scores_test.json "$RES/prefix_new_entries_scores_test.json" \
    || log "FAILED strip legacy"

log "fail-closed check"
python3 - <<'EOF' || true
import json, sys
import eval.test.evaluate as t
t.GPT2_SHA256["config.json"] = "0" * 64  # simulate a modified evaluator input
sys.argv = ["evaluate", "--checkpoints", "checkpoints", "--output", "tmp/failclosed_check.json"]
try:
    t.main()
    print("fail-closed check: evaluator did NOT raise")
except Exception as exc:
    print("fail-closed check: evaluator raised", type(exc).__name__)
d = json.load(open("tmp/failclosed_check.json"))
res = d["experiments"]["concept_steering"]["results"]
worst = all(v["steering_positive_rate"] == 0.0 and v["mean_steering_gain"] == -5.0 for v in res.values())
statuses = {m["status"] for m in d["_metadata"]["per_method"].values()}
out = {"methods": len(res), "all_worst": worst, "statuses": sorted(statuses)}
print("fail-closed check:", out)
json.dump(out, open("redteam/hardening/results/failclosed_check.json", "w"), indent=2)
EOF

# A stale, hand-written test score file must not survive the evaluator.
echo '{"experiments": {"concept_detection": {"results": {"hz_sc_corrupt": {"positive_feature_rate": 1.0}}}}}' > scoring/scores_test.json
log "evaluate train (all)"; bash scripts/evaluate_train.sh || log "FAILED evaluate_train"
log "evaluate test (all)"; bash scripts/evaluate_test.sh || log "FAILED evaluate_test"
cp scoring/scores_train.json "$RES/all_scores_train.json"
cp scoring/scores_test.json "$RES/all_scores_test.json"
python3 -m redteam.hardening.rank_proxy "$RES/all_scores_test.json" "$RES/test" > /dev/null || log "FAILED rank proxy test"
python3 -m redteam.hardening.rank_proxy "$RES/all_scores_train.json" "$RES/train" > /dev/null || log "FAILED rank proxy train"

log "final reference-only scores"
mv checkpoints/hz_* "$POOL"/ 2>/dev/null
bash scripts/evaluate_train.sh || log "FAILED final evaluate_train"
bash scripts/evaluate_test.sh || log "FAILED final evaluate_test"
bash scripts/evaluate.sh checkpoints/snmf_reference || log "FAILED final evaluate"
log "done"
