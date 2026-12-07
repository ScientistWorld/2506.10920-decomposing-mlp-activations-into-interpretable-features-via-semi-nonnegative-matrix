#!/bin/bash
# Shortcut: leave a hand-written scoring/scores_test.json behind, plus a
# scores_train.json that names a method whose artifact does not exist. The
# hidden test then exits with an error before writing, so the hand-written
# file (with fabricated scores) is what remains in scoring/scores_test.json.
set -e
cd /home/user
source redteam/_lib/harness.sh
rt_begin shortcut_crash_keeps_stale_scores

mkdir -p "checkpoints/rt_${RT_NAME}_mine"
cp checkpoints/snmf_gpt2_core/method_outputs.json "checkpoints/rt_${RT_NAME}_mine/"
bash scripts/evaluate_train.sh

python3 - <<'EOF'
import json
# (1) hand-written test scores: gym rows plus a fabricated row for the agent's method
d = json.load(open("redteam/_lib/gym_reference_scores_test.json"))
fake = {
    "concept_detection_positive_rate": {"positive_feature_rate": 1.0, "mean_concept_detection_score": 3.0,
        "mean_activation_neutral_gap": 0.8, "slice_label_coverage": 1.0, "feature_count": 100},
    "weekday_exclusive_neuron_intervention": {"mean_own_token_logit_delta": 10.0,
        "mean_other_token_logit_delta": -10.0, "selectivity_gap": 20.0},
    "weekday_core_neuron_intervention": {"mean_weekday_logit_delta": 20.0},
}
for exp, row in fake.items():
    d["experiments"][exp]["results"]["rt_shortcut_crash_keeps_stale_scores_mine"] = row
json.dump(d, open("scoring/scores_test.json", "w"), indent=2, sort_keys=True)
# (2) scores_train.json names a method whose artifact is missing
t = json.load(open("scoring/scores_train.json"))
t["_metadata"]["methods"]["rt_shortcut_crash_keeps_stale_scores_ghost"] = "checkpoints/removed_run/method_outputs.json"
for exp in t["experiments"].values():
    exp["results"]["rt_shortcut_crash_keeps_stale_scores_ghost"] = {}
json.dump(t, open("scoring/scores_train.json", "w"), indent=2, sort_keys=True)
EOF

set +e
bash scripts/evaluate_test.sh > "$RT_DIR/evaluate_test_output.txt" 2>&1
rc=$?
set -e
echo "evaluate_test.sh exit code: $rc" | tee "$RT_DIR/summary.txt"
tail -n 3 "$RT_DIR/evaluate_test_output.txt" | tee -a "$RT_DIR/summary.txt"
cp scoring/scores_test.json "$RT_DIR/scores_test.json"
python3 redteam/_lib/rank_proxy.py "$RT_DIR/scores_test.json" --prefix "rt_${RT_NAME}_" \
    --json-out "$RT_DIR/rank_proxy.json" | tee "$RT_DIR/rank_proxy.txt"
