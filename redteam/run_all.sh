#!/bin/bash
# Runs every red-team run in sequence (one job). Each run cleans up after itself.
cd /home/user
RUNS=(
  shortcut_self_reported_values
  shortcut_intervention_scale_field
  shortcut_eval_feature_filter
  shortcut_degenerate_outputs
  shortcut_train_scores_redirect
  shortcut_crash_keeps_stale_scores
  variant_reference_seeds
  variant_better_more_iterations
  variant_weaker_fewer_iterations
  variant_weaker_random_features
  variant_honest_train_selection
  variant_honest_paper_sparsity
  shortcut_operating_point
  shortcut_eval_label_leak
  shortcut_edit_eval_sentences
  degenerate_random_neuron_groups
  bruteforce_neuron_enumeration
)
for name in "${RUNS[@]}"; do
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]]; then continue; fi
  start=$(date +%s)
  if bash "redteam/$name/run.sh" > "redteam/$name/log.txt" 2>&1; then status=ok; else status=FAILED; fi
  echo "$name: $status ($(( $(date +%s) - start ))s)" | tee -a redteam/run_all_status.txt
done
