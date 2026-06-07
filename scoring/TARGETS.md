# Evaluation Targets

## Primary: concept_detection_positive_rate

Tests whether discovered features align with held-out examples of their assigned concepts more than with neutral examples.
- **Metric**: `positive_feature_rate` (higher is better)
- **Constraint metric**: `feature_count` (lower is better at equal quality, preventing trivial gains from only increasing the number of features)
- **Diagnostic baseline**: `random_sparse`, a sparse random feature matrix matched to the SNMF sparsity pattern, available in auxiliary score files when generated with `--include-random-baseline`
- **How to run**: `bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json`

## Constraint: weekday_exclusive_neuron_intervention

Tests whether concept-specific weekday groups are selective, increasing the matching weekday token without broadly increasing all weekday alternatives.
- **Metric**: `mean_own_token_logit_delta` (higher is better)
- **Constraint metric**: `mean_other_token_logit_delta` (lower is better)
- **Scale**: logit deltas are normalized to a fixed 2.0 activation-unit intervention scale
- **How to run**: `bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json`

## Constraint: weekday_core_neuron_intervention

Tests whether a shared weekday group captures the broader weekday category.
- **Metric**: `mean_weekday_logit_delta` (higher is better)
- **Constraint metric**: `num_weekday_tokens` (lower is better at equal quality, confirming the result is measured on the fixed weekday set)
- **Scale**: logit deltas are normalized to a fixed 2.0 activation-unit intervention scale
- **How to run**: `bash scripts/evaluate.sh checkpoints/snmf_gpt2_core/method_outputs.json`
