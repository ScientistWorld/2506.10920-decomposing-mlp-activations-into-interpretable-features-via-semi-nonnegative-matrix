# Train/Test Evaluation Design Notes

## Checks

- Confirmed `scripts/evaluate_train.sh` invokes `eval.train.evaluate` and writes `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` invokes `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Confirmed both split evaluators enumerate `checkpoints/**/method_outputs.json` artifacts instead of using a hardcoded method name.
- Confirmed `eval/train/` and `eval/test/` do not cross-import each other.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stub exists.
- Confirmed split evaluation is artifact-based and does not import or execute `method/`.

## Changes

- Replaced trusted `row["positive"]` use with positivity recomputed from numeric `concept_detection_score`, reducing an easy artifact-field shortcut.
- Added concept-detection triangulation metrics: `mean_concept_detection_score`, `mean_activation_neutral_gap`, and `slice_label_coverage`.
- Added weekday exclusive-intervention triangulation metrics: `selectivity_gap` and `source_day_coverage`.
- Added weekday core-intervention coverage metric: `core_day_coverage`.
- Added required `description` fields to every nonzero metric in `scoring/reference.json`, including pre-existing metrics.

## Runtime Concerns For Next Iteration

- The split still scores saved `method_outputs.json` artifacts. That keeps test lightweight and method-agnostic, but it also means the evaluator trusts artifact-level numeric fields. A stronger future design would score from lower-level saved activations/prompts if those artifacts become available.
- `feature_count` and `num_weekday_tokens` are mostly guardrail metrics. They should not dominate ranking, but they help catch silent changes to feature enumeration or target-token scope.
- The held-out test slice probes unseen concept labels and weekdays from the same generated artifact. If the next runner sees saturation on both train and test, consider adding a harder held-out prompt/domain artifact rather than only more IID rows.
