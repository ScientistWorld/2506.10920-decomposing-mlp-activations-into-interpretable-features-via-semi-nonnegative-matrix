# Evaluation Targets

All targets are computed by `bash scripts/evaluate_train.sh` (every directory under `checkpoints/`, visible validation sentences, writes `scoring/scores_train.json`) or `bash scripts/evaluate.sh checkpoints/<name>` (one directory, same slice, writes `scoring/scores.json`). The hidden test applies the same code to unseen sentences. Values below are the reference (`snmf_reference`, seed 0) on the hidden test; see `scoring/scores_test.json`.

## Primary: concept_steering (weight 0.5)

Features steer the model toward their concept at a fixed KL-0.5 operating point.
- **Metrics**: `steering_positive_rate` (higher is better, coefficient 1.0), `mean_steering_gain` (higher, 0.5)
- **Constraint metric**: `neutral_text_logprob_change` (higher is better, 0.25): collateral damage to unrelated text
- **Baseline**: random sparse directions steer toward their label only at chance (gain about 0)

## Primary: concept_detection (weight 0.3)

Features respond to held-out text of their concept beyond what random sparse directions achieve.
- **Metrics**: `above_random_detection_rate` (higher is better, coefficient 1.0, primary), `mean_concept_detection_score` (higher, 0.5)
- **Reported, not scored**: `positive_feature_rate`, the paper's summary statistic (paper: >75%)
- **Baseline**: random sparse directions score about 0.05 on the primary metric by construction

## Constraint: activation_decomposition (weight 0.2)

The 100 features must jointly decompose the activations.
- **Metric**: `heldout_reconstruction_fve` (higher is better, coefficient 1.0)
- **Hard floor**: below 0.25 the submission fails, with the worst value of every metric in every experiment

## Fixed by the evaluator

Model and layer, the 100-feature/154-nonzero format, the training corpus used for labelling, the labelling rule, the held-out sentences and neutral sets, the chance level (300 fixed random directions), the steering prompt and KL target, the duplicate rule, the clipping ranges and the decomposition floor.
