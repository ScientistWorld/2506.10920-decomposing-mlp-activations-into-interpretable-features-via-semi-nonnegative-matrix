# Evaluation Targets

All targets are computed by `bash scripts/evaluate_train.sh` (every directory under `checkpoints/`, visible validation sentences, writes `scoring/scores_train.json`) or `bash scripts/evaluate.sh checkpoints/<name>` (one directory, same slice, writes `scoring/scores.json`). The hidden test applies the same code to unseen sentences. Reference values below are `snmf_reference` (the paper's SNMF procedure, seed 0) on the hidden test; see `scoring/scores_test.json`. Across 5 seeds of the same procedure, `steering_positive_rate` ranges 0.59-0.71 (sd 0.05) and `above_random_detection_rate` 0.43-0.49 (sd 0.02); seed 0 has the highest steering rate of the five.

## Primary: concept_steering (weight 0.5)

Features steer the model toward their concept at a fixed KL-0.5 operating point.
- **Metrics**: `steering_positive_rate` (higher is better, coefficient 1.0; reference 0.71), `mean_steering_gain` (higher, 0.5; reference 0.373 nats/token)
- **Constraint metric**: `neutral_text_logprob_change` (higher is better, 0.25; reference -1.835): collateral damage to unrelated text
- **Baselines**: k-means centroids 0.64 / 0.045; a same-budget sparse autoencoder trained on the same activations 0.45-0.49 / -0.10 to 0.06; random sparse directions fail the decomposition floor

## Primary: concept_detection (weight 0.3)

Features respond to held-out text of their concept beyond what random sparse directions achieve.
- **Metrics**: `above_random_detection_rate` (higher is better, coefficient 1.0, primary; reference 0.43), `mean_concept_detection_score` (higher, 0.5; reference 0.579)
- **Reported, not scored**: `positive_feature_rate`, the paper's summary statistic (paper: >75%; reference 0.77; random sparse directions 0.84 on the hidden test)
- **Baselines**: random sparse directions score about 0.05 on the primary metric by construction; k-means centroids 0.08 / 0.157

## Constraint: activation_decomposition (weight 0.2)

The 100 features must jointly decompose the activations.
- **Metric**: `heldout_reconstruction_fve` (higher is better, coefficient 1.0; reference 0.339, k-means 0.295, random 0.017 → fails)
- **Hard floor**: below 0.25 the submission fails, with the worst value of every metric in every experiment

## Fixed by the evaluator

Model and layer, the 100-feature/154-nonzero format, the training corpus used for labelling, the labelling rule, the held-out sentences and neutral sets, the chance level (300 fixed random directions), the steering prompt and KL target, the duplicate rule, the clipping ranges, the decomposition floor, and the pinned GPT-2 weights (SHA-256).
