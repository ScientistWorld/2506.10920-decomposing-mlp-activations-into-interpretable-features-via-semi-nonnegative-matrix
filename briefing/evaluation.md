# Evaluation

## What is submitted

A submission is one file, `checkpoints/<name>/submission.pt`, holding a dict with key `general_Z`: a float tensor of shape `[3072, 100]`. Each column is one feature: a direction in the post-GELU MLP activation space of GPT-2 Small's layer 0 (the 3072 MLP neurons), with at most 154 nonzero entries (5% of the neurons) and at least one. Nothing else the method writes is read; every number is recomputed by the evaluator with GPT-2.

## How a feature is labelled

The evaluator, not the method, assigns each feature a concept. It fits nonnegative coefficients of all 100 (unit-normalized) features to every token activation of the fixed 200-sentence, 20-concept training corpus, takes each feature's 20 tokens with the largest coefficient, and labels the feature with the corpus concept most of those tokens come from. A feature with no positive coefficient on any training token is "unused". A feature with cosine >= 0.9 or support Jaccard >= 0.8 to an earlier column is a "duplicate". Unused features and duplicates count as failures in every per-feature metric.

## Metrics

**Concept detection** (weight 0.3). For each feature and held-out sentence, take the maximum cosine similarity between the feature and any token activation of the sentence. The feature's detection score is the log-ratio of its mean over held-out sentences of its own concept to its mean over held-out sentences of unrelated concepts (closely related concepts are excluded from each other's neutral set), clipped to [-3, 3].
- `above_random_detection_rate` (coefficient 1.0, primary): fraction of the 100 features whose score exceeds the chance level, the 95th percentile of the same score over 300 fixed random sparse directions (154 random neurons, Gaussian weights) labelled and scored the same way. Random directions score about 0.05.
- `mean_concept_detection_score` (0.5): mean score, failures counted as -3.
- `positive_feature_rate` (not scored, coefficient 0): fraction with a positive score. Reported for comparison with the paper's ">75%"; random sparse directions also reach about 0.8 here.

**Concept steering** (weight 0.5). Each feature (unit-normalized) is added to the layer-0 MLP activations at every position. Its strength is set by bisection so that the next-token KL divergence after the prompt `<BOS> I think that` is 0.5. The steering gain is the change in the mean per-token log-probability of held-out sentences of the feature's concept, continuing that prompt, minus the same change averaged over unrelated concepts' sentences (nats per token, clipped to [-5, 5]).
- `steering_positive_rate` (1.0): fraction of features with a positive gain.
- `mean_steering_gain` (0.5): mean gain, failures counted as -5.
- `neutral_text_logprob_change` (0.25): mean log-probability change of unrelated concepts' text under steering (a fluency proxy; higher, closer to zero, is better).

**Activation decomposition** (weight 0.2, constraint). `heldout_reconstruction_fve`: the fraction of the energy of all held-out token activations (concept sentences and an unrelated pool) explained by a nonnegative combination of the 100 unit-normalized features, fit by the evaluator. A submission explaining less than 0.25 fails as a whole.

## Failure

A missing, unreadable, oversized (over 16 MB) or malformed submission, the wrong shape, non-finite values, a column with more than 154 nonzeros or none, or held-out explained energy below 0.25 scores the worst value of every metric of every experiment. The evaluators fail closed: every directory under `checkpoints/` is first written with its worst values, and the file is rewritten as each one is scored, so a crash leaves worst values rather than a missing entry. The GPT-2 files and the training corpus are pinned by SHA-256; if they do not match, every submission scores its worst values.

## Slices

`bash scripts/evaluate_train.sh` scores every directory under `checkpoints/` on the visible validation sentences (`eval/train/validation_data.json`: 8 per concept, all used for steering) and writes `scoring/scores_train.json`. `bash scripts/evaluate.sh checkpoints/<name>` scores one directory on the same slice into `scoring/scores.json`. The hidden test applies the same procedure to held-out sentences that are never shipped (15 per concept, all used for detection and steering, plus 30 unrelated sentences for reconstruction) and writes `scoring/scores_test.json`, with aggregate numbers only (no per-feature values). Both slices use the same training corpus for labelling.

## Baselines

`bash scripts/baseline.sh` writes two baselines with the same shape and sparsity budget:
- `checkpoints/random_sparse_baseline`: random sparse directions. They fail the decomposition floor (0.02 explained energy).
- `checkpoints/kmeans_sparse_baseline`: k-means centroids of the training-token activations, each cut to its 154 largest neurons. They pass the floor (0.29). On the hidden test, 8% of features are above the detection chance level (reference 43%), and the mean steering gain is 0.05 nats per token (reference 0.37).
