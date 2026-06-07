# Evaluation

## Metrics

Concept detection measures whether a discovered feature responds more strongly to held-out examples of its assigned concept than to neutral held-out examples. For each sentence, compute the maximum cosine similarity between the feature and any token activation in that sentence. The score is the log-ratio between the average activating-sentence similarity and the average neutral-sentence similarity. Higher is better, and a positive value means the feature separates the assigned concept from neutral text.

Causal intervention measures whether neuron groups associated with weekday concepts change the next-token logits for weekday tokens. For exclusive weekday groups, the primary benefit metric is the mean logit increase for the matching weekday token; the constraint metric is the mean logit change for other weekday tokens, where lower is better because the group should be specific. For a shared weekday group, the metric is the mean logit increase across all weekday tokens. Intervention deltas are reported after normalizing the run's recorded activation amplitude to the fixed 2.0 activation-unit scoring scale.

## Baselines and Targets

The paper reports that more than 75% of discovered features have positive concept-detection scores. It also reports weekday interventions where exclusive groups increase their own weekday token and suppress alternatives, while a shared core group increases all weekday tokens.

This reproduction includes a random sparse feature baseline with the same feature count and sparsity pattern as the proposed features. It is used to check that positive concept detection is not an artifact of the sentence set or metric.

## Evaluation Protocol

Fit feature directions only on the training concept sentences. Assign feature concepts using the training tokens that most strongly activate each feature. Evaluate concept detection on held-out sentences. Evaluate causal weekday interventions on the fixed prompt `I think that` by comparing next-token logits before and after intervening on the selected MLP activation coordinates. The evaluator reads the intervention scale from the method artifact and reports logit deltas at the fixed scoring scale so runs with different probe amplitudes remain comparable. Evaluation code reads saved method artifacts and must not rerun the feature discovery algorithm.
