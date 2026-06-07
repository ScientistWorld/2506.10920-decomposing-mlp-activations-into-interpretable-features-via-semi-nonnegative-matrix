# Experiment Overview

## concept_detection_positive_rate

This experiment tests whether automatically discovered feature directions correspond to coherent concepts on held-out text. A strong result means the discovered features respond more to examples of their assigned concept than to unrelated neutral examples, rather than merely fitting the training sentences.

Diagnostic score files may also include a `random_sparse` baseline generated with the same feature count and sparsity profile as the submitted artifact. This baseline checks that a positive detection rate is not merely an artifact of sparse random directions. It is not part of the default `scoring/scores.json` contract because it was not reported by the paper.

## weekday_exclusive_neuron_intervention

This experiment tests concept specificity under causal intervention. It asks whether groups associated with individual weekdays preferentially affect the matching weekday output rather than indiscriminately increasing all related weekday tokens.

The benchmark rewards increasing the matching weekday token and penalizes increasing non-matching weekday alternatives. This prevents a submission from scoring well by broadly boosting all weekday tokens.

## weekday_core_neuron_intervention

This experiment tests whether a broader shared representation exists across related weekday concepts. A strong result means the shared group consistently increases weekday-token logits as a category-level effect.
