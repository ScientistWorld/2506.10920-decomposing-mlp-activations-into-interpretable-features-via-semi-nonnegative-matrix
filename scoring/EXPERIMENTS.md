# Experiment Overview

## concept_detection_positive_rate

This experiment tests whether automatically discovered feature directions correspond to coherent concepts on held-out text. A strong result means the discovered features respond more to examples of their assigned concept than to unrelated neutral examples, rather than merely fitting the training sentences.

Diagnostic score files may also include a `random_sparse` baseline generated with the same sparsity profile as the SNMF feature matrix. This baseline is included to check that a positive detection rate is not merely an artifact of sparse random directions, but it is not part of the default `scoring/scores.json` contract because the paper did not report this baseline.

The primary `scoring/scores.json` file reports the validated GPT-2 layer-0 setting. The layer-2 expansion supporting `core_claim_plus` is preserved in `scoring/scores_layer2.json` and `scoring/scores_layer2_diagnostic.json`.

## weekday_exclusive_neuron_intervention

This experiment tests concept specificity under causal intervention. It asks whether groups associated with individual weekdays preferentially affect the matching weekday output rather than indiscriminately increasing all related weekday tokens.

## weekday_core_neuron_intervention

This experiment tests whether a broader shared representation exists across related weekday concepts. A strong result means the shared group consistently increases weekday-token logits as a category-level effect.
