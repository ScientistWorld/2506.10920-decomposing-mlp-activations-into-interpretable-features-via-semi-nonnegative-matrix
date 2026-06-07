# Experiment Overview

## concept_detection_positive_rate

This experiment tests whether automatically discovered feature directions correspond to coherent concepts on held-out text. A strong result means the discovered features respond more to examples of their assigned concept than to unrelated neutral examples, rather than merely fitting the training sentences.

Diagnostic score files may also include a `random_sparse` baseline generated with the same sparsity profile as the SNMF feature matrix. This baseline is included to check that a positive detection rate is not merely an artifact of sparse random directions, but it is not part of the default `scoring/scores.json` contract because the paper did not report this baseline.

The primary `scoring/scores.json` file reports the validated GPT-2 layer-0 setting. The layer-2 expansion supporting `core_claim_plus` is preserved in `scoring/scores_layer2.json` and `scoring/scores_layer2_diagnostic.json`.

The paper-aligned GPT-2 layer sweep is preserved in `scoring/scores_layer3.json`, `scoring/scores_layer6.json`, `scoring/scores_layer9.json`, and `scoring/scores_layer11.json`, with matched random sparse diagnostics in the corresponding `*_diagnostic.json` files. Layers 9 and 11 provide the strongest concept-detection evidence in this reproduction.

Focused weekday/time-unit runs, when present, are saved as `scoring/scores_time_units_*`. These are separate secondary-analysis artifacts and do not replace the primary benchmark unless explicitly promoted after inspection.

## weekday_exclusive_neuron_intervention

This experiment tests concept specificity under causal intervention. It asks whether groups associated with individual weekdays preferentially affect the matching weekday output rather than indiscriminately increasing all related weekday tokens.

The validated layer-0 benchmark does not reproduce the paper's suppression of non-target weekday alternatives. In the paper-aligned layer sweep, layers 9 and 11 show the correct qualitative sign pattern for this target, but with smaller normalized deltas than the paper's GPT-2 Large result.

The focused layer-9/layer-11 neuron-count sweep is preserved in `scoring/scores_layer9_n*.json` and `scoring/scores_layer11_n*.json`. It did not improve this target: layer 11 with 8 neurons kept the desired sign pattern but remained weak, while layer 9 generally suppressed target and non-target weekdays together.

The time-units larger-k sweep is preserved in `scoring/scores_time_units_layer*_k*.json`. It improved concept detection above random diagnostics, and layer 11 k=200 produced strong non-target suppression, but it also decreased the target token on average. Files ending in `_positive` use positive exclusive-neuron activation, matching the paper's Table 2 wording more directly than the signed contrastive probe. The positive probe increased own-token logits but also increased alternatives, so it is documented as a failed secondary attempt rather than promoted to the primary `scores.json`.

## weekday_core_neuron_intervention

This experiment tests whether a broader shared representation exists across related weekday concepts. A strong result means the shared group consistently increases weekday-token logits as a category-level effect.
