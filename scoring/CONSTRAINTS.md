# Scientist Constraints

## Model

Use the provided GPT-2 Small weights from `data/downloads/gpt2` for all scored experiments. The benchmark measures feature discovery and intervention quality inside a fixed model; switching to a larger or different language model would change the activation geometry and make scores incomparable.

## Data

Use only the fixed concept sentence splits in `data/concept_data.py` for the scored concept-detection experiment. Training sentences may be used for feature discovery and labeling. Evaluation sentences must not be used to fit feature directions or choose feature labels.

## Evaluation

Use the fixed prompt `I think that` and the seven weekday tokens defined by the evaluator for intervention scores. Do not add extra weekday prompts, average over new labels, or change the token set when reporting the benchmark metrics.

## Resource Scale

Report scores for 100 discovered features at GPT-2 layer 0 unless explicitly adding a separate, clearly named experiment. Increasing feature count, layer count, training data, or model size can be useful analysis, but it must not replace the benchmark result.

## Compliance Checklist

- [ ] Model is GPT-2 Small from `data/downloads/gpt2`
- [ ] Feature discovery uses only training sentences from `data/concept_data.py`
- [ ] Held-out evaluation sentences are not used for fitting or feature labeling
- [ ] Intervention prompt is exactly `I think that`
- [ ] Weekday intervention metrics use the fixed seven weekday tokens
- [ ] Benchmark result reports 100 features at layer 0
