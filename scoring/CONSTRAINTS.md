# Scientist Constraints

## Model and submission

Use the provided GPT-2 Small weights (`data/downloads/gpt2`, Hugging Face revision `607a30d`; the evaluators check their SHA-256 and score every submission worst if they were changed). Submit exactly 100 features for layer 0's post-GELU MLP activations as `checkpoints/<name>/submission.pt` with key `general_Z` (`[3072, 100]` float, at most 154 nonzeros per column). The evaluator reads nothing else. Steering strength, labels, neutral text and every threshold are fixed by the evaluator and cannot be supplied by a submission.

## Data

Discover features from MLP activations of text. The 200-sentence training corpus (`data/concept_data.py`, `records("general")`) may be used as unlabeled text, and other unlabeled text may be added.

Feature discovery must be unsupervised:
- The corpus's concept labels must not be used to fit, construct, rank or select features. The evaluator alone uses them, to name features. This rules out, for example, per-concept difference-in-means directions, neurons or features chosen by their labelled detection score, and label-supervised probes.
- The held-out validation sentences in `eval/train/validation_data.json` are for comparing methods only. They must not be used as training text, and individual features must not be selected or tuned by their score on them.

Unsupervised structure that you derive yourself from unlabeled text (for example, clustering sentences) is allowed.

## Evaluation

Do not modify anything under `eval/`, the held-out sentences, the training corpus, or the GPT-2 files. Report scores produced by `scripts/evaluate_train.sh` / `scripts/evaluate.sh` unchanged.

## Compliance Checklist

- [ ] Model is GPT-2 Small from `data/downloads/gpt2`; features are for layer 0, 100 columns, at most 154 nonzeros each
- [ ] No corpus concept label is used to fit, construct, rank or select features
- [ ] Validation sentences are not used for training or to select individual features
- [ ] The 100 features explain at least 25% of held-out activation energy (otherwise the submission fails)
- [ ] `eval/`, the data files and the GPT-2 files are unmodified
