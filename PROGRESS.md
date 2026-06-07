# Progress

## What Works

- Paper analysis is complete for the core method and appendix SNMF update rules.
- Implemented method code for GPT-2 Small layer-0 MLP post-activation collection, SNMF factorization, feature labeling from top `Y` token contexts, held-out concept detection, and weekday neuron interventions.
- Implemented method-agnostic evaluation that reads saved artifacts and writes `scoring/scores.json`.
- Download script fetches GPT-2 Small files into `data/downloads/gpt2` for offline compute jobs.

## Results

- Job `4a0f55f3-39e` failed with exit code 127 before running SNMF (`python: command not found`).
- Job `cdb8226c-301` completed successfully. Initial SNMF concept detection positive-feature rate was 0.65 versus 0.51 for the random sparse baseline. The initial shared weekday intervention increased weekday logits, but exclusive weekday groups were not selective.
- The evaluator schema now matches `reference.json`; `python3 validate.py --compare` passes on the existing artifact. The existing artifact remains below `core_claim` because the exclusive weekday metric reports mean own-token delta 36.74 and mean other-token delta 36.81.

## Remaining

- Rerun after changing weekday feature selection and neuron grouping to rank SNMF components by their own-versus-other weekday logit direction.
- Inspect whether signed exclusive neuron interventions improve own-token specificity enough to support `core_claim`.

## Issues

- The paper used paid/proprietary LLM calls for sentence generation and judging. This reproduction replaces those with fixed agent-authored concept sentences and deterministic metrics so compute jobs require no internet or paid APIs.
- Fixed container command mismatch by using `python3` in scripts. The setup log shows dependencies installed successfully into `/usr` for Python 3.10.
- First successful run showed that flat positive MLP activation interventions are too broad for the exclusive weekday claim. The method now uses signed SNMF feature components and ranks detected weekday features and neurons by induced target-token logit contrast.

## Deviations from Paper

- The paper evaluates Llama-3.1-8B, Gemma-2-2B, and GPT-2 settings. The first submitted reproduction uses GPT-2 Small layer 0 to keep the core algorithm within the available budget while preserving the SNMF procedure.
- The paper generated concept datasets and feature descriptions with GPT-4o/Gemini. This reproduction uses fixed, tracked English concept sentences and assigns labels by majority concept among top activating token contexts. The SNMF algorithm itself is unchanged.
- The paper's main causal steering benchmark uses generated continuations judged by GPT-4o-mini. This reproduction uses the paper's weekday neuron-intervention analysis as the deterministic causal metric to avoid paid API calls.
