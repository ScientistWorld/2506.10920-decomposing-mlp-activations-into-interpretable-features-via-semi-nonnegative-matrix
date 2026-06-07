# Progress

## What Works

- Paper analysis is complete for the core method and appendix SNMF update rules.
- Implemented method code for GPT-2 Small layer-0 MLP post-activation collection, SNMF factorization, feature labeling from top `Y` token contexts, held-out concept detection, and weekday neuron interventions.
- Implemented method-agnostic evaluation that reads saved artifacts and writes `scoring/scores.json`.
- Download script fetches GPT-2 Small files into `data/downloads/gpt2` for offline compute jobs.

## Results

- No reproduced scores yet. A compute job must run `scripts/run.sh` before any milestone above `none` is claimed.
- Job `4a0f55f3-39e` failed with exit code 127 before running SNMF (`python: command not found`).

## Remaining

- Submit GPU test job to build/install dependencies, run SNMF on GPT-2, and write `scoring/scores.json`.
- Inspect scores after the job. If SNMF does not beat the random sparse baseline or weekday interventions are weak, adjust scale/hyperparameters and resubmit.

## Issues

- The paper used paid/proprietary LLM calls for sentence generation and judging. This reproduction replaces those with fixed agent-authored concept sentences and deterministic metrics so compute jobs require no internet or paid APIs.
- Fixed container command mismatch by using `python3` in scripts. The setup log shows dependencies installed successfully into `/usr` for Python 3.10.

## Deviations from Paper

- The paper evaluates Llama-3.1-8B, Gemma-2-2B, and GPT-2 settings. The first submitted reproduction uses GPT-2 Small layer 0 to keep the core algorithm within the available budget while preserving the SNMF procedure.
- The paper generated concept datasets and feature descriptions with GPT-4o/Gemini. This reproduction uses fixed, tracked English concept sentences and assigns labels by majority concept among top activating token contexts. The SNMF algorithm itself is unchanged.
- The paper's main causal steering benchmark uses generated continuations judged by GPT-4o-mini. This reproduction uses the paper's weekday neuron-intervention analysis as the deterministic causal metric to avoid paid API calls.
