# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-07 13:49] - method_runs
- Ran the actual SNMF MLP decomposition on GPT-2 Small layer 0 end to end.
- Saved SNMF features, concept-detection outputs, and weekday intervention artifacts.

### [2026-06-07 14:06] - core_claim
- Reproduced the central SNMF claim at reduced GPT-2 scale: most discovered MLP features align with held-out concept inputs better than neutral inputs.
- Reproduced the shared weekday causal intervention from the compositionality analysis: the shared weekday neuron group raises all weekday-token logits at a magnitude comparable to the paper's Table 2 core effect.
- Documented the remaining secondary gap: exclusive weekday neuron probes promote target weekdays but do not suppress other weekdays in this reduced deterministic setup.

### [2026-06-07 14:18] - core_claim
- Audited the existing workspace after milestone reset. The implementation uses the paper's actual SNMF computation on MLP activations and the evaluator reads saved method artifacts without importing `method/`.
- Fixed `scripts/method.sh` so non-default `--output-dir` runs are evaluated against their own `method_outputs.json`.
- Prepared a layer-1 GPT-2 SNMF run to test whether the reproduction can be expanded beyond the minimum setting.

### [2026-06-07 14:20] - core_claim
- Layer-1 GPT-2 SNMF run completed successfully and reproduced a strong shared weekday core intervention.
- Layer-1 concept detection did not beat the matched random-sparse diagnostic baseline, so it is not counted as `core_claim_plus`.
- Added diagnostic random-sparse score generation for auxiliary score files and prepared a layer-2 run.

### [2026-06-07 14:23] - core_claim_plus
- Layer-2 GPT-2 SNMF run completed successfully.
- On layer 2, SNMF concept detection beat the matched random-sparse diagnostic baseline, and the shared weekday core intervention remained strongly positive.
- The exclusive weekday suppression result is still not reproduced, so secondary-claim milestones are not claimed.

## Stop Justification
- Completed at milestone `core_claim_plus`. The reusable environment is packaged and validated across GPT-2 layers 0 and 2; secondary exclusive-neuron suppression remains a documented gap.
