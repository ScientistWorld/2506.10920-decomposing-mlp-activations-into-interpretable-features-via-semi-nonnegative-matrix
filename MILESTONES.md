# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 13:49] - method_runs
- Ran the actual SNMF MLP decomposition on GPT-2 Small layer 0 end to end.
- Saved SNMF features, concept-detection outputs, and weekday intervention artifacts.

### [2026-06-07 14:06] - core_claim
- Reproduced the central SNMF claim at reduced GPT-2 scale: most discovered MLP features align with held-out concept inputs better than neutral inputs.
- Reproduced the shared weekday causal intervention from the compositionality analysis: the shared weekday neuron group raises all weekday-token logits at a magnitude comparable to the paper's Table 2 core effect.
- Documented the remaining secondary gap: exclusive weekday neuron probes promote target weekdays but do not suppress other weekdays in this reduced deterministic setup.

## Stop Justification
- Completed at milestone `core_claim`. The reusable environment is packaged and validated; higher milestones would require additional layers/models or a closer recreation of the paper's paid-LLM concept generation and judging pipeline.
