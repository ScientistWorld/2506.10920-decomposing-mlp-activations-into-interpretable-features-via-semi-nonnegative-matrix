# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-07 14:26] - core_claim_plus
- Existing artifacts reproduce the paper's actual SNMF procedure on GPT-2 Small MLP activations.
- Layer 0 supports the core claim through positive concept detection above a matched random sparse diagnostic baseline and a strong shared weekday core causal intervention.
- Layer 2 extends the core claim on an additional setting, with SNMF concept detection above the matched random sparse baseline and a positive shared weekday core intervention.
- The secondary exclusive-neuron suppression claim remains unreproduced; the next submitted job sweeps later GPT-2 layers to probe that gap.

### [2026-06-07 14:28] - core_claim_plus
- Continuation audit found no artifacts for the previously requested layer sweep, so no higher milestone can be claimed from it yet.
- Updated the next job to sweep GPT-2 Small layers 3, 6, 9, and 11, matching the paper's reported GPT-2 concept-detection layer set beyond the existing layer-0 core run.

### [2026-06-07 14:33] - core_claim_plus
- Job `fa1f21ef-61e` completed the paper-aligned GPT-2 layer sweep.
- Layer 9 reached 0.86 positive concept-detection rate versus 0.52 for the matched random sparse diagnostic baseline; layer 11 reached 0.81 versus 0.38.
- Layers 9 and 11 showed the desired sign pattern for exclusive weekday interventions (own-token increase, other-token decrease), but the normalized deltas were still small, so the secondary intervention claim remains a target for the next job.
