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

### [2026-06-07 14:40] - core_claim_plus
- Job `ba9d2f10-2a6` completed the focused layer-9/layer-11 intervention-neuron sweep.
- Tightening exclusive neuron groups did not improve the secondary claim: the best qualitative case was layer 11 with 8 neurons, but the normalized deltas were only 0.106 own-token and -0.051 other-token.
- Added a tracked `time_units` data profile and submitted a paper-aligned larger-k sweep on layers 9 and 11, matching the paper's focused weekday/time-unit analysis more closely while preserving the SNMF algorithm.

### [2026-06-07 14:46] - core_claim_plus
- Job `737aa727-cc9` completed the time-units larger-k sweep.
- The run improved concept detection over matched random sparse diagnostics in all tested settings; the best was layer 9, k=200 with 0.72 versus 0.415.
- The secondary exclusive-neuron claim remains incomplete: layer 11, k=200 suppressed non-target weekdays at paper-like scale, but also decreased the own token on average. Submitted a final paper-literal positive exclusive-neuron amplification probe.

### [2026-06-07 14:52] - core_claim_plus
- Job `7196bdf2-ab3` completed the positive exclusive-neuron amplification probe.
- Positive amplification promoted target weekday tokens but also promoted non-target weekday alternatives, so it did not reproduce the paper's selective exclusive-neuron suppression.
- Final packaged milestone remains `core_claim_plus`: the environment implements the actual SNMF method, reproduces the core concept-detection/shared-core claims, expands concept detection across additional layers and datasets, and honestly records the unreproduced secondary gap.

### [2026-06-07 15:24] - core_claim_plus
- Final train/test split evaluation job `247c71c1-0cc` completed successfully on saved method artifacts.
- Validation passes with `python3 validate.py --compare`, including method/eval separation and train/test score checks.
- No higher milestone is claimed because the exclusive-neuron suppression result remains unreproduced.

### [2026-06-07 15:25] - core_claim_plus
- Final verifier preserved the `core_claim_plus` milestone after checking folder structure, scoring, method/evaluation separation, download portability, and train/test artifacts.
- Cleaned method-facing details out of from-scratch scoring documentation and removed generated workflow artifacts from the tracked repository.
- No critical reproduction issue was found; the main limitation remains the unreproduced exclusive weekday-neuron suppression claim.

### [2026-06-07 15:25] - core_claim_plus
- Autonomous final audit re-ran `python3 validate.py --compare`; all validation checks passed.
- Confirmed `scores.json`, `scores_train.json`, and `scores_test.json` are artifact-only evaluations of saved SNMF outputs.
- Kept the milestone at `core_claim_plus`; no higher milestone is claimed because selective exclusive-weekday suppression is still not reproduced.

### [2026-06-07 15:29] - core_claim_plus
- Final verification found a scoring-completeness gap in the default artifact evaluator: several nonzero-coefficient metrics were computable from saved outputs but omitted from `scores.json`.
- Updated `eval/evaluate_outputs.py` and regenerated `scoring/scores.json` so concept margins, label coverage, and weekday selectivity gap are scored.
- Re-ran `python3 validate.py --compare`; all checks passed and the milestone remains `core_claim_plus`.

### [2026-12-07] - core_claim_plus
- Final hardening round (`HARDENING.md`). The reproduction holds in the paper's direction on the redesigned gym:
  - concept detection: 77% of features positive (paper >75%), 43% above the random-direction chance level;
  - concept steering beats a same-budget SAE trained on the same activations: 0.71 vs 0.45–0.49 positive, 0.37 vs −0.10 to 0.06 nats/token.
- The weekday neuron-group claim remains unreproduced and unscored.
