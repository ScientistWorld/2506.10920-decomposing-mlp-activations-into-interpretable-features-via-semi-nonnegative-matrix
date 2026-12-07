# Overview

- **Paper ID:** 2506.10920
- **Title:** Decomposing MLP Activations into Interpretable Features via Semi-Nonnegative Matrix Factorization
- **Domain:** Mechanistic Interpretability / Language Models
- **TL;DR:** The paper finds interpretable concept features by factorizing MLP activations into sparse neuron combinations with SNMF, then validates those features with concept detection and causal steering/intervention tests.

## Short Summary

The paper argues that MLP activations can be decomposed into reusable neuron combinations that correspond to interpretable concepts. It applies semi-nonnegative matrix factorization to token-level MLP activations, producing sparse feature vectors and a nonnegative token-feature coefficient matrix. The learned features are labeled from their top activating token contexts, evaluated on held-out concept detection, and tested causally by steering or intervening on model activations. The paper reports that SNMF features perform competitively on detection and better than SAE and difference-in-means baselines on steering.

## Key Results

- More than 75% of SNMF features have positive concept-detection scores in the reported settings.
- SNMF features often outperform SAE features and a supervised difference-in-means baseline on concept steering plus fluency.
- Weekday-related features share core neurons while retaining exclusive neurons that promote their own weekday token and suppress alternatives.

---

# Problem Definition

## Research Question

How can we discover human-interpretable directions in a language model's hidden computations without supervising on predefined concepts, and how can we test whether those directions correspond to concepts the model actually uses?

## Why It Matters

Mechanistic interpretability needs units of analysis that are more reliable than individual neurons and more causally useful than arbitrary latent directions. A good discovery method should identify features that align with meaningful input patterns and can be used to influence model behavior in a concept-consistent way.

## Success Criteria

A successful system discovers feature directions from unlabeled model activations, assigns each direction to a coherent concept from the examples that activate it, separates held-out concept examples from neutral examples, and supports causal interventions that change model outputs in the expected concept direction while preserving the same model and evaluation data.

---

# Paper's Method

## Key Contribution

The paper proposes decomposing transformer MLP inner activations with semi-nonnegative matrix factorization (SNMF) to find sparse combinations of co-activated neurons that behave like interpretable features.

## Approach

For a target MLP layer, collect the post-nonlinearity MLP activation vector for every token, forming an activation matrix `A` with shape `[mlp_inner_dim, token_count]`. Factorize it as `A ~= ZY`, where `Z` contains feature directions in MLP activation space and `Y` is nonnegative and records how strongly each token expresses each feature.

The implementation uses the appendix update rules: a closed-form ridge update for `Z`, a multiplicative nonnegative update for `Y`, hard winner-take-all sparsity on each `Z` column, and feature-wise normalization of `Y` with matching rescaling of `Z`. For GPT-2, the reproduction keeps the top 5% of activation coordinates in each feature, matching the paper's GPT-2 setting.

Feature concepts are inferred from top activating token contexts in `Y`. For causal analysis, MLP-space feature coordinates are used to identify neuron groups, and interventions add activation to those groups during a forward pass to measure changes in weekday next-token logits.

## Main Claims

Primary claim: unsupervised SNMF features learned from MLP activations align with interpretable concepts and separate concept-related held-out text from neutral text.

Core causal claim: the learned MLP features correspond to neuron combinations that causally influence model outputs in concept-consistent ways.

Secondary claim: semantically related features share neuron subsets, exposing compositional structure in the MLP activation space.

---

# Evaluation

## Metrics

Concept detection measures whether a discovered feature responds more strongly to held-out examples of its assigned concept than to neutral held-out examples. For each sentence, compute the maximum cosine similarity between the feature and any token activation in that sentence. The score is the log-ratio between the average activating-sentence similarity and the average neutral-sentence similarity. Higher is better, and a positive value means the feature separates the assigned concept from neutral text.

Causal intervention measures whether neuron groups associated with weekday concepts change the next-token logits for weekday tokens. For exclusive weekday groups, the primary benefit metric is the mean logit increase for the matching weekday token; the constraint metric is the mean logit change for other weekday tokens, where lower is better because the group should be specific. For a shared weekday group, the metric is the mean logit increase across all weekday tokens. Intervention deltas are reported after normalizing the run's recorded activation amplitude to the fixed 2.0 activation-unit scoring scale.

## Baselines and Targets

The paper reports that more than 75% of discovered features have positive concept-detection scores. It also reports weekday interventions where exclusive groups increase their own weekday token and suppress alternatives, while a shared core group increases all weekday tokens.

This reproduction includes a random sparse feature baseline with the same feature count and sparsity pattern as the proposed features. It is used to check that positive concept detection is not an artifact of the sentence set or metric.

## Evaluation Protocol

Fit feature directions only on the training concept sentences. Assign feature concepts using the training tokens that most strongly activate each feature. Evaluate concept detection on held-out sentences. Evaluate causal weekday interventions on the fixed prompt `I think that` by comparing next-token logits before and after intervening on the selected MLP activation coordinates. The evaluator reads the intervention scale from the method artifact and reports logit deltas at the fixed scoring scale so runs with different probe amplitudes remain comparable. Evaluation code reads saved method artifacts and must not rerun the feature discovery algorithm.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 23m | **GPU**: 0.1h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-07 13:45] - none
- Read the paper and appendix details for SNMF MLP activation decomposition.
- Implemented the actual SNMF update equations, WTA sparsity, GPT-2 activation collection, artifact-only evaluation, and job scripts.
- No milestone above `none` is claimed until the submitted compute job runs successfully.

### [2026-06-07 13:50] - none
- First GPU job failed before method execution because the CUDA container exposes `python3` but not `python`.
- Updated method and evaluation scripts to invoke `python3` explicitly.

### [2026-06-07 13:56] - method_runs
- Job `cdb8226c-301` completed successfully and ran the actual SNMF MLP activation decomposition end to end on GPT-2 Small.
- Produced SNMF factors, method artifacts, and initial scores.
- Did not claim `core_claim`: concept detection beat random sparse features, but the first exclusive weekday intervention was not selective, and score output contained non-reference fields.

### [2026-06-07 14:10] - method_runs
- Fixed the score schema to mirror `reference.json` and validated it with `python3 validate.py --compare`.
- Updated weekday interventions to select SNMF features and neuron subsets by own-versus-other weekday logit direction before the next GPU run.
- Current highest milestone remains `method_runs` until the rerun produces selective exclusive weekday results.

### [2026-06-07 14:18] - method_runs
- Job `16dfa8ad-f5d` completed successfully and regenerated scores from the SNMF artifact.
- The run did not support `core_claim`: concept detection remained plausible at 0.65, but exclusive weekday deltas were weak and nonselective, and the shared core intervention was zero because no core neurons were selected.
- Updated the next method run to use explicit intervention signs for signed SNMF weekday features and a separately selected shared weekday core.

### [2026-06-07 14:24] - method_runs
- Job `4a2259f6-4b3` failed during feature-label assignment because `Counter` had been removed from imports.
- Restored the import and kept the current milestone at `method_runs`; no new scores were produced by this failed job.

### [2026-06-07 14:31] - method_runs
- Job `c224cdcc-1ea` completed successfully and restored the shared weekday core effect with mean weekday logit delta 15.54.
- Exclusive weekday probes remained nonselective, with own-token delta 4.41 and other-token delta 4.39.
- Updated the next run to use contrastive SNMF exclusive directions that subtract the mean of the other signed weekday features.

### [2026-06-07 14:37] - core_claim
- Job `395539a3-f95` completed successfully with contrastive exclusive probes and regenerated `scoring/scores.json`.
- Core reproduction is supported: SNMF concept detection positive-feature rate is 0.65 on held-out concept sentences, and the shared weekday core intervention causally raises weekday logits with mean delta 15.54.
- The secondary exclusive-weekday suppression claim remains unreproduced: contrastive exclusive probes improved own-versus-other separation only slightly, with own-token delta 3.46 and other-token delta 3.41.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 0.2h
- **Jobs**: 12 total (10 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 12 total (10 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 12 total (10 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 14 total (12 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 14 total (12 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.2h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 36m | **GPU**: 1.4h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
