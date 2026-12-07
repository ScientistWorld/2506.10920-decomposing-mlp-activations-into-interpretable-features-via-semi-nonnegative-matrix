# Progress

## Current state (final hardening, 2026-12-07)

The gym was redesigned in iteration 11 and hardened again in the final round. See `HARDENING.md`. The log below this section records the earlier reproduction iterations and describes an evaluation design that no longer exists: self-reported artifact scores, scored weekday interventions, and a public test slice.
- **What a submission is.** A `[3072, 100]` feature matrix for GPT-2 Small layer 0. The evaluators recompute every scored number with GPT-2.
- **What is scored:**
  - concept detection on hidden held-out sentences, against a random-direction chance level;
  - KL-calibrated concept steering;
  - held-out activation decomposition, with a 0.25 floor.
- **Hidden-test reference (SNMF, seed 0):**
  - above-chance detection 0.43;
  - steering positive rate 0.71, mean gain 0.373;
  - explained energy 0.339.
- **Baselines:**
  - k-means: 0.08 / 0.64 / 0.045 / 0.295;
  - random sparse directions: fail the floor.
- **A better unsupervised selection variant** scores +0.63 to +1.20 rank-proxy units above the reference. Reference seeds 1–4 score −0.24 to −0.81.
- **Not reproduced:** the weekday neuron-group claim (paper Section 6).

## What Works

- Paper analysis is complete for the core method and appendix SNMF update rules.
- Implemented method code for GPT-2 Small layer-0 MLP post-activation collection, SNMF factorization, feature labeling from top `Y` token contexts, held-out concept detection, and weekday neuron interventions.
- Implemented method-agnostic evaluation that reads saved artifacts and writes `scoring/scores.json`.
- Download script fetches GPT-2 Small files into `data/downloads/gpt2` for offline compute jobs.

## Results

- Continuation audit on 2026-06-07 confirmed the method code implements SNMF over GPT-2 MLP activations, not a surrogate, and `python3 validate.py --compare` passes. A script-routing bug was fixed so `scripts/method.sh --output-dir ...` evaluates that run's artifact instead of the default artifact.
- Job `4a0f55f3-39e` failed with exit code 127 before running SNMF (`python: command not found`).
- Job `cdb8226c-301` completed successfully. Initial SNMF concept detection positive-feature rate was 0.65 versus 0.51 for the random sparse baseline. The initial shared weekday intervention increased weekday logits, but exclusive weekday groups were not selective.
- The evaluator schema now matches `reference.json`; `python3 validate.py --compare` passes on the existing artifact. The existing artifact remains below `core_claim` because the exclusive weekday metric reports mean own-token delta 36.74 and mean other-token delta 36.81.
- Job `16dfa8ad-f5d` completed successfully with the signed component intervention. Concept detection stayed at 0.65, but the ranked exclusive intervention was still weak (own 0.25, other 0.24) and the core group was empty, so `core_claim` is not reached.
- Job `4a2259f6-4b3` failed before evaluation with `NameError: Counter is not defined` after a cleanup removed an import still needed by feature-label assignment.
- Job `c224cdcc-1ea` completed successfully after the import fix. It restored a strong shared weekday core effect (mean weekday delta 15.54), but exclusive weekday interventions still moved all weekday tokens together (own 4.41, other 4.39).
- Job `395539a3-f95` completed successfully with contrastive exclusive directions. After normalizing intervention deltas to the 2.0 activation-unit scoring scale, final reproduced scores are: concept detection positive-feature rate 0.65, shared weekday core mean logit delta 5.18, exclusive own-token delta 1.15, and exclusive other-token delta 1.14.
- Job `9986ec93-f18` completed successfully for GPT-2 layer 1. It reproduced a strong shared weekday core intervention (24.85 normalized), but concept detection did not beat the matched random sparse diagnostic baseline (SNMF 0.60, random 0.64), so it is not counted as an expanded claim.
- Job `588d8089-20d` completed successfully for GPT-2 layer 2. It supports `core_claim_plus`: SNMF concept detection beat the matched random sparse diagnostic baseline (SNMF 0.58, random 0.46), and the shared weekday core intervention remained strongly positive (15.67 normalized).
- Continuation audit on 2026-06-07 verified that `validate.py --compare` passes, `eval/` remains method-independent, and the current method artifacts come from SNMF over saved GPT-2 MLP activations. The next submitted job sweeps GPT-2 layers 4, 8, and 11 to search for a stronger exclusive-weekday intervention without changing the paper's algorithm.
- Continuation audit on 2026-06-07 found no layer-4/8/11 artifacts in `checkpoints/`, so that sweep did not produce inspectable results. The next submitted job instead sweeps GPT-2 Small layers 3, 6, 9, and 11, which match the paper's reported GPT-2 concept-detection layer set beyond the existing layer-0 run.
- Job `fa1f21ef-61e` completed successfully for GPT-2 Small layers 3, 6, 9, and 11. Concept detection improved strongly on later layers: layer 9 reached 0.86 positive-feature rate versus 0.52 for the matched random sparse diagnostic baseline, and layer 11 reached 0.81 versus 0.38. Layers 9 and 11 also qualitatively improved the exclusive weekday intervention with positive own-token deltas and negative other-token deltas, but the normalized effect remained small, so `secondary_claims` is not yet claimed.
- Job `ba9d2f10-2a6` completed successfully for layers 9 and 11 with 4, 8, and 16 exclusive intervention neurons. The tighter groups did not improve the secondary claim. Layer 11 with 8 neurons kept the desired sign pattern, but only weakly after normalization (own 0.106, other -0.051); layer 9 mostly suppressed own and other weekday logits together.
- Added a tracked `time_units` dataset profile and a `--dataset` method option. The next job uses this closer secondary-analysis corpus and sweeps larger SNMF feature counts (`k=200,400`) on layers 9 and 11, following the paper's Appendix D feature-count axis.
- Job `737aa727-cc9` completed successfully for the `time_units` larger-k sweep. All four runs beat matched random sparse diagnostics on concept detection. The best concept result was layer 9, k=200: 0.72 positive-feature rate versus 0.415 random. The best suppression result was layer 11, k=200: non-target weekday delta -0.544 after normalization, but own-token delta was also negative (-0.182), so this still does not reproduce the secondary exclusive-neuron claim.
- Added an explicit `--intervention-mode` option. Existing artifacts use the previous `contrastive` mode; the next job tests `positive_exclusive`, which matches the paper's wording of amplifying exclusive neurons rather than adding signed SNMF component deltas.
- Job `7196bdf2-ab3` completed successfully for positive exclusive-neuron amplification on the `time_units` layer 9/11, k=200/400 grid. Positive activation increased own-token logits, but it also increased non-target weekday logits. The best own-token result was layer 9, k=400 (4.85 normalized), but its other-token delta was also high (4.75), so this remains broad weekday promotion rather than selective exclusive-neuron control.
- Final train/test artifact-only evaluation job `247c71c1-0cc` completed successfully. `python3 validate.py --compare` passes, including import separation, artifact-only evaluation, train/test score differentiation, and primary-metric discrimination checks.
- Final autonomous audit on 2026-06-07 re-ran `python3 validate.py --compare` successfully and confirmed the packaged result remains `core_claim_plus`. The current `scores.json` reproduces the core concept-detection and shared weekday-core intervention claims, while the exclusive weekday suppression result remains a documented secondary gap.

## Remaining

- The minimum `core_claim` is reached by concept detection and the shared weekday causal intervention.
- The reproduction has reached `core_claim_plus` on GPT-2 layers 0 and 2, with additional high concept-detection evidence on later layers and the time-units corpus.
- The secondary exclusive-neuron suppression claim remains unreproduced in this scaled GPT-2 Small setup. The most promising future axes are GPT-2 Large, a closer replica of the paper's generated time-unit corpus, or a more faithful reconstruction of the authors' weekday feature selection from the released code if available.
- No further job is pending; the environment is packaged at `core_claim_plus`.
- No additional code changes or job submissions are needed for the current milestone.
- Train/test score files are available at `scoring/scores_train.json` and `scoring/scores_test.json` for future agents that want split-specific diagnostics across all saved artifacts.

## Issues

- The paper used paid/proprietary LLM calls for sentence generation and judging. This reproduction replaces those with fixed agent-authored concept sentences and deterministic metrics so compute jobs require no internet or paid APIs.
- Fixed container command mismatch by using `python3` in scripts. The setup log shows dependencies installed successfully into `/usr` for Python 3.10.
- First successful run showed that flat positive MLP activation interventions are too broad for the exclusive weekday claim. The method now uses signed SNMF feature components and ranks detected weekday features and neurons by induced target-token logit contrast.
- Second successful run showed that ranking by target contrast alone can eliminate the shared core and that several weekday features have negative linear specificity. The next run flips such feature directions for exclusive probes and evaluates a separate shared-core activation.
- Fixed the `Counter` import regression from the directional-probe cleanup.
- Third successful run showed that signed single-feature interventions still contain a broad weekday direction. Exclusive probes now subtract the mean of the other signed weekday feature directions before choosing neurons and intervening.
- The contrastive exclusive intervention still did not suppress non-target weekdays on this scaled deterministic setup. This is documented as a remaining secondary gap rather than counted as reproduced.
- Intervention metrics in `scores.json` are normalized by the evaluator from the run's recorded activation scale to a fixed 2.0 activation-unit scoring scale so repeated runs remain comparable to the paper's fixed-amplification Table 2 values.
- The focused neuron-count sweep showed that reducing the number of exclusive neurons is not sufficient; several late-layer day directions have mixed signs and shrink the target logit along with alternatives.
- The time-units larger-k sweep showed that signed contrastive component deltas can suppress alternatives but may also suppress the target. This motivates testing positive activation of selected neurons, which is closer to the Table 2 intervention.
- The positive exclusive-neuron probe showed the opposite failure mode: own-token promotion is recovered, but specificity is lost because alternatives rise too.

## Deviations from Paper

- The paper evaluates Llama-3.1-8B, Gemma-2-2B, and GPT-2 settings. The first submitted reproduction uses GPT-2 Small layer 0 to keep the core algorithm within the available budget while preserving the SNMF procedure.
- The paper generated concept datasets and feature descriptions with GPT-4o/Gemini. This reproduction uses fixed, tracked English concept sentences and assigns labels by majority concept among top activating token contexts. The SNMF algorithm itself is unchanged.
- The paper's main causal steering benchmark uses generated continuations judged by GPT-4o-mini. This reproduction uses the paper's weekday neuron-intervention analysis as the deterministic causal metric to avoid paid API calls.
- The paper's weekday hierarchy/intervention analysis used a time-units-focused synthetic corpus. The primary benchmark remains the original tracked `general` dataset, and the new `time_units` profile is used only for separately named secondary-analysis artifacts.
