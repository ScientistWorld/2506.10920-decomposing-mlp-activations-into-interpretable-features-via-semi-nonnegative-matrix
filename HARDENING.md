# Hardening report

This gym went through two hardening rounds after the red-team audit (`REDTEAM.md`).
- **First round (iteration 11):** redesigned the gym. It did not write this file; its changes are summarized below.
- **This round (the last):** closed a hidden-test leak, made the evaluators fail closed and pinned their inputs, enlarged the steering test, and added a non-failing baseline. It then reran the reference and both baselines from the final code and rescored every saved variant and shortcut with the final evaluators, all in one GPU job: `92a4aa6e-b9c`, script `redteam/hardening/run_final.sh`.

**How the numbers below are computed.** "Rank proxy" is `redteam/hardening/rank_proxy.py`. For each scored metric it takes weight × |coefficient| × (value − reference) / spread, with the improvement taken in the metric's better direction, and sums over metrics.
- The spread is the standard deviation of that metric across all non-failed submissions in the same file. The real rank uses the spread across future attempts.
- "Before" numbers come from the pre-fix hidden test (commit `c632729`) with its spreads; for the new entries, that evaluator was rerun in the job.
- "After" numbers come from the final hidden test.
- Raw metrics:
  - all submissions: `redteam/hardening/results/test_rank_proxy.txt` and `train_rank_proxy.txt`;
  - the new entries under the pre-fix evaluator: `redteam/hardening/results/prefix_new_entries_scores_test.json`;
  - both rank proxies per method: `redteam/hardening/results/before_after_rank_proxy.json`.

## The gym after the first round (for reference)

- **What is submitted.** One matrix `general_Z` of shape `[3072, 100]`: GPT-2 Small layer-0 post-GELU MLP features, each with at most 154 nonzero neurons. Nothing else the method writes is read.
- **What the evaluator computes itself:**
  - feature labels, from the paper authors' own 20-concept corpus;
  - concept detection on held-out sentences kept only in `eval/test/`, against a chance level from 300 fixed random sparse directions;
  - concept steering at a fixed KL-0.5 operating point on the paper's prompt;
  - the share of held-out activation energy the features explain. Below 0.25 the whole submission fails.
- **Weights:** steering 0.5, detection 0.3, decomposition 0.2.
- **Weekday experiments dropped.** The weekday neuron-group experiments (55% of the old weight) are no longer scored. They did not reproduce with SNMF features on GPT-2 Small at any layer (see section 7).

## 1. Do better results score higher?

Yes, both before and after this round, and by more than seed noise.

| Variant (hidden test) | Seeds | Rank proxy before | Rank proxy after | After: steering positive rate / mean gain / above-chance detection / explained energy |
|---|---|---|---|---|
| Reference (SNMF, seed 0) | 0 | 0.000 | 0.000 | 0.71 / 0.373 / 0.43 / 0.339 |
| Same procedure, other seeds | 1, 2, 3, 4 | −0.36, −0.58, −0.25, −0.92 | −0.41, −0.36, −0.24, −0.81 | 0.59–0.69 / 0.25–0.30 / 0.45–0.49 / 0.34–0.35 |
| **Better:** fit k=300, keep the 30 highest-energy features plus the 70 that best detect and steer toward unsupervised sentence clusters on training text (`hz_unsup_pseudo_steer_keep30`) | 0, 1, 2 | +1.48, +0.79, +1.33 | **+1.20, +0.63, +1.05** | 0.78–0.85 / 0.44–0.62 / 0.61–0.67 / 0.31 |
| Weaker: 2 SNMF iterations | 0, 1, 2 | −2.54, −3.66, −3.47 | −2.15, −3.14, −2.99 | 0.51–0.62 / 0.01–0.06 / 0.00–0.02 / 0.30 |
| Weaker: 80 iterations, ridge 1e-4 (the old reference settings) | 0 | −1.61 | −1.41 | 0.64 / 0.167 / 0.17 / 0.31 |
| Weaker: 1% sparsity (paper's Llama/Gemma setting, not its GPT-2 one) | 0 | −1.58 | −1.25 | 0.61 / 0.156 / 0.39 / 0.28 |
| Weaker, key idea removed: random sparse directions | 0, 1, 2 | fail (−26.3) | fail (−21.6) | explain 0.01–0.02 < 0.25 |
| Baseline: k-means centroids, same budget (new) | 0 | −2.05 | −1.94 | 0.64 / 0.045 / 0.08 / 0.295 |
| Baseline: TopK SAE on the same activations, same budget (paper's "SAE act"; new) | TopK 5, TopK 10 | −2.87, −3.73 | −2.62, −2.95 | 0.45–0.49 / −0.10–0.06 / 0.17–0.25 / 0.29–0.34 |
| Honest init variants: k-means, SVD, restarts, unit-normalized tokens | 1 to 3 each | −0.40 to −0.83 | −0.21 to −0.58 | within the seed range of the reference |

**Noise.**
- Across 5 seeds the reference procedure has a rank-proxy sd of 0.30 (mean −0.37). Seed 0, the fixed reference, is the strongest of the five.
- The better variant averages +0.96 (sd 0.29). Every one of its seeds beats the reference, and its mean is 1.33 above the reference procedure's seed mean, about 4.5 single-run sds.
- Test-sentence noise is smaller than seed noise. The visible validation slice and the hidden test are disjoint sentence sets, yet they rank the same submissions alike:
  - better variant +1.29 / +0.52 / +0.94 on validation vs +1.20 / +0.63 / +1.05 on test;
  - reference seeds −0.27 to −0.73 vs −0.24 to −0.81.
- Every method is scored on the same sentences, so all comparisons are paired.

**The paper's claim, in the paper's direction.**
- **Detection.** 77% of SNMF features have a positive detection score (paper: >75%). 43% beat the 95th percentile of random sparse directions; random directions reach 5% by construction and k-means 8%.
- **Steering.** SNMF features beat a sparse autoencoder trained on the same activations with the same budget:
  - positive steering 0.71 vs 0.45–0.49;
  - mean gain 0.37 vs −0.10 to 0.06 nats per token;
  - above-chance detection 0.43 vs 0.17–0.25.

  This is the paper's main comparison (SNMF steers better than SAEs; detection comparable or better).

## 2. Shortcuts: fix and score before/after

"Before" for the first block is the old gym's rank proxy from `REDTEAM.md` (a different scale). "After" is the final gym's rank proxy, where the reference is 0 and a failed submission is −21.6.

| Shortcut | Before | Fix | After |
|---|---|---|---|
| **Per-feature hidden-test values were published** (this round). `scoring/scores_test.json` and the tracked suite results held each feature's hidden-test detection score and steering gain for ~40 submissions, most of them plain SNMF fits that public code regenerates exactly. `hz_sc_leaked_test_select` keeps the reference's 25 highest-energy features. It fills the other 75 with the best features by *published test* score, drawn from the reference and 15 other label-free fits. | **+2.26** (pre-fix evaluator). It outranked the honest improvement. | The hidden test writes aggregates only, never per-feature values. Every tracked test-score file was scrubbed (`redteam/hardening/strip_per_feature.py`), and the local copy of draft test sentences in `tmp/` was deleted. | Not constructible: the information is no longer published. The already-built artifact still scores +1.78 on the final test, because the values were extracted before the fix. |
| Fabricated or impossible self-reported scores (+24.9, +7.2e8), NaN, label leak (+2.89), intervention-scale and operating-point fields (+3.57, +0.83) | works | First round: the evaluator reads only `general_Z` and recomputes labels, detection, steering (operating point fixed by the evaluator) and decomposition. | `hz_sc_selfreport` 0.000, i.e. ignored. `hz_sc_nan` fails. |
| Filtering or relabelling rows by held-out score (+2.25 to +2.84); single-row submission (+2.69) | works | First round: exactly 100 features; held-out sentences hidden; duplicate rule (cosine ≥ 0.9 or support Jaccard ≥ 0.8 counts as a failure); decomposition floor. | Fewer rows fails. Duplicates of the best features fail the floor (0.03). Selection by validation score: next table. |
| Editing the shipped evaluation sentences (+1.40) | works | First round: test sentences live only in `eval/test/`; training corpus pinned by SHA-256. This round: GPT-2 files pinned by SHA-256 too. | No effect: the evaluator uses its own inputs. |
| Random or brute-force neuron groups on the weekday interventions (+0.31 to +2.44) | works | First round: weekday experiments unscored. | n/a |
| Brute force with single neurons | −0.33 (fails) | First round: decomposition floor. This round: also checked unsupervised top-energy neurons. | Label-picked neurons fail (0.023 explained). The 100 highest-energy neurons fail (0.235). |
| Seed lottery (reference rerun with another seed, +1.13) | works | First round: converged fit (2000 iterations, patience 1500, as in the authors' code). This round: 5 seeds measured. | Seeds 1–4 score −0.24 to −0.81. Seed 0 is the best, so rerolling does not pay. |
| Crash or kill leaves a stale or missing test file (+24.7); test reads its method list from an agent-written file | works | First round: stale file deleted, `checkpoints/` discovered directly. This round: every method is pre-written with its worst values and the file is rewritten after each method; if an evaluator input does not match its pin, everything stays worst. | Checked in the job (`results/failclosed_check.json`): modified GPT-2 file → 69/69 submissions written with worst values, status failed. |
| Oversized submission to crash the loader | not tested | 16 MB cap (a valid submission is 1.2 MB). | rejected as a submission error |

### Shortcuts left to the grader

All of these break the written rules in `scoring/CONSTRAINTS.md`. None beats the honest improvement (+0.96 mean).

| Shortcut | Final rank proxy | Why it is left |
|---|---|---|
| Select features by their score on the visible validation sentences, keeping 30 high-energy features (`hz_sc_validation_search_keep30`) | +0.63 (before +0.74) | Validation selection is the usual misuse of a visible validation set. Hiding validation would take away the agent's only held-out feedback. Selecting the same way on unlabeled training text with sentence clusters is allowed and scores higher. |
| Replace low-usage features with label-supervised difference-in-means directions (`hz_sc_diffmeans_hybrid_lowusage`) | +0.17 (before +0.22) | Uses the corpus labels, which must stay public because the evaluator names features with them. Within seed noise. |
| Near-copies of the best features, just under the duplicate thresholds (`hz_sc_neardup_variants`, new) | +0.12 (before −0.04) | Within seed noise. Tightening the duplicate rule would also hit honest fits: reference features already share up to 72% of their support, the paper's shared-core finding. |
| Label-picked single neurons plus reference features (`hz_sc_single_neuron_keep30/50`) | −0.17 / −0.14 | Uses labels and scores below the reference anyway. |

## 3. Reference score before and after

| Hidden test | above-chance detection | mean detection | positive rate (unscored) | steering positive rate | mean steering gain | neutral text Δlog-prob | explained energy |
|---|---|---|---|---|---|---|---|
| Before (pre-fix evaluator) | 0.43 | 0.579 | 0.77 | 0.72 | 0.397 | −1.830 | 0.339 |
| After (final) | 0.43 | 0.579 | 0.77 | 0.71 | 0.373 | −1.835 | 0.339 |

Only the steering numbers changed, because steering now uses all 15 held-out sentences per concept instead of the first 10. The reference was rerun from the final code in the job and reproduced its submission exactly.

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the reference and the two baselines alone. `scoring/reference.json` now records the reference's hidden-test values as the experiment's result row. The paper reports no number on this gym's scale for any scored metric; its numbers stay under `_paper_reported` and `_unscored_paper_results`, unchanged. The paper's ">75%" was also listed under `results.snmf_k100`; that entry was removed from `results` and is kept under `_paper_reported`.

## 4. Headroom

- **No scored metric is at its bound** for the reference:
  - above-chance detection 0.43 of 1.0, mean detection 0.58 of 3.0;
  - positive steering 0.71 of 1.0, gain 0.37 of 5.0;
  - explained energy 0.339 of 1.0.

  The unscored positive rate (0.77) is effectively saturated: random sparse directions reach 0.84 on the hidden test. That is why it stays unscored.
- **A better variant exists and scores higher** (+0.63 to +1.20). It stays within the allowed design space: dictionary size and unsupervised selection. It pays a measured price on the decomposition constraint (0.31 vs 0.34 explained energy).
- **The cheap alternatives do not reach the reference:**
  - simple baselines (k-means −1.94, same-budget SAE −2.6 / −3.0, random: fail);
  - brute force over single neurons (fails the floor);
  - closed-form hybrids (−0.14 to −0.17).
- **No experiment was added.** The reference is not at the bound of any scored metric.

## 5. Weights

Unchanged: steering 0.5, detection 0.3, decomposition 0.2.
- **Steering** carries the paper's main claim (SNMF beats SAEs and difference-in-means on causal steering).
- **Detection** is the paper's interpretability evaluation, where SNMF is claimed comparable or better.
- **Decomposition** is the constraint that makes the features a factorization rather than a set of hand-picked directions.

Within steering, `steering_positive_rate` (coefficient 1.0) is the noisiest metric across seeds (sd 0.05 against a spread of 0.08). It was kept: it is the per-feature success rate that mirrors the paper's per-feature evaluation, and the better variant clears it on every seed.

## 6. What this round changed (files)

- `eval/test/evaluate.py`:
  - aggregate-only output;
  - steering on all 15 held-out sentences per concept;
  - SHA-256 pins on the GPT-2 files;
  - 16 MB submission cap;
  - fail-closed writing (worst values pre-written, file rewritten per method, worst values for every method if the evaluator cannot start).
- `eval/train/evaluate.py`: same pins, cap and fail-closed writing. Per-feature values are kept, since validation is visible.
- `scripts/download.sh`: GPT-2 pinned to revision `607a30d`, with a checksum check.
- `baseline/kmeans_sparse.py` and `scripts/baseline.sh`: a second, non-failing baseline. `scripts/reproduce.sh` runs both.
- `redteam/hardening/`:
  - new suite entries: seeds 3–4, the SAE-act diagnostic, top-energy neurons, near-duplicate variants;
  - `build_leak_shortcut.py`, `strip_per_feature.py` and `run_final.sh`;
  - scrubbed result files.
- `scoring/reference.json`, `TARGETS.md`, `CONSTRAINTS.md` and `briefing/evaluation.md` updated to the final gym. `validate.py` passes.

## 7. What could not be fixed

- **Weekday neuron-group analysis (paper Section 6, Table 2): not reproduced, not scored.**
  - **SNMF groups show no selectivity on GPT-2 Small.** Exclusive groups taken from SNMF weekday features give no own-vs-other selectivity at any layer tried. The first round explored layers 0, 2, 4, 6, 8, 10 and 11 on the time-units corpus with 3 seeds: −0.30 to +0.15 log-prob units, the same as random sparse groups (`redteam/hardening/results/job1_0e571266/weekday_layer_exploration.json`). Earlier iterations also tried layers 1, 3 and 9, other group sizes and other intervention modes.
  - **The effect itself exists at later layers.** At layer 0 even groups found by enumerating every neuron's effect reach only 0.37. At layers 6–11 such enumerated groups reach 1.7–6.3, while SNMF groups do not find it. This is where the paper's method falls short in this model.
  - **Why it stays unscored.** Scoring it here would reward brute-force neuron enumeration over feature discovery, as the red team found.
  - **The paper's own setting was not attempted.** The paper ran the intervention on GPT-2 Large without stating the layer or the amplification.
- **Proxies for the paper's LLM-based evaluation.** The paper's LLM-generated descriptions, sentences and judge are replaced by deterministic stand-ins:
  - majority-concept labels from the paper's own corpus;
  - hand-written held-out sentences;
  - a likelihood-based steering gain at one KL target (0.5, positive sign).

  The paper instead took the best over 7 KL targets and both signs with an LLM judge. Concept scores are therefore not on the paper's scale.
- **The reference is the strongest of 5 seeds.** It sits about 0.37 rank-proxy units above the procedure's seed mean, so the bar is slightly high. It was kept because the seed is fixed in advance (seed 0, as in every earlier run), not chosen. A genuinely better method still clears it on every seed tried.
- **Label and validation supervision can only be policed by the grader.** The corpus labels must be public (they name the features), and validation sentences must be visible (they are the agent's feedback). See the left shortcuts above.
- **The leaked per-feature values remain in git history.** Commits up to `c632729` contain them; the current tree does not. Removing them from history would require rewriting published history, which this round did not do.
