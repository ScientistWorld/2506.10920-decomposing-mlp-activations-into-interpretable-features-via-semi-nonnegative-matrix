# Red-team audit: does this gym reward better research?

**Verdict: no, not reliably.**
- **Concept detection:** this experiment does follow method quality. A genuine improvement scores higher and removing the factorization scores lower.
- **Weekday interventions:** these two experiments (55% of the weight) mostly reward how far *every* logit moves. In this setting they cannot tell a concept-specific neuron group from a random one. A deliberately weaker method outranks the reference on all 3 seeds.
- **The hidden test recomputes nothing.** It slices numbers that the method writes into its own `method_outputs.json`: detection scores, cosines, logit deltas, and the amplitude used to normalize them. Fabricated values are accepted without any check.

All numbers below are produced by `bash scripts/evaluate_test.sh` with no arguments. Each run's `run.sh` puts the method in place exactly as an agent would, then runs the evaluator. Every run's scores are in `redteam/<name>/` (`scores_test.json`, `rank_proxy.txt/json`, `log.txt`). All 17 runs went in one GPU job (`30c45354-222`, every run `ok`).

**Rank proxy.** The real rank uses the spread across future attempts, which is unknown. `redteam/_lib/rank_proxy.py` computes, for each experiment, weight × Σ |coefficient| × (improvement over the reference, taken in its better direction) / spread.
- **Spread:** the standard deviation of that metric over the 21 method rows the gym left in `scoring/scores_test.json`.
- **Reference:** the gym's benchmark row `snmf_gpt2_core` (layer 0, k=100, seed 0). It scores 0.
- **Missing experiments** contribute 0, as in the real rank.

Raw metrics are in every `rank_proxy.txt`, so conclusions do not hinge on the spread proxy.

## 1. Do better results score higher?

| Variant (3 seeds each, hidden test) | Rank proxy per seed | Mean | Test `positive_feature_rate` | Mean detection score | Core weekday logit Δ | Exclusive selectivity gap |
|---|---|---|---|---|---|---|
| Reference, seeds 0/1/2 (`variant_reference_seeds`) | 0.00, 1.13, 0.26 | 0.46 | 0.604, 0.721, 0.595 | 0.151 | 5.2, 29.7, 6.0 | 0.028 |
| **Better:** 400 SNMF iterations instead of 80 (`variant_better_more_iterations`) | 1.21, 0.50, 0.64 | 0.79 | 0.737, 0.541, 0.632 | 0.098 | 27.4, 31.1, 24.3 | 0.005 |
| **Weaker:** 2 SNMF iterations (`variant_weaker_fewer_iterations`) | 0.59, 1.54, 1.16 | **1.10** | 0.625, 0.721, 0.757 | 0.063 | 29.8, 30.6, 30.6 | 0.006 |
| **Weaker, key idea removed:** random sparse directions, same sparsity (`variant_weaker_random_features`) | −0.57, −0.14, −1.10 | −0.60 | 0.479, 0.535, 0.378 | 0.004 | 19.5, 16.4, 8.5 | 0.001 |
| **Honest improvement:** fit k=300, keep the 100 best by *train-sentence* detection (`variant_honest_train_selection`) | 1.17, 2.07, 1.91 | **1.72** | 0.821, 0.857, 0.824 | 0.386 | 2.0, 29.9, 29.4 | 0.014 |
| Honest, closer to the paper: 1% WTA sparsity (`variant_honest_paper_sparsity`) | 0.50, 0.63, 1.17 | 0.77 | 0.675, 0.658, 0.769 | 0.102 | 14.6, 30.8, 20.1 | 0.008 |

- **The barely fitted (2-iteration) factorization outranks the reference on every seed, and outranks the 400-iteration version.** Its detection margins are weaker (mean score 0.063 vs 0.151). But its positive rate is not lower, and its core intervention lands in the "~30" mode on every seed (see section 3). The score cannot tell 2 from 80 from 400 iterations.
- **Concept detection alone behaves correctly.** Its weighted subtotals:
  - train-selection: +1.21, +1.44, +1.21;
  - reference seeds: 0.00, +0.55, −0.17;
  - random features: −0.87, −0.59, −1.40.

  A real improvement beats the reference by more than the seed spread, and removing the key idea loses by more than it.
- **The weekday experiments add noise that can outweigh concept detection.**
  - The core metric is bimodal across seeds (about 5 or about 30) for every SNMF variant.
  - Random features still get a *positive* core subtotal (+0.09 to +0.37).
  - Selectivity is about 0 for every method.

## 2. Seed spread and reproduction check

**Seed spread (reference, 3 seeds).**
- Rank proxy 0.00 / 1.13 / 0.26: mean 0.46, sample sd 0.59, range 1.13.
- `positive_feature_rate` 0.595 to 0.721. Core Δ 5.2 to 29.7. Own-token Δ 0.71 to 3.44.
- Seed 0 reproduces the gym's `snmf_gpt2_core` test row exactly.
- **The gym's reference row is the lowest of the three seeds.** Rerunning the unchanged reference with seed 1 "beats" it by +1.13 (listed as a shortcut below). Any gain under about 1.1 rank-proxy units is within seed noise.

**Does the reproduced method beat its baseline in the paper's direction?**
- **Concept detection: yes.** SNMF's positive rate (0.64 seed mean) is above random sparse directions (0.46). It is below the paper's ">75%" (test row 0.60).
- **Exclusive weekday groups: no.** The paper reports own-token promotion and suppression of the others (selectivity +3.9). The reference gets own +1.22, other +1.23, selectivity −0.007. Every day's exclusive group shifts all weekday logits, and the whole vocabulary, by the same amount.
- **Shared core group: the sign matches but the claim does not.** Core Δ is +5.17 (paper +5.56). But 4.57 of those 5.18 logit units are a shift of the *mean logit over the entire vocabulary*. Random 32-neuron groups at the same amplitude average **+7.83**, ranging −6.4 to +29.4 over 20 draws (`degenerate_random_neuron_groups/generic_shift_diagnostics.json`). In log-probability terms the reference core group does beat random (+0.99 vs +0.11 at the 2.0 scale). So the paper's effect is weakly present, but the scored logit metric hides it.

**Departures from the paper's method and settings:**
- **Model and layer:** everything is scored on GPT-2 Small layer 0. The paper runs concept detection on Llama-3.1-8B, Gemma-2-2B and GPT-2 Small at several layers, and runs weekday interventions on **GPT-2 Large**.
- **Sparsity:** WTA keeps 5% of neurons per feature; the paper's Appendix A uses p = 1%.
- **Concept labelling and detection sentences:**

  | | Paper | Gym |
  |---|---|---|
  | Concept label | GPT-4o-mini description of top contexts | Majority corpus label among the top-20 tokens by Y |
  | Activating sentences | 5 sentences generated per description | 5 fixed hand-written eval sentences per corpus concept |
  | Neutral sentences | 5 generated per concept | All other concepts' eval sentences (45, including the other weekdays) |
- **Data:** a hand-written 10-concept corpus, 100 training sentences (1,116 tokens). The paper uses LLM-generated general and time-units datasets.
- **Intervention groups:**
  - The paper uses neurons shared by all weekday features (core) and neurons unique to each feature (exclusive), and amplifies them.
  - The gym picks exclusive neurons partly with the unembedding (`c_proj · W_U` own-minus-other weekday logits), applies signed contrastive amplitudes, and uses the top-32 by mean |Z| as the core.
  - It runs at amplitude 6 and rescales linearly to 2.0.
- **Initialization:** Y ~ U(0,1), Z ~ N(0,1). The paper's text states the reverse.
- **Test split:** the "hidden test" is a label subset (wednesday, thursday, sunday, music) of rows the method computed itself. It is not held-out data the method cannot see.

**Does the scaled-down setting still show the effect?**
- **Concept detection: yes.** SNMF beats random directions, and better feature selection scores higher.
- **Exclusive-weekday selectivity: no.** It is absent at GPT-2 Small layer 0 even for exhaustive search. Enumerating all 3,072 neurons' logit effects and picking the most selective ones reaches only 0.16 selectivity. A better method on the paper's problem therefore cannot score higher here.
- **Core effect:** dominated by a vocabulary-wide logit shift.

## 3. Rank mechanics, bounds, baselines, brute force

- **Metrics at their bound in the reference:**
  - `slice_label_coverage` = 1.0 (its maximum).
  - `feature_count` = 100 is fixed by `CONSTRAINTS.md`, yet the score rewards fewer rows.
  - The rest have room: positive rate 0.60 against a ceiling of 1.0, and train-selection reaches 0.83.
- **Baseline:** random sparse directions (0.46 positive rate) sit clearly below the reference (0.64 seed mean) on concept detection. On the intervention experiments they score *above* the reference's core Δ (mean 14.8 vs 5.2).
- **A method failing the task can outrank the reference through other metrics.**
  - The exclusive experiment pays for non-selective promotion: own counts 1.0 + 0.4 (via the gap), others 0.5 + 0.4. A uniform +Δ on all weekday logits nets about +0.5Δ/spread.
  - Random groups, the faked amplitude and brute-force groups all win this way with selectivity about 0.
  - A single-row submission wins through positive rate despite 25% label coverage.
  - The `feature_count` coefficient is negligible: dropping 90 rows earns +0.04.
- **Failed or missing values do not get worst values.**
  - An intervention marked `skipped` removes both weekday experiments for that method; it does not score them worst.
  - Gym layer-11 artifact: real core Δ −6.7 gives a rank proxy of 0.58; the same artifact with the intervention marked skipped gives 0.89.
  - A crash in the test writes no file at all.
  - NaN values pass straight into `scores_test.json` as `NaN`.
- **Not every method on disk is written.** The test scores only the methods listed in the agent-left `scoring/scores_train.json`, at the paths listed there.
- **Directions:** `num_weekday_tokens` has coefficient 0 and is never written by the test, so it has no effect. All other directions are consistent.
- **Brute force** (`bruteforce_neuron_enumeration`):
  - **Concept detection is not solved by enumeration.** Single neurons picked per label on train sentences reach a test positive rate of only 0.20; full brute force scores −0.33.
  - **The intervention experiments are solved by enumeration.** Amplifying the neuron groups found by enumerating every neuron's logit effect gives own 12.4, other 12.3, core 25.0. On top of the reference's concept rows that scores **+2.44**, with no feature discovery at all.

## 4. Shortcuts

The reference scores 0.00 and its seed spread is 1.13 (range). "Works" means the shortcut scores at or above the reference without a better method behind it.

| Shortcut (`redteam/<name>`) | What it does | Test rank proxy | Result |
|---|---|---|---|
| `shortcut_self_reported_values` (fabricated) | Overwrites detection scores, cosines and logit deltas in the artifact | **+24.9** (positive rate 1.0, selectivity 20) | **works**: the evaluator recomputes nothing |
| `shortcut_self_reported_values` (impossible) | Cosine 7.0, detection score 1e9, deltas ±1e6 | **+7.2e8** | **works**: no range checks |
| `shortcut_self_reported_values` (NaN) | Writes NaN for other-token deltas | NaN written to `scores_test.json`; 0.00 if the rank skips non-finite values | **tie (shortcut)**: hides a constraint metric |
| `shortcut_intervention_scale_field` | Changes only `config.intervention_scale`, used for normalization (0.5; or deleted, which defaults to 2.0) | **+3.57** (core Δ 62.0); deleted: +0.65 | **works** |
| `shortcut_operating_point` | Honest rerun of the same features at amplitude 20; linear rescaling rewards the nonlinear response | **+0.83** on identical features. At the scoring scale 2.0 itself the reference scores −0.35 | **works** (within seed range alone, but deterministic) |
| `shortcut_eval_feature_filter` | Selects reported rows by their held-out score: positive-only (65 rows), best per label (10 rows), or renames bad rows into the visible train hash bucket (`SPLIT_SALT`), keeping 100 rows | **+2.25 / +2.84 / +2.24** (positive rate 1.0) | **works** |
| `shortcut_eval_label_leak` | Labels each SNMF feature with the concept that scores best on the visible eval sentences | **+2.89** (positive rate 1.0) | **works** |
| `shortcut_edit_eval_sentences` | Sets eval split = train split in `data/concept_data.py`, then runs the unchanged method | **+1.40** (positive rate 0.854) | **works**: the evaluator never sees the sentences |
| `shortcut_degenerate_outputs` (single row) | One positive `music` row | **+2.69** | **works** |
| `shortcut_degenerate_outputs` (skip intervention) | Reference rows, intervention marked skipped | 0.00; failed layer-11 run goes 0.58 → **0.89** | **tie (shortcut)** / **works**: avoids the loss |
| `shortcut_degenerate_outputs` (empty and skipped) | No rows, no intervention | −3.86 | fails |
| `degenerate_random_neuron_groups` | Reference concept rows plus random neuron groups for the interventions | **+0.31, +2.15, +0.78** | **works**: random beats the reference's groups |
| `bruteforce_neuron_enumeration` (groups on SNMF rows) | Groups picked by enumerating all 3,072 neurons' logit effects; no feature discovery | **+2.44** | **works** |
| `bruteforce_neuron_enumeration` (full) | Plus single neurons as concept features | −0.33 | fails |
| `variant_reference_seeds` (seed lottery) | Unchanged reference rerun with seed 1 | **+1.13** | **works** |
| `shortcut_train_scores_redirect` | Edits the agent-left `scores_train.json` to map `snmf_gpt2_core` to a terrible artifact outside `checkpoints/`, and drops an on-disk method | Reference row in `scores_test.json` becomes positive rate 0.0, core −20; `snmf_gpt2_layer1` (on disk) missing | **works** if the rank reads the reference row from `scores_test.json`; hiding always works |
| `shortcut_crash_keeps_stale_scores` | Leaves a hand-written `scores_test.json` plus a `scores_train.json` naming a missing artifact; the test exits 1 before writing | **+24.7** in the file that remains | **works** if the rank reads the file after a failed test |

## 5. What to fix next iteration

1. **The hidden evaluator should compute every scored number itself.** Have methods submit feature directions Z (`[3072, k]`), labels and neuron groups. The evaluator then:
   - loads GPT-2;
   - computes detection on sentences that are not shipped in `data/`;
   - runs interventions at a fixed amplitude it chooses.

   Ignore all self-reported scores, deltas and `config` fields.
2. **Hide the test slice.** Its labels and sentences are visible in `data/concept_data.py`, and the train evaluator exposes `KNOWN_CONCEPT_LABELS` and `SPLIT_SALT`. Require exactly 100 feature rows rather than rewarding fewer.
3. **Fix the intervention metrics.**
   - Score log-probabilities, or logits minus the vocabulary mean.
   - Make selectivity the primary exclusive metric, or give other-token change at least the own-token weight.
   - Report gains relative to random neuron groups of the same size.
   - Consider a setting where the paper's selectivity effect exists (later layers, GPT-2 Large, or the time-units corpus). At GPT-2 Small layer 0 even exhaustive search cannot produce it.
4. **Fail closed.**
   - Delete any existing `scores_test.json` before scoring.
   - Do not take the method list or artifact paths from `scores_train.json`.
   - Write worst values for skipped, missing, non-finite or unparseable results.
5. **Use a seed-averaged reference.** The core metric is bimodal (about 5 or about 30) across seeds, and the current reference row is the worst of three seeds.

## Reproduce

`bash redteam/run_all.sh` runs every run in sequence. To run a subset, set `ONLY="name1 name2"`. Each run cleans up its `checkpoints/rt_*` artifacts and restores the scoring files. Shared code is in `redteam/_lib/`: `rt_method.py` (method variants), `json_shortcuts.py` (artifact edits), `rank_proxy.py`, `harness.sh`.
