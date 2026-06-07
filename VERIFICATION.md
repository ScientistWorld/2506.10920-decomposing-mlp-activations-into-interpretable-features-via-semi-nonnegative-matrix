# Verification Report

## Initial Assessment

The workspace started from a claimed `core_claim_plus` reproduction. That claim is justified: the code implements the paper's semi-nonnegative factorization workflow on GPT-2 Small MLP activations, the main evaluators read saved method artifacts, and the reproduced results support the core concept-detection and shared weekday-representation claims on more than one setting.

The secondary exclusive weekday-neuron suppression result remains weak and is documented as unreproduced. That prevents a higher milestone, but it does not invalidate `core_claim_plus`.

## Issues Found

- Minor: the default artifact evaluator omitted several nonzero-coefficient metrics from `scoring/scores.json` even though the saved method artifact contained enough information to compute them. This weakened scoring completeness for future gym users.
- None critical: no fabricated scores, scored wall-clock metrics, method imports from `eval/`, broken download URLs, or committed `shared/` dependencies were found.

## Fixes Applied

- Updated `eval/evaluate_outputs.py` to emit the full computable metric set used by the rubric: concept detection margin, activation-neutral gap, label coverage, and weekday selectivity gap.
- Added the paper-side selectivity gap to `scoring/reference.json` as the difference between the reported own-token and other-token intervention deltas.
- Regenerated `scoring/scores.json` from the saved artifact with `scripts/evaluate.sh`.
- Verified all `scripts/download.sh` URLs with `curl -I -L --max-time 20`; each GPT-2 file resolved with HTTP 200.
- Re-ran `python3 validate.py --compare`; all scoring, separation, and train/test checks passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build from the reproduced method and existing artifacts, and from-scratch agents can use the method-agnostic problem, data, and evaluation interface without depending on the paper's implementation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled GPT-2 Small reproduction with fixed agent-authored concept sentences; selective exclusive-weekday suppression remains unreproduced.
