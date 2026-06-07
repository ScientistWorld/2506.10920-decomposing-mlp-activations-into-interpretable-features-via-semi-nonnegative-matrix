# Verification Report

## Initial Assessment

The workspace already contained a packaged reproduction at `core_claim_plus`. The method implementation runs the paper's semi-nonnegative factorization workflow on GPT-2 Small MLP activations, the evaluator reads saved artifacts rather than rerunning the method, and previous train/test artifact evaluation had completed successfully.

The claimed milestone was justified: the core concept-detection and shared weekday-representation claims are reproduced on multiple settings, while the exclusive weekday-neuron suppression result is clearly documented as not reproduced.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` and one target example included method-facing details that should not appear in from-scratch-facing scoring documentation.
- Minor: generated workflow artifacts under `jobs/` and `trajectory/`, plus local core dumps and Python caches, were present in the workspace/tracked tree.
- None critical: no fabricated scores, scored wall-clock metrics, method imports from `eval/`, broken download URLs, or `shared/` dependencies in committed code were found.

## Fixes Applied

- Rewrote `scoring/EXPERIMENTS.md` to describe each experiment only at the scientific objective level.
- Reworded `scoring/TARGETS.md` examples to avoid naming the reproduced method or a method-specific checkpoint path.
- Removed generated workflow artifacts from version control, deleted local core/cache files, and added `jobs/` to `.gitignore`.
- Verified all URLs in `scripts/download.sh` resolve successfully with `curl -I -L --max-time 15`.
- Re-ran validation after cleanup.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build from the reproduced method and existing scores, and from-scratch agents can use the method-agnostic problem, data, and evaluation interface without being handed the paper's implementation details.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: the secondary exclusive weekday-neuron suppression claim remains unreproduced, while the core and expanded concept-detection/shared-core claims are supported.
