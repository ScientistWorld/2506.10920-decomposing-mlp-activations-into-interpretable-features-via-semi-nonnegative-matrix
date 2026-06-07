# Reproduction Milestones

**Current: method_runs**

## Progress Log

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

## Stop Justification
- Not stopped.
