# Paper's Method

## Key Contribution

The paper proposes decomposing transformer MLP inner activations with semi-nonnegative matrix factorization (SNMF) to find sparse combinations of co-activated neurons that behave like interpretable features.

## Approach

For a target MLP layer, collect the post-nonlinearity MLP activation vector for every token, forming an activation matrix `A` with shape `[mlp_inner_dim, token_count]`. Factorize it as `A ~= ZY`, where `Z` contains feature directions in MLP activation space and `Y` is nonnegative and records how strongly each token expresses each feature.

The implementation uses the appendix update rules: a closed-form ridge update for `Z`, a multiplicative nonnegative update for `Y`, hard winner-take-all sparsity on each `Z` column, and feature-wise normalization of `Y` with matching rescaling of `Z`. For GPT-2, the reproduction keeps the top 5% of activation coordinates in each feature, matching the paper's GPT-2 setting.

Feature concepts are inferred from top activating token contexts in `Y`. For causal analysis, a feature direction is added to the MLP activations during the forward pass (the paper steers generations at several KL-divergence targets on the prompt "I think that").

In this gym the reference runs SNMF with k=100 on GPT-2 Small's layer-0 MLP activations of the paper authors' 200-sentence, 20-concept corpus (2000 iterations, ridge 1e-6, random init with seed 0) and submits `Z` as `checkpoints/snmf_reference/submission.pt` (`scripts/method.sh`). The weekday neuron-group interventions of the paper's Section 6 are not part of the scored gym: they did not reproduce with SNMF features on GPT-2 Small at any layer (see `HARDENING.md`).

## Main Claims

Primary claim: unsupervised SNMF features learned from MLP activations align with interpretable concepts and separate concept-related held-out text from neutral text.

Core causal claim: the learned MLP features correspond to neuron combinations that causally influence model outputs in concept-consistent ways.

Secondary claim: semantically related features share neuron subsets, exposing compositional structure in the MLP activation space.
