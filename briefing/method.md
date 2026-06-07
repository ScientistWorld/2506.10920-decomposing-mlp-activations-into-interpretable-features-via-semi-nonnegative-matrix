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
