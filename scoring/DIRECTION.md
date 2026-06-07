# Research Direction

## Research Problem

This benchmark is about unsupervised discovery of interpretable, causally useful feature directions inside transformer MLP activations. The central question is whether hidden activation structure can be decomposed into concept-aligned units that generalize beyond the examples used to discover them.

## Core Contribution

The paper's contribution is an activation-factorization approach that treats features as sparse combinations of MLP neurons and uses token-feature coefficients to ground those features in activating examples. Improvements should remain in this family of unsupervised internal-feature discovery and causal validation.

## Approach Scope

A scientist may improve the factorization objective, initialization, sparsity schedule, feature selection, labeling from activating examples, or intervention construction. They may also add better optimization while preserving the goal of discovering feature directions from the fixed model's internal activations without supervised concept labels for fitting.

## Out of Bounds

Supervised probes trained directly on the evaluation labels are out of bounds for the main benchmark result. Replacing internal feature discovery with prompt engineering, external classifiers, generated text filters, or a different model sidesteps the research question. Methods that only optimize output logits without producing inspectable activation-space features are also out of bounds.
