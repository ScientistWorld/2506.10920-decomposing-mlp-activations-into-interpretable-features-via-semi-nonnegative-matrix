# Research Direction

## Research Problem

This benchmark is about unsupervised discovery of interpretable, causally useful feature directions inside a transformer's MLP activations. The central question is whether the activation space can be decomposed into concept-aligned units that generalize beyond the examples used to discover them and that steer the model toward their concept when amplified.

## Core Contribution

The paper's contribution is to treat features as sparse combinations of co-activated MLP neurons that jointly reconstruct the activations, with nonnegative token-feature coefficients that tie every feature to the inputs that express it. Improvements should stay in this family: unsupervised decompositions of the fixed model's internal activations.

## Approach Scope

In scope: the factorization objective and optimizer, initialization, sparsity schedule, number of fitted features and how the final 100 are chosen (by unsupervised criteria), regularization, normalization of the activations, additional unlabeled text, and unsupervised structure derived from it. The paper's own limitations section points to initialization (k-means, SVD), projected-gradient optimization with regularization, and dictionary size as open directions.

## Out of Bounds

- Using the training corpus's concept labels, or the validation sentences, to fit, construct, rank or select features. This includes supervised probes, difference-in-means directions, label-selected neurons, and search over features scored on validation text.
- Submitting a set of individually chosen directions that no longer decomposes the activations (the evaluator fails any submission below 25% held-out explained energy).
- Changing the model, the layer, the evaluator or its data.
