# Overview

- **Paper ID:** 2506.10920
- **Title:** Decomposing MLP Activations into Interpretable Features via Semi-Nonnegative Matrix Factorization
- **Domain:** Mechanistic Interpretability / Language Models
- **TL;DR:** The paper finds interpretable concept features by factorizing MLP activations into sparse neuron combinations with SNMF, then validates those features with concept detection and causal steering/intervention tests.

## Short Summary

The paper argues that MLP activations can be decomposed into reusable neuron combinations that correspond to interpretable concepts. It applies semi-nonnegative matrix factorization to token-level MLP activations, producing sparse feature vectors and a nonnegative token-feature coefficient matrix. The learned features are labeled from their top activating token contexts, evaluated on held-out concept detection, and tested causally by steering or intervening on model activations. The paper reports that SNMF features perform competitively on detection and better than SAE and difference-in-means baselines on steering.

## Key Results

- More than 75% of SNMF features have positive concept-detection scores in the reported settings.
- SNMF features often outperform SAE features and a supervised difference-in-means baseline on concept steering plus fluency.
- Weekday-related features share core neurons while retaining exclusive neurons that promote their own weekday token and suppress alternatives.
