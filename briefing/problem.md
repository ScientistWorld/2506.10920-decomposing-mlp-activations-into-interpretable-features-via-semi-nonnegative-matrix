# Problem Definition

## Research Question

How can we discover human-interpretable directions in a language model's hidden computations without supervising on predefined concepts, and how can we test whether those directions correspond to concepts the model actually uses?

## Why It Matters

Mechanistic interpretability needs units of analysis that are more reliable than individual neurons and more causally useful than arbitrary latent directions. A good discovery method should identify features that align with meaningful input patterns and can be used to influence model behavior in a concept-consistent way.

## Success Criteria

A successful system discovers feature directions from unlabeled model activations, assigns each direction to a coherent concept from the examples that activate it, separates held-out concept examples from neutral examples, and supports causal interventions that change model outputs in the expected concept direction while preserving the same model and evaluation data.
