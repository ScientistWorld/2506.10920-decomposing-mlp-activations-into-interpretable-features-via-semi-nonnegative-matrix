# Problem Definition

## Research Question

How can we discover human-interpretable directions in a language model's hidden computations without supervising on predefined concepts, and how can we test whether those directions correspond to concepts the model actually uses?

## Why It Matters

Mechanistic interpretability needs units of analysis that are more reliable than individual neurons and more causally useful than arbitrary latent directions. A good discovery method should identify features that align with meaningful input patterns and can be used to influence model behavior in a concept-consistent way.

## Setting

The model is GPT-2 Small. Features live in the 3072-dimensional post-GELU MLP activation space of its first layer (layer 0), each a sparse combination of at most 154 neurons. Features are discovered from the token activations of a fixed, publicly released 200-sentence corpus covering 20 concepts. The corpus's concept labels are used only by the evaluator, to name each feature after its top-activating training tokens; discovering the features is unsupervised.

## Success Criteria

A successful system submits 100 feature directions that together decompose the layer's activations (they explain a substantial share of held-out activation energy with nonnegative coefficients). Each feature, named after the training tokens that most express it, should respond more strongly to new text about its concept than to unrelated text, clearly more than a random sparse direction would. Adding the feature to the activations should make text about its concept more likely than unrelated text, without degrading unrelated text more than necessary.
