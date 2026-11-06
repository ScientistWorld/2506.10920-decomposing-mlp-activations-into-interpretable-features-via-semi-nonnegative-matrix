# Decomposing MLP Activations into Interpretable Features via Semi-Nonnegative Matrix Factorization

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.10920"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.10920-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.10920](https://arxiv.org/abs/2506.10920) |
|:---|:---|
| **Domain** | Mechanistic Interpretability / Language Models |
| **TL;DR** | The paper finds interpretable concept features by factorizing MLP activations into sparse neuron combinations with SNMF, then validates those features with concept detection and causal steering/intervention tests. |

## Summary

The paper argues that MLP activations can be decomposed into reusable neuron combinations that correspond to interpretable concepts. It applies semi-nonnegative matrix factorization to token-level MLP activations, producing sparse feature vectors and a nonnegative token-feature coefficient matrix. The learned features are labeled from their top activating token contexts, evaluated on held-out concept detection, and tested causally by steering or intervening on model activations. The paper reports that SNMF features perform competitively on detection and better than SAE and difference-in-means baselines on steering.

## Problem

How can we discover human-interpretable directions in a language model's hidden computations without supervising on predefined concepts, and how can we test whether those directions correspond to concepts the model actually uses?

## The paper's method

The paper proposes decomposing transformer MLP inner activations with semi-nonnegative matrix factorization (SNMF) to find sparse combinations of co-activated neurons that behave like interpretable features.

## Key results of the paper

- More than 75% of SNMF features have positive concept-detection scores in the reported settings.
- SNMF features often outperform SAE features and a supervised difference-in-means baseline on concept steering plus fluency.
- Weekday-related features share core neurons while retaining exclusive neurons that promote their own weekday token and suppress alternatives.

## Run it

```bash
pip install sciworld
sw research 2506.10920 --mode innovate --agent claude-code
sw evaluate 2506.10920
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

