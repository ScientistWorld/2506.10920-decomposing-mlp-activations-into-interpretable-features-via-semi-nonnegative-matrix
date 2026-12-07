# Experiment Overview

All three experiments score the same submission: 100 feature directions in GPT-2 Small's layer-0 MLP activation space. The evaluator names each feature after the training-corpus concept of its top-activating training tokens and then measures it on held-out text.

## concept_detection

Do the discovered features respond to their concept in text they have never seen? A strong result means many features respond more to new sentences about their own concept than to sentences about unrelated concepts, by a margin that random sparse directions rarely reach. The scored rate counts features above that chance level; the mean score rewards larger margins. The paper's own summary, the fraction of features with any positive margin, is reported but not scored, because in this setting random directions already reach it.

## concept_steering

Do the features causally move the model toward their concept? Each feature is added to the model's activations at a fixed strength, measured by how much it changes the next-token distribution on a neutral prompt. A strong result means text about the feature's own concept becomes more likely than unrelated text, for many features and by a large margin, while unrelated text loses as little likelihood as possible. This is the experiment where the paper claims its clearest advantage, so it carries the most weight.

## activation_decomposition

Constraint: are the 100 features a decomposition of the layer's activations, or a hand-picked set of individually convenient directions? It measures how much of the held-out activation energy nonnegative combinations of the features explain. Below a fixed floor, the whole submission fails. Above it, more explained energy scores higher. This keeps improvements in detection or steering from being bought by giving up the decomposition the paper's features are defined by.
