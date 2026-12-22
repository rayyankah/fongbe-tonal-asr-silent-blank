# Experiments

Lower is better everywhere.

- **Validation set:** 14 held-out speakers plus one held-out Bible book. "Greedy" scores use a 3,000-line sample of it, decoded on the GPU without a language model. "With LM" scores use a fixed 1,250-line subset, decoded with int8 weights on one CPU thread and tuned on the same lines. "Honest" means tuned on one half and scored on the other.
- **Clean data:** the `reliable` and `religious` training files, about 146 hours. **Uncertain data:** about 198 hours with unreliable tone marks.
- **Metric change:** the organisers changed the metric on 25 November. Scores from before that are not comparable, so the first table gives them on their own scale.

## First week (original metric: syllable errors per line)

| Model | Units | Greedy, CPU | With LM |
|---|---|---|---|
| XLS-R 300M, 16 layers | characters | 3.513 | 2.779 |
| w2v-BERT 2.0, 12 layers | characters | 3.426 | 2.823 |
| omniASR-W2V 300M, 16 layers | characters | 3.488 | 2.790 |
| omniASR-CTC 300M v2, 16 layers | characters | 3.251 | 2.656 |
| omniASR-CTC 300M v2, 16 layers | syllables | 3.168 | 2.814 honest |
| w2v-BERT 2.0, 12 layers | syllables | 2.927 | 2.618 |

- The language model was worth about 20% on the first baseline.
- Whole-syllable units helped w2v-BERT and hurt omniASR once the language model was added.
- GPU scores could mislead. w2v-BERT with characters beat XLS-R by 5% on the GPU and lost to it after int8 and the language model.

## Single models (final metric)

| Model | Training | Greedy | With LM |
|---|---|---|---|
| omniASR 24 L | clean, 5 epochs | 0.1182 | 0.0927 |
| omniASR 24 L | the model above + 2 epochs with relabelled uncertain data | 0.1155 | 0.0907 |
| omniASR 24 L | clean, 10 epochs | 0.1084 | |
| w2v-BERT 12 L, syllables | clean, 6 epochs | 0.1006 | 0.0901 |
| w2v-BERT 12 L, syllables | the model above + 1.8 epochs with relabelled uncertain data | 0.1012 | 0.0880 |
| **w2v-BERT 18 L, syllables** | clean, 6 epochs | **0.0922** | **0.0854** |

w2v-BERT with 24 layers was worse than 18 layers at the same epoch.

## Combining models

| System | Validation | Public score |
|---|---|---|
| omniASR 16 L + w2v-BERT 12 L | 0.0878 | 0.080422 |
| omniASR 24 L + w2v-BERT 12 L | 0.0858 | 0.079222 |
| The same pair, continued on relabelled data | 0.0843 | 0.078611 |
| The same pair, chosen by a trained re-ranker | 0.0823 | 0.078654 |
| 4 models | 0.0832 | 0.076178 |
| 5 models | 0.0818 | 0.074637 |
| 10 models | | 0.073773 |
| 10 models + w2v-BERT 18 L | 0.0799 | 0.072665 |
| Final clean ensemble, 15 models | 0.0770 | 0.072182 |

Our higher-scoring submissions (0.072025 to 0.070330 public) also contained models trained on test pseudo-labels. That was not allowed, so they are left out here. See [the post-mortem](POSTMORTEM.md#2-we-trained-on-test-pseudo-labels-which-was-not-allowed).

## Things that did not help

| Idea | Result |
|---|---|
| Uncertain data with its original labels, at half weight | 7% worse at equal steps |
| Uncertain text in the language model | no gain, within noise |
| Syllable-level consensus (ROVER) instead of MBR, two models | 0.0877 against 0.0865 honest |
| Trained re-ranker over the candidates | −2.4% on validation, nothing on the leaderboard |
| Scoring all candidates with all models | 0.0765 against 0.0768 |
| Lower voting temperature | −0.5% on validation, worse on the leaderboard |
| ONNX Runtime int8 for w2v-BERT on an AVX2 CPU | slower than PyTorch int8 in our setup |
| Continuing converged models with a new warm-up | six of six runs got worse |
| w2v-BERT 18 L from scratch with relabelled uncertain data | 0.1525 against 0.1306 at a similar step |

## Where the errors were

Measured with the two-model system that scored 0.0843 on validation:

- General speech 0.1115, Bible readings 0.035. General speech is 68% of the test set.
- 33% of errors were a wrong tone on the right syllable. Three quarters of those confused a high tone with no mark.
- 24% were deletions, mostly of short function words.
- Lines containing French words scored 0.172, against 0.077 for the rest.

## Size and speed

Measured with the organisers' script on one core of a 2.2 GHz Kaggle Xeon, with int8 weights and the language model:

| System | Real-time factor | Peak memory | Weights + LM |
|---|---|---|---|
| omniASR 24 L | 0.51 to 0.59 | 1.82 to 1.90 GB | 370 MB |
| w2v-BERT 12 L | 0.45 to 0.52 | 1.63 to 1.64 GB | 517 MB |
| Both, one after the other | about 1.0 | 1.90 GB | 887 MB |

The limits were a real-time factor of 1, 2 GB and 1,000 MB. The two-model row adds up the single measurements.
