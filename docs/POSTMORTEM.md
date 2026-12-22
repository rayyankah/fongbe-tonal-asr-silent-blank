# What went wrong

Silent Blank finished 50th on the private leaderboard with 0.071730. First place scored 0.056798 and third 0.063884. We needed 11% less error for a prize place and 21% less to win.

The short version: our models were too small and too alike, we lost most of a week to a method the organisers had banned, and our last round of training produced nothing.

Leaderboard numbers come from the public Zindi leaderboard on 22 December 2026, while code review was still open. What other teams used comes from their own forum declarations and one published solution. A declaration lists what a team may have used, not what made the difference, so the comparisons below are evidence and not proof.

## The leaderboard

| Private rank | Team | Private | Public | Submissions | Error we had to remove to match it |
|---|---|---|---|---|---|
| 1 | Brainiac | 0.056798 | 0.057546 | 19 | 20.8% |
| 2 | AminKaka | 0.063186 | 0.059944 | 80 | 11.9% |
| 3 | BlackOrange | 0.063884 | 0.062350 | 10 | 10.9% |
| 5 | Niger Prism AI | 0.064633 | 0.063133 | 56 | 9.9% |
| 10 | iam-dante | 0.065746 | 0.063498 | 69 | 8.3% |
| 25 | Shardul | 0.068059 | 0.067394 | 40 | 5.1% |
| **50** | **Silent Blank** | **0.071730** | **0.070330** | **30** | |

![Private leaderboard scores, top 100](img/leaderboard.svg)

- **First place was in a different league.** The gap from 1st to 2nd is larger than the gap from 2nd to 20th.
- **The middle was tight.** Ranks 10 to 50 sit within 9% of each other. One more good model would have been worth many places.
- **We were not unlucky.** We were 48th on the public board and 50th on the private one. The score reflects the system.
- **More submissions were not the answer.** 1st place used 19 and 3rd used 10. We used 30.

## Why we did not win

### 1. Our ensemble was many copies of two ideas

By the end we were voting over as many as 21 models. Nearly all of them were w2v-BERT 2.0 or omniASR-300M, fine-tuned with CTC on the same clean data.

We read the declarations of eight of the top ten teams:

| | Declared by | Us |
|---|---|---|
| w2v-BERT 2.0 | 8 of 8 | yes |
| omniASR with 1 billion parameters or more | 6 of 8 | one late run, not in our clean ensemble |
| Whisper, an encoder-decoder model | 4 of 8 | never tried |

Our own results pointed the same way. Adding a second model family cut validation error by 5%. Later, adding three more models of the same kinds moved validation from 0.0757 to 0.0756.

### 2. We trained on test pseudo-labels, which was not allowed

On 2 December we started labelling the test audio with our own ensemble and training on those labels. The written rules did not mention it, and our notes had already marked it as risky. We went ahead without asking.

On 4 December the organisers answered on the forum that test audio may not be used for training, fine-tuning or pseudo-labelling. We did not act on that until 10 December. By then most of the training after the 5 December GPU reset had gone into models we could not defend.

![Our public scores in submission order](img/progress.svg)

The figure shows the submissions we logged with a score. The method took us from 0.0727 to 0.0703. Without those models our ensemble scored 0.072182, which would have been about 72nd on the public board instead of 48th. The entry behind our private rank is a 9 December submission that includes them, so our 50th place is not a clean result.

### 3. We stayed small for too long

The rules reward systems that run on one CPU thread. We designed for that limit from the first day and cut our models to 12 or 16 layers.

We only tested a deeper w2v-BERT at the end of November. With 18 layers instead of 12, greedy validation error fell from 0.1006 to 0.0922, about 8%. It arrived with two weeks left.

In the end we also gave up the small-system goal, because our last submissions combined 15 to 21 models. We took the cost of staying small early on and never collected the benefit.

### 4. We got little from the uncertain data

The organisers supplied about 198 hours of speech with unreliable tone marks, more than the 146 hours of clean data. We had two models vote on the tones and kept the human words.

| Test | Result |
|---|---|
| Continuing two finished models on it | 2.2% and 2.3% less validation error |
| omniASR from the base model, with and without it | worse with it at equal training steps |
| 18-layer w2v-BERT from the base model | 0.1525 against 0.1306 at a similar step, stopped early |

The team ranked 26th [published their solution](https://github.com/koleshjr/fongbe-tonal-asr). They did something similar, with a stricter alignment to the human words, and report consistent gains from training on 333 hours. We stopped our from-scratch run after one epoch, so we cannot say whether the data or our recipe was at fault.

### 5. The right answer was often there, and we did not pick it

Our clean models together proposed about 33 different transcripts per line. Choosing the best one every time would have given 0.036 on validation. Our voting got 0.077.

We tried two better ways to choose:

- **A trained re-ranker** looked 2.4% better on validation and scored 0.078654 against 0.078611 on the leaderboard: no gain.
- **Scoring every candidate with every model** gave 0.0765 against 0.0768, which is noise.

The 26th-place team made the second idea work, with exact scoring plus a neural language model. We never trained a neural language model.

### 6. The last training round gave us nothing

After removing the banned models, we spent the final weekend continuing four finished models for three more epochs. One run never left the queue. The other three each tried two settings, and all six stopped after one epoch because they had got worse:

| Model continued | Score to beat | After one more epoch |
|---|---|---|
| w2v-BERT 18 L | 0.0925 | 0.0970 and 0.0992 |
| w2v-BERT 18 L, longer run | 0.0957 | 0.0972 and 0.0971 |
| omniASR 24 L | 0.1049 | 0.1085 and 0.1124 |

These models had already converged. Raising the learning rate again undid part of that. A new model family would have been the better bet, and there was no time left to train one.

### 7. Our validation set was too small for the decisions we made with it

We decided on 1,250 lines from 15 speakers, and one speaker caused 22% of the error. That is enough to see a 5% gain and not enough to see a 1% gain.

New models kept about 40 to 50% of their validation gain on the leaderboard. Changes to voting weights often kept none. We spent several days and submissions on changes that small.

### 8. We could not have taken a prize anyway

Prizes required a system under 1,000 MB, 2 GB of memory and real time on one CPU thread, plus a public declaration of the pretrained models used. Our last submissions were far over the limits, and we found no declaration from us on the forum.

We did measure a compliant-sized pair of models. It ran at about 1.0 times real time on Kaggle's older CPU, right at the limit. The 26th-place team fitted five models into 999.7 MB at 0.39 times real time by moving to ONNX, and scored 0.06699 on the public board. That is better than our best ensemble.

## What we would do differently

1. **Ask before using a grey-area method,** and read the forum every day.
2. **Train the strongest model first, then shrink it.**
3. **Add model families, not copies.** One Whisper and one 1B omniASR model by the end of the first week.
4. **Build a larger validation set** with more speakers before tuning anything.
5. **Train a neural language model** and use it to choose between candidates.
6. **Keep one compliant system ready** from the first week, declared and measured.

## What held up

- Decoding submissions with the same int8 CPU code we validated with, so a validation score described the real system.
- Automatic stops on GPU runs. The six failed runs above ended after one epoch instead of three.
- A log of every experiment, which is what made this page possible.
