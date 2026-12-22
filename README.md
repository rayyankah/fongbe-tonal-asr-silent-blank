# Fongbe tonal speech recognition

Team **Silent Blank**'s code for the [BENIN Fongbe Tonal ASR Challenge](https://zindi.world/competitions/frugal-tonal-asr-challenge-for-fongbe) on Zindi (20 November to 14 December 2026). The task is to transcribe spoken Fongbe, a tonal language of southern Benin, with every tone mark correct.

We finished **50th of 420 ranked entries**. We did not win, and this repo is as much about why as about the code: see [What went wrong](docs/POSTMORTEM.md).

| | Public | Private |
|---|---|---|
| Final leaderboard entry | 0.070330 (48th) | **0.071730 (50th)** |
| Our rules-clean ensemble | 0.072182 | not known |
| 1st place | 0.057546 | 0.056798 |
| 10th place (private ranking) | 0.063498 | 0.065746 |

Scores are weighted syllable error rates, so lower is better. Rankings are as shown on 22 December 2026, with code review still open.

> **Read this before quoting our rank.** Our leaderboard entry includes models trained on pseudo-labels of the test audio. The organisers ruled that out on 4 December, and we kept using those models in submissions until 10 December. The clean ensemble in the second row uses none of them. The code for that step is not in this repo.

![Private leaderboard scores, top 100](docs/img/leaderboard.svg)

## How it works

1. **Acoustic models.** Two families of pretrained encoders, fine-tuned with CTC: w2v-BERT 2.0 (12 and 18 layers) and Meta's omniASR-CTC-300M-v2 (16 and 24 layers).
2. **Output units.** w2v-BERT predicts whole tone-marked syllables, about 1,800 classes. omniASR predicts characters.
3. **Language model.** A Kneser-Ney n-gram model written in plain Python, used in the beam search: 6-gram over syllables or 4-gram over words.
4. **Combination.** Minimum Bayes risk (MBR) voting over each model's 8 best guesses, using syllable edit distance.
5. **Inference.** int8 weights, one CPU thread, batch size 1.

## What worked

| Change | Effect | Measured on |
|---|---|---|
| Adding an n-gram language model to the first baseline | −20% error | validation, original metric |
| 18 instead of 12 w2v-BERT layers | 0.1006 → 0.0922 | validation, greedy |
| Syllable units instead of characters on w2v-BERT 12 L | −13% error | validation, greedy, original metric |
| Voting over two different model families | 0.0924 → 0.0878 | validation |
| 10 epochs instead of 5 on omniASR 24 L | 0.1182 → 0.1084 | validation, greedy |

The organisers changed the metric on 25 November. "Original metric" rows are relative gains under the first version.

All experiments, including the ones that failed, are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Repository layout

```
src/       training, CPU inference, language model, metric, data preparation
tools/     ensembling, rescoring, relabelling, validation statistics, notebook builder, smoke test
configs/   13 run recipes, numbered in the order we used them
docs/      post-mortem and experiment log
```

## Running it

The competition data is confidential and is **not** here. Neither are model weights, predictions or the organisers' scoring scripts. You need your own access to the gated dataset `JaimeMaLangue/JML-Hackathon-fon-asr-data` on Hugging Face.

```bash
pip install -r requirements.txt
pip install --no-deps pyctcdecode==0.5.0 pygtrie     # it pins an old numpy, hence --no-deps

# copy the organisers' scripts from your own download (needed by everything below)
python tools/install_official.py --src data/raw

# optional: run the whole pipeline on synthetic audio with a tiny model, no GPU or real data needed
python tools/rehearse.py

python src/prep_data.py --raw data/raw --out data
python src/make_folds.py --train data/train.csv --out data/folds.csv
```

Train, for example, the 18-layer w2v-BERT model that was our best single system:

```bash
python src/train_ctc.py --train_csv data/train.csv --folds data/folds.csv --val_fold 0 --audio_root data/raw \
  --base facebook/w2v-bert-2.0 --target sylu --groups reliable,religious --epochs 6 --lr 1e-4 \
  --batch_seconds 160 --freeze_fe 0 --grad_ckpt --speed_perturb 0.1 --out runs/w18 \
  --config '{"num_hidden_layers":18,"add_adapter":true,"mask_time_prob":0.1,"mask_time_length":10,"mask_feature_prob":0.05,"mask_feature_length":64,"layerdrop":0.0,"ctc_zero_infinity":true}'
```

Build the language model, export to int8 and decode on the CPU:

```bash
python src/ngram_lm.py build --train_csv data/train.csv --folds data/folds.csv --val_fold 0 \
  --groups reliable,religious --target sylu --order 6 --compact --out runs/lm.pkl.gz
python src/infer_cpu.py --model runs/w18 --export_int8 --int8_exclude lm_head
python src/infer_cpu.py --model runs/w18 --int8_exclude lm_head --csv data/test.csv --audio_root data/raw \
  --lm runs/lm.pkl.gz --lm_alpha 0.5 --lm_beta 2 --beam 64 --nbest_out runs/w18/nbest.jsonl --out runs/w18/test.csv
```

Combine several models with `tools/mbr_fast.py`.

We trained on Kaggle GPUs. `tools/make_notebook.py` turns a file from `configs/` into a self-contained notebook with a time budget, checkpoint resume and an automatic stop when a run falls behind its reference:

```bash
KAGGLE_USERNAME=<you> python tools/make_notebook.py configs/08_w2vbert_18L_vs_24L.json
```

Configs that continue an earlier model name the notebook they load it from, so run the numbers in order.

## Team

Silent Blank: [@rayyankah](https://github.com/rayyankah) and [@ahammadshawki8](https://github.com/ahammadshawki8).

## Credits and licence

Data and task: J'aime Ma Langue (MTDI, ASIN and IIDiA, Benin) and Zindi. Pretrained models: [w2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0) (MIT), [omniASR-CTC-300M-v2](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2) (Apache-2.0) and [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (Apache-2.0).

Our code is under the [MIT licence](LICENSE). It does not cover the competition data, the organisers' scripts or the pretrained models.
