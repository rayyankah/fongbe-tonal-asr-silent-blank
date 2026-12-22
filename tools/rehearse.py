"""End-to-end rehearsal on synthetic audio with a tiny random wav2vec2 (no download, a few minutes on a laptop).

Catches code bugs before any Kaggle GPU hour is spent (Barbados lesson 9).  It does NOT catch hardware or
environment problems (T4 dtype, missing packages on Kaggle): the Kaggle notebook has its own pre-flight cell.

  python tools/rehearse.py            # builds runs/rehearsal/, runs every stage, prints PASS/FAIL per stage
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs" / "rehearsal"
PY = sys.executable
SYL = ["ma", "wu", "ɖo", "gbɛ", "mɛ", "un", "nɔ", "ɖu", "nu", "kpan", "xwe", "tɔn", "bo", "yi", "a", "e"]
TONES = ["", "́", "̀", "̌"]


def synth(rng):
    """Text of 2-5 words; each character becomes a 60 ms tone at its own frequency (+ noise)."""
    import unicodedata

    words = []
    for _ in range(rng.integers(2, 6)):
        w = ""
        for _ in range(rng.integers(1, 3)):
            s = SYL[rng.integers(len(SYL))]
            t = TONES[rng.integers(len(TONES))]
            v = max(i for i, c in enumerate(s) if c in "aeiouɛɔ")
            w += s[: v + 1] + t + s[v + 1 :]
        words.append(unicodedata.normalize("NFC", w))
    text = " ".join(words)
    sig = []
    for c in unicodedata.normalize("NFD", text):
        f = 200 + (ord(c) % 97) * 35
        tt = np.arange(int(0.06 * 16000)) / 16000
        sig.append(0.5 * np.sin(2 * np.pi * f * tt))
    wav = np.concatenate(sig + [np.zeros(1600)]) + rng.normal(0, 0.02, sum(map(len, sig)) + 1600)
    return text.capitalize(), wav.astype(np.float32)


def run(name, cmd):
    print(f"\n=== {name}: {' '.join(map(str, cmd))}", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env)
    print(f"=== {name}: {'PASS' if r.returncode == 0 else 'FAIL'}", flush=True)
    if r.returncode:
        sys.exit(1)


def main():
    import soundfile as sf
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    raw = R / "raw"
    (raw / "audio").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, trows = [], []
    for i in range(240):
        text, wav = synth(rng)
        sf.write(raw / "audio" / f"utt{i:04d}.wav", wav, 16000)
        if i < 200:
            rows.append({"ID": f"utt{i:04d}", "audio_path": f"audio/utt{i:04d}.wav", "transcription": text,
                         "source": ["validated", "uncertain_tone", "bible"][i % 3], "speaker_id": f"s{i % 17}"})
        else:
            trows.append({"ID": f"utt{i:04d}", "audio_path": f"audio/utt{i:04d}.wav"})
    pd.DataFrame(rows).to_csv(raw / "Train.csv", index=False)
    pd.DataFrame(trows).to_csv(raw / "Test.csv", index=False)
    pd.DataFrame({"ID": [r["ID"] for r in trows], "Target": ""}).to_csv(raw / "SampleSubmission.csv", index=False)

    base = R / "tiny_base"
    cfg = Wav2Vec2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                         conv_dim=(32,) * 7, feat_extract_norm="layer", do_stable_layer_norm=True,
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, vocab_size=8,
                         mask_time_prob=0.0)
    torch.manual_seed(0)
    Wav2Vec2ForCTC(cfg).save_pretrained(base)
    Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True,
                             return_attention_mask=True).save_pretrained(base)

    data = R / "data"
    run("syllabify selftest", [PY, "src/syllabify.py", "--selftest"])
    run("prep_data", [PY, "src/prep_data.py", "--raw", raw, "--out", data])
    run("make_folds", [PY, "src/make_folds.py", "--train", data / "train.csv", "--out", data / "folds.csv"])
    common = [PY, "src/train_ctc.py", "--train_csv", data / "train.csv", "--folds", data / "folds.csv",
              "--val_fold", "0", "--audio_root", raw, "--base", base, "--batch_seconds", "12", "--lr", "3e-3",
              "--num_workers", "2", "--config", "{\"num_hidden_layers\": 1}", "--group_weights", "validated=1,uncertain_tone=0.5,bible=0.7"]
    # GPU-waste guard: a run that cannot learn (lr 0 -> blank output) must ABORT at the probe with exit code 3
    out = R / "run_guard"
    cmd = common + ["--target", "nfd", "--out", out, "--epochs", "30", "--lr", "0", "--probe_steps", "3"]
    print(f"\n=== guard (lr 0 must abort): {' '.join(map(str, cmd))}", flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
    st = (out / "status.json").read_text(encoding="utf-8") if (out / "status.json").exists() else ""
    ok = r.returncode == 3 and "not learning" in st
    print(f"=== guard (lr 0 must abort): {'PASS' if ok else 'FAIL'} (rc {r.returncode}, status {st[:200]})", flush=True)
    if not ok:
        sys.exit(1)
    for tgt in os.environ.get("REH_TARGETS", "nfd,syl").split(","):
        out = R / f"run_{tgt}"
        # session 1 stops at a tiny budget (simulates the 12 h wall), session 2 resumes from the checkpoint
        run(f"train {tgt} session 1", common + ["--target", tgt, "--out", out, "--epochs", "30",
                                                 "--budget_min", "0.6", "--eval_reserve_min", "0"])
        run(f"train {tgt} session 2 (resume)", common + ["--target", tgt, "--out", out, "--epochs", "30", "--resume",
                                                                  "--probe_steps", "150"])  # probe must PASS here
        run(f"export int8 {tgt}", [PY, "src/infer_cpu.py", "--model", out / "best", "--export_int8"])
        run(f"infer_cpu {tgt} (int8, 1 thread, 2 shards)",
            [PY, "src/infer_cpu.py", "--model", out / "best", "--csv", data / "train.csv", "--audio_root", raw,
             "--out", out / "train_pred.csv", "--shard", "0/2"])
        run(f"infer_cpu {tgt} shard 2", [PY, "src/infer_cpu.py", "--model", out / "best", "--csv", data / "train.csv",
                                         "--audio_root", raw, "--out", out / "train_pred.csv", "--shard", "1/2"])
        run("merge", [PY, "src/infer_cpu.py", "--merge", "--out", out / "train_pred.csv"])
        run("metric", [PY, "src/metric.py", "--ref", data / "train.csv", "--hyp", out / "train_pred.csv"])
        # n-gram LM + CTC beam search inside the frugal inference (same process, counted in RTF / RAM)
        run(f"ngram LM {tgt}", [PY, "src/ngram_lm.py", "build", "--train_csv", data / "train.csv", "--folds",
                                data / "folds.csv", "--val_fold", "0", "--groups", "", "--target", tgt, "--order", "3",
                                "--out", out / "lm3.pkl.gz"])
        run(f"ngram LM check {tgt}", [PY, "src/ngram_lm.py", "check", out / "lm3.pkl.gz"])
        run(f"infer_cpu {tgt} + LM beam", [PY, "src/infer_cpu.py", "--model", out / "best", "--csv", data / "train.csv",
                                           "--audio_root", raw, "--out", out / "train_pred_lm.csv", "--lm",
                                           out / "lm3.pkl.gz", "--beam", "8"])
        run("metric (LM)", [PY, "src/metric.py", "--ref", data / "train.csv", "--hyp", out / "train_pred_lm.csv"])
        # s21 CPU path: saved log-probs -> alpha/beta tune -> N-best; ckpt -> model rebuild
        run(f"save logprobs {tgt}", [PY, "src/infer_cpu.py", "--model", out / "best", "--csv", data / "val0_cpu.csv",
                                     "--audio_root", raw, "--out", out / "val_greedy.csv", "--save_logprobs", out / "lp"])
        run(f"lm_decode tune {tgt}", [PY, "src/lm_decode.py", "tune", "--lp_dir", out / "lp", "--vocab", out / "best" / "vocab.json",
                                      "--ref", data / "val0_cpu.csv", "--lm", out / "lm3.pkl.gz", "--target", tgt,
                                      "--alphas", "0.3,0.8", "--betas", "0,1", "--beam", "8", "--out_json", out / "tune.json"])
        run(f"lm_decode nbest {tgt}", [PY, "src/lm_decode.py", "nbest", "--lp_dir", out / "lp", "--vocab", out / "best" / "vocab.json",
                                       "--lm", out / "lm3.pkl.gz", "--target", tgt, "--alpha", "0.8", "--beta", "1", "--beam", "8",
                                       "--n", "4", "--out", out / "nbest_val.jsonl"])
        run(f"infer + nbest_out + save_logprobs {tgt}", [PY, "src/infer_cpu.py", "--model", out / "best", "--csv", data / "test.csv",
                    "--audio_root", raw, "--out", out / "test_lm.csv", "--shard", "0/2", "--lm", out / "lm3.pkl.gz",
                    "--beam", "8", "--nbest_out", out / "nbest_test", "--save_logprobs", out / "lp_test"])
        run("test predictions", [PY, "src/infer_cpu.py", "--model", out / "best", "--csv", data / "test.csv",
                                 "--audio_root", raw, "--out", out / "test_pred.csv"])
        run("check_submission", [PY, "src/check_submission.py", "--pred", out / "test_pred.csv", "--sample",
                                 raw / "SampleSubmission.csv", "--out", out / "submission.csv", "--fill_empty", "a",
                                 "--allow_provisional"])
    print("\nREHEARSAL PASSED")


if __name__ == "__main__":
    main()
