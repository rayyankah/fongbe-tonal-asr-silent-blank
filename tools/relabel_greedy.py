"""Fast GPU greedy pass of one trained model over Train_uncertain (or any csv) for tone relabelling.

fp16 forward, duration-bucketed batches, argmax CTC decode (no LM: the relabel only borrows the model's TONES on
syllables whose toneless form matches the human transcript, see tools/relabel_vote.py). Training targets only.
Writes <out>.shardII-of-NN.csv with columns: id, hyp (syllabified, scorer form), conf (mean max-prob over
non-blank frames), n_frames.
  CUDA_VISIBLE_DEVICES=0 python tools/relabel_greedy.py --model runs/s21_omni24_meta_f0 --csv /tmp/fon/data/unc.csv \
      --audio_root /tmp/fon/raw --out runs/relabel/s21_f0_greedy --shard 0/2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textnorm import decode_ids, load_vocab, output_to_submission_text  # noqa: E402
from train_ctc import BatchSet, make_batches, out_lengths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--audio_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch_seconds", type=float, default=480.0)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from infer_cpu import resolve_model_dir
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    md = resolve_model_dir(a.model)
    target = json.loads((md / "train_args.json").read_text())["target"]
    vocab = load_vocab(md / "vocab.json")
    inv = {v: k for k, v in vocab.items()}
    fe = AutoFeatureExtractor.from_pretrained(md)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCTC.from_pretrained(md, dtype=torch.float32).eval().to(dev)
    i, n = map(int, a.shard.split("/"))
    df = pd.read_csv(a.csv, dtype={"id": str}, keep_default_na=False)
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(10.0)
    df = df[df["path"].astype(bool)].iloc[i::n].reset_index(drop=True)
    if a.limit:
        df = df.iloc[: a.limit]
    # no clip is skipped: long clips land in small batches; an OOM batch is retried clip by clip
    durs = df["duration"].to_numpy()
    batches = make_batches(durs, a.batch_seconds, 0, 0, max_items=64)
    ds = BatchSet(df, batches, a.audio_root, fe, vocab, target, {})
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.num_workers,
                                     prefetch_factor=4 if a.num_workers else None)
    out = Path(a.out + f".shard{i:02d}-of-{n:02d}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"model {md} target {target} | {len(df)} clips, {df['duration'].sum() / 3600:.1f} h, {len(batches)} batches",
          flush=True)
    rows, t0 = [], time.time()
    with torch.inference_mode():
        for k, (inp, _, _, ids) in enumerate(dl):
            inp = {kk: v.to(dev, non_blocking=True) for kk, v in inp.items()}
            try:
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    logits = model(**inp).logits
            except torch.cuda.OutOfMemoryError:  # retry this batch one clip at a time
                torch.cuda.empty_cache()
                logits = None
            if logits is None:
                for j, uid in enumerate(ids):
                    one = {kk: v[j : j + 1] for kk, v in inp.items()}
                    try:
                        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                            lg = model(**one).logits
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        rows.append({"id": uid, "hyp": "", "conf": -1.0, "n_frames": 0})
                        continue
                    il = out_lengths(model, one["attention_mask"], lg.shape[1])
                    pr = lg[0, : il[0]].float().softmax(-1)
                    mx, am = pr.max(-1)
                    nb = am != 0
                    rows.append({"id": uid, "hyp": output_to_submission_text(decode_ids(am.tolist(), inv), target),
                                 "conf": round(float(mx[nb].mean()) if nb.any() else 0.0, 4), "n_frames": int(il[0])})
                continue
            il = out_lengths(model, inp["attention_mask"], logits.shape[1])
            pr = logits.float().softmax(-1)
            mx, am = pr.max(-1)
            mx, am = mx.cpu(), am.cpu()
            for j, uid in enumerate(ids):
                L = int(il[j])
                a_j, m_j = am[j, :L], mx[j, :L]
                nb = a_j != 0
                rows.append({"id": uid, "hyp": output_to_submission_text(decode_ids(a_j.tolist(), inv), target),
                             "conf": round(float(m_j[nb].mean()) if nb.any() else 0.0, 4), "n_frames": L})
            if k % 200 == 0:
                print(f"{k}/{len(batches)} batches, {len(rows)} clips, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows, columns=["id", "hyp", "conf", "n_frames"]).to_csv(out, index=False)
    (out.with_suffix(".json")).write_text(json.dumps({"lines": len(rows), "expected": len(df), "complete": len(rows) == len(df),
                                                      "model": str(md), "target": target,
                                                      "sec": round(time.time() - t0)}))
    print(f"done {len(rows)}/{len(df)} clips in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
