"""Frugal inference exactly as the organisers' reference machine will run it: CPU, ONE thread, int8, batch 1.

The leaderboard file MUST come from this script (same precision, same decoding).  The organisers re-run the code and
exclude a solution whose recomputed score differs from its leaderboard score (Barbados lesson: never mix precisions).

  python src/infer_cpu.py --model runs/e01 --export_int8                  # once: the shippable int8 artifact
  python src/infer_cpu.py --model runs/e01 --csv data/test.csv --audio_root data/raw --out runs/e01/test_cpu.csv
  # parallel on a many-core box: identical output, every process still single-threaded
  for S in 0 1 2 3; do python src/infer_cpu.py ... --shard $S/4 & done; wait
  python src/infer_cpu.py --merge --out runs/e01/test_cpu.csv --shards 4

--model accepts a run dir (uses best/ if present, else final/) or a model dir.
--budget_min stops cleanly and marks the shard incomplete; re-running the same command resumes where it stopped.
Prints RTF (decoding the audio file included, as on their box), end-to-end wall time (model load included),
peak RAM and the size of the weights.  Run the organisers' measure_frugality.py too: theirs is the one that counts.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio import load_audio  # noqa: E402
from textnorm import decode_ids, load_vocab, output_to_submission_text, to_plain  # noqa: E402

INT8_FILE = "model_int8.pt"
WEIGHTS = ("model.safetensors", "pytorch_model.bin")


class PeakRSS:
    def __init__(self):
        import psutil

        self.p, self.peak, self.run = psutil.Process(), 0, True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.run:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.05)

    def stop(self):
        self.run = False
        self.peak = max(self.peak, self.p.memory_info().rss)
        return self.peak / 2**20


def resolve_model_dir(p: str) -> Path:
    d = Path(p)
    if (d / "config.json").exists():
        return d
    for sub in ("best", "final"):  # a run dir: best/ (fold runs) else final/ (100%-data runs have no best/)
        if (d / sub / "config.json").exists():
            return d / sub
    sys.exit(f"no model in {d} (expected config.json, or a best/ or final/ subfolder)")


def artifact_is_fresh(md: Path, exclude: str | None = None) -> bool:
    art = md / INT8_FILE
    if not art.exists():
        return False
    meta = md / (INT8_FILE + ".json")
    if exclude is not None and (json.loads(meta.read_text()).get("exclude", "") if meta.exists() else "") != exclude:
        return False  # exported with other settings
    src = [md / w for w in WEIGHTS if (md / w).exists()]
    return not src or art.stat().st_mtime >= max(s.stat().st_mtime for s in src)


def load_fp32(md: Path):
    from transformers import AutoModelForCTC
    from torch.nn.utils import parametrize

    model = AutoModelForCTC.from_pretrained(md, dtype=torch.float32).eval()
    # bake weight-norm parametrizations (wav2vec2's positional conv) into plain weights: identical outputs, and the
    # module becomes picklable for the int8 artifact
    for m in model.modules():
        if parametrize.is_parametrized(m):
            for name in list(m.parametrizations.keys()):
                parametrize.remove_parametrizations(m, name, leave_parametrized=True)
    for m in model.modules():  # weight_norm leaves state-dict hooks (local closures): unpicklable, unused here
        for attr in ("_load_state_dict_pre_hooks", "_load_state_dict_post_hooks", "_state_dict_hooks", "_state_dict_pre_hooks"):
            if hasattr(m, attr):
                getattr(m, attr).clear()
    return model


def quantize(model, exclude: str = ""):
    """int8 dynamic quantisation of every nn.Linear except modules whose name matches the regex `exclude`
    (e.g. "lm_head" keeps the CTC output layer in fp32; "lm_head|encoder.layers.1[45]" also the last two layers)."""
    import re

    if not exclude:
        return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    rx = re.compile(exclude)
    names = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not rx.search(n)}
    from torch.ao.quantization import default_dynamic_qconfig

    return torch.ao.quantization.quantize_dynamic(model, {n: default_dynamic_qconfig for n in names}, dtype=torch.qint8)


def trim_memory():
    """Return freed heap pages to the OS (glibc malloc_trim; no-op elsewhere): lowers the peak RSS seen by the
    organisers' measure_frugality.py after the one-off allocations of model loading."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_model(md: Path, int8: bool, exclude: str = "", mmap: bool = False):
    """int8: prefer the exported artifact (loading fp32 then quantising peaks at ~3.5 GB for a 24-layer 300 M model).
    mmap: memory-map the artifact's storages instead of reading the whole file into RAM first."""
    from transformers import AutoFeatureExtractor

    fe = AutoFeatureExtractor.from_pretrained(md)
    if int8 and (md / INT8_FILE).exists():
        if artifact_is_fresh(md, exclude):
            kw = {"mmap": True} if mmap else {}
            return fe, torch.load(md / INT8_FILE, weights_only=False, **kw).eval(), "artifact"
        print(f"!! {md / INT8_FILE} is older than the weights or was exported with another --int8_exclude: "
              "ignoring it (re-export with --export_int8)")
    model = load_fp32(md)
    return fe, (quantize(model, exclude) if int8 else model), "quantised-on-load" if int8 else "fp32"


@torch.inference_mode()
def logprobs(model, fe, wav: np.ndarray, chunk_s: float) -> torch.Tensor:
    n = int(chunk_s * 16000) if chunk_s else max(len(wav), 1)
    outs = []
    for s in range(0, max(len(wav), 1), n):
        piece = wav[s : s + n]
        if len(piece) < 400:  # < 25 ms: nothing to read
            continue
        inp = fe([piece], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        lp = torch.log_softmax(model(**inp).logits[0].float(), -1)
        if outs:  # a blank frame between chunks: CTC must not merge a repeated token across the cut
            blank = torch.full((1, lp.shape[1]), -1e4)
            blank[0, 0] = 0.0
            outs.append(blank)
        outs.append(lp)
    if not outs:
        z = torch.full((1, model.config.vocab_size), -1e4)
        z[0, 0] = 0.0
        return z
    return torch.cat(outs)


def merge(out: str, n_expected: int | None):
    files = glob.glob(out + ".shard*-of-*.csv")
    sets: dict[int, list[str]] = {}
    for f in files:
        m = re.search(r"\.shard(\d+)-of-(\d+)\.csv$", f)
        if m:
            sets.setdefault(int(m.group(2)), []).append(f)
    if n_expected is None:
        if len(sets) != 1:
            sys.exit(f"shard files for several shard counts {sorted(sets)}: pass --shards N (stale files from an older run?)")
        n_expected = next(iter(sets))
    parts = sorted(sets.get(n_expected, []))
    if len(parts) != n_expected:
        sys.exit(f"only {len(parts)} of {n_expected} shards present: {parts}")
    st = [json.loads(Path(p[:-4] + ".json").read_text()) for p in parts]
    inc = [p for p, s in zip(parts, st) if not s.get("complete", False)]
    if inc:
        sys.exit(f"incomplete shards (budget stop): {inc}; re-run them to resume")
    df = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts])
    if df["id"].duplicated().any():
        sys.exit("duplicated ids across shards")
    df.to_csv(out, index=False)
    audio = sum(s["audio_s"] for s in st)
    proc = sum(s["proc_s"] for s in st)
    summary = {"lines": len(df), "rtf": proc / max(audio, 1e-9), "max_peak_ram_mb": max(s["peak_ram_mb"] for s in st),
               "weights_mb": st[0]["weights_mb"], "load_mode": st[0].get("load_mode"), "shards": n_expected}
    Path(out[:-4] + ".json").write_text(json.dumps(summary, indent=1))
    print(f"merged {n_expected} shards, {len(df)} lines -> {out}; overall RTF {summary['rtf']:.3f}, "
          f"max peak RAM {summary['max_peak_ram_mb']:.0f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="a run dir (best/ else final/) or a model dir")
    ap.add_argument("--csv", default="data/test.csv")
    ap.add_argument("--audio_root", "--root", dest="audio_root", default="data/raw")
    ap.add_argument("--out", "--output", dest="out", default="")
    ap.add_argument("--no_int8", action="store_true")
    ap.add_argument("--chunk_s", type=float, default=30.0, help="split longer audio into chunks of this length")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--shards", type=int, default=None, help="with --merge: the expected shard count")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget_min", type=float, default=0, help="stop cleanly after N minutes; re-run to resume")
    ap.add_argument("--nbest_out", default="", help="with --lm: also write the N-best list (jsonl, per shard) for MBR")
    ap.add_argument("--nbest_n", type=int, default=8)
    ap.add_argument("--save_logprobs", default="", help="dir: save per-utterance log-probs (.npy) for ensembling")
    ap.add_argument("--merge", action="store_true", help="merge <out>.shardXX-of-NN.csv into <out>")
    ap.add_argument("--export_int8", action="store_true", help="write <model>/model_int8.pt (the shippable artifact)")
    ap.add_argument("--int8_exclude", default="", help='regex of Linear modules kept in fp32, e.g. "lm_head"')
    ap.add_argument("--mmap", action="store_true", help="memory-map the int8 artifact when loading (lower peak RAM)")
    ap.add_argument("--trim", action="store_true", help="malloc_trim after loading the model and the LM (lower peak RAM)")
    ap.add_argument("--lm", default="", help="n-gram LM (src/ngram_lm.py .pkl.gz): CTC beam search instead of greedy")
    ap.add_argument("--lm_alpha", type=float, default=0.8)
    ap.add_argument("--lm_beta", type=float, default=2.0)
    ap.add_argument("--beam", type=int, default=64)  # 64 > 32 by 0.5% on val0 (both halves); 128 = 64
    a = ap.parse_args()
    t_start = time.perf_counter()

    if a.merge:
        return merge(a.out, a.shards)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    md = resolve_model_dir(a.model)

    if a.export_int8:
        if artifact_is_fresh(md, a.int8_exclude):
            print(f"{md / INT8_FILE} is up to date")
        else:
            torch.save(quantize(load_fp32(md), a.int8_exclude), md / INT8_FILE)
            (md / (INT8_FILE + ".json")).write_text(json.dumps({"exclude": a.int8_exclude}))
        print(f"-> {md / INT8_FILE}  {(md / INT8_FILE).stat().st_size / 2**20:.0f} MB")
        return

    i, n = map(int, a.shard.split("/"))
    targs = json.loads((md / "train_args.json").read_text())
    vocab = load_vocab(md / "vocab.json")
    inv = {v: k for k, v in vocab.items()}
    dst = a.out if n == 1 else f"{a.out}.shard{i:02d}-of-{n:02d}.csv"
    dst_json = Path(dst[:-4] + ".json")
    done_rows, prev = [], {}
    if Path(dst).exists() and dst_json.exists():
        prev = json.loads(dst_json.read_text())
        if not prev.get("complete", True) and prev.get("model") == str(md) and prev.get("lm", "") == a.lm:
            done_rows = pd.read_csv(dst, dtype=str, keep_default_na=False).to_dict("records")
            print(f"resuming: {len(done_rows)} lines already done")
    mem = PeakRSS()
    fe, model, mode = load_model(md, not a.no_int8, a.int8_exclude, a.mmap)
    if a.trim:
        trim_memory()
    decoder = None
    if a.lm:  # loaded inside the timed / RAM-tracked part: it counts in the frugality numbers
        from lm_decode import build_decoder, clean
        from ngram_lm import NgramLM

        decoder = build_decoder(vocab, NgramLM.load(a.lm), a.lm_alpha, a.lm_beta)
        if a.trim:
            trim_memory()
    t_loaded = time.perf_counter()
    df = pd.read_csv(a.csv, dtype={"id": str}, keep_default_na=False)
    if "path" not in df.columns and "audio_path" in df.columns:  # the organisers' format (measure_frugality.py)
        df = df.rename(columns={"audio_path": "path"})
    df = df.iloc[i::n]
    if a.limit:
        df = df.iloc[: a.limit]
    have = {r["id"] for r in done_rows}
    todo = df[~df["id"].isin(have)]
    rows = list(done_rows)
    audio_s, proc_s = prev.get("audio_s", 0.0) if done_rows else 0.0, prev.get("proc_s", 0.0) if done_rows else 0.0
    if a.save_logprobs:
        Path(a.save_logprobs).mkdir(parents=True, exist_ok=True)
    nb_fh = None
    if a.nbest_out and decoder is not None:
        nb_path = a.nbest_out if n == 1 else f"{a.nbest_out}.shard{i:02d}-of-{n:02d}.jsonl"
        nb_fh = open(nb_path, "a" if done_rows else "w", encoding="utf-8")
    complete = True
    for k, (uid, p) in enumerate(zip(todo["id"], todo["path"])):
        if a.budget_min and (time.perf_counter() - t_start) / 60 > a.budget_min:
            complete = False
            print(f"budget reached after {k} lines: stopping (re-run the same command to resume)")
            break
        t = time.perf_counter()
        wav = load_audio(str(Path(a.audio_root) / p)) if p else np.zeros(0, np.float32)
        lp = logprobs(model, fe, wav, a.chunk_s)
        if decoder is not None and nb_fh is not None:  # decode() == decode_beams()[0][0]: same top-1, plus the N-best
            beams = decoder.decode_beams(lp.numpy().astype(np.float32), beam_width=a.beam)
            raw = " ".join(clean(beams[0][0]).split())
            hyps, seen = [], set()
            for bm in beams:
                h = output_to_submission_text(" ".join(clean(bm[0]).split()), targs["target"])
                if h not in seen:
                    seen.add(h)
                    hyps.append([h, float(bm[-1])])
                if len(hyps) >= a.nbest_n:
                    break
            nb_fh.write(json.dumps({"id": uid, "hyps": hyps}, ensure_ascii=False) + chr(10))
        elif decoder is not None:
            raw = " ".join(clean(decoder.decode(lp.numpy().astype(np.float32), beam_width=a.beam)).split())
        else:
            raw = decode_ids(lp.argmax(-1).tolist(), inv)
        proc_s += time.perf_counter() - t  # file decoding + resampling + model + CTC decoding
        audio_s += len(wav) / 16000
        if a.save_logprobs:
            np.save(Path(a.save_logprobs) / f"{uid}.npy", lp.numpy().astype(np.float16))
        rows.append({"id": uid, "transcription": to_plain(raw, targs["target"]),
                     "text": output_to_submission_text(raw, targs["target"]), "raw_pred": raw})
        if k % 200 == 0:
            print(f"{k}/{len(todo)} RTF so far {proc_s / max(audio_s, 1e-9):.3f}", flush=True)
    peak = mem.stop()
    if nb_fh is not None:
        nb_fh.close()
    wall = time.perf_counter() - t_start
    if mode == "artifact":
        size_mb = (md / INT8_FILE).stat().st_size / 2**20
    else:  # serialised size (measured after the RAM tracker stopped, so it cannot inflate the peak)
        import io

        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        size_mb = buf.tell() / 2**20
    stats = {"lines": len(rows), "complete": complete, "audio_s": audio_s, "proc_s": proc_s,
             "rtf": proc_s / max(audio_s, 1e-9), "load_s": t_loaded - t_start, "wall_s": wall,
             "rtf_wall": wall / max(audio_s, 1e-9), "peak_ram_mb": peak, "weights_mb": size_mb, "load_mode": mode,
             "int8": not a.no_int8, "int8_exclude": a.int8_exclude, "model": str(md), "chunk_s": a.chunk_s,
             "lm": a.lm, "lm_alpha": a.lm_alpha, "lm_beta": a.lm_beta, "beam": a.beam,
             "lm_mb": Path(a.lm).stat().st_size / 2**20 if a.lm else 0.0}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    # id, transcription first: the format score.py and measure_frugality.py read; text = syllabified (submission)
    pd.DataFrame(rows, columns=["id", "transcription", "text", "raw_pred"]).to_csv(dst, index=False)
    dst_json.write_text(json.dumps(stats, indent=1))
    ok = lambda c: "OK" if c else "OVER LIMIT"  # noqa: E731
    print(f"-> {dst} ({'complete' if complete else 'INCOMPLETE'}, {len(rows)} lines, load mode {mode})\n"
          f"RTF {stats['rtf']:.3f} ({ok(stats['rtf'] <= 1)}; aim <= 0.7), wall RTF incl. model load "
          f"{stats['rtf_wall']:.3f}, peak RAM {peak:.0f} MB ({ok(peak <= 2048)}), weights {size_mb:.0f} MB "
          f"({ok(size_mb <= 1000)})")


if __name__ == "__main__":
    main()
