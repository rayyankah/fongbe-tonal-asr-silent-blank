"""CTC fine-tuning of a pretrained speech encoder (wav2vec2 / XLS-R / MMS / w2v-BERT 2.0 / HuBERT ...).

Built on the Barbados lessons:
  * fp16 autocast on T4 (no bf16 there: it is emulated and ~10x slower); bf16 only on compute capability >= 8.
  * time budget: training stops in time to evaluate + save inside one 12 h Kaggle session (--budget_min).
  * resumable: a checkpoint every --ckpt_every_min minutes and at the budget; --resume continues mid-epoch.
  * the batch order is a pure function of (seed, epoch): no stateful sampler (DataLoader workers call __iter__ twice).
  * the fold is scored with the exact metric after every epoch; best/ keeps the best epoch, final/ the last one.

  python src/train_ctc.py --train_csv data/train.csv --folds data/folds.csv --val_fold 0 --audio_root data/raw \
      --base facebook/wav2vec2-xls-r-300m --target nfd --epochs 10 --out runs/e01
  --val_fold -1  = train on 100% (no scoring), for the final model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio import load_audio  # noqa: E402
from metric import score as metric_score  # noqa: E402
from textnorm import build_vocab, decode_ids, encode, load_vocab, output_to_submission_text, save_vocab, to_target  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make_batches(durs: np.ndarray, batch_seconds: float, seed: int, epoch: int, max_items: int = 64):
    """Duration-bucketed batches; padding-aware (len(batch) * longest <= batch_seconds)."""
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(durs)))
    rng.shuffle(idx)
    chunk = 2000  # sort inside random chunks: little padding, still random
    batches = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s : s + chunk], key=lambda i: durs[i])
        cur, longest = [], 0.0
        for i in part:
            nl = max(longest, durs[i])
            if cur and (nl * (len(cur) + 1) > batch_seconds or len(cur) >= max_items):
                batches.append(cur)
                cur, nl = [], durs[i]
            cur.append(i)
            longest = nl
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


class BatchSet(torch.utils.data.Dataset):
    def __init__(self, df, batches, audio_root, fe, vocab, target, weights, speed_perturb=0.0, seed=0):
        self.df, self.batches, self.root, self.fe = df, batches, Path(audio_root), fe
        self.vocab, self.target, self.weights = vocab, target, weights
        self.speed_perturb, self.seed = speed_perturb, seed

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, b):
        rows = self.df.iloc[self.batches[b]]
        wavs = []
        rng = np.random.default_rng(self.seed * 7919 + b)
        for p in rows["path"]:
            w = load_audio(str(self.root / p))
            if self.speed_perturb and rng.random() < 0.5:
                f = 1 + rng.uniform(-self.speed_perturb, self.speed_perturb)
                n = int(len(w) / f)
                w = np.interp(np.linspace(0, len(w) - 1, n), np.arange(len(w)), w).astype(np.float32)
            wavs.append(w)
        inp = self.fe(wavs, sampling_rate=16000, padding=True, return_tensors="pt", return_attention_mask=True)
        labels = [encode(t, self.vocab) for t in rows["_tgt"]] if "_tgt" in rows else None
        w = torch.tensor([self.weights.get(g, 1.0) for g in rows["group"]], dtype=torch.float32) if "group" in rows else None
        return dict(inp), labels, w, rows["id"].tolist()


def out_lengths(model, attn: torch.Tensor, T: int) -> torch.Tensor:
    lens = attn.sum(-1)
    fn = getattr(model, "_get_feat_extract_output_lengths", None)
    try:
        if fn is not None:
            return fn(lens).clamp(max=T).long()
    except TypeError:
        pass
    return torch.full_like(lens, T)


def ctc_loss(model, logits, attn, labels, weights):
    lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # T,B,V
    T = lp.shape[0]
    il = out_lengths(model, attn, T)
    tl = torch.tensor([len(l) for l in labels], dtype=torch.long)
    flat = torch.tensor([i for l in labels for i in l], dtype=torch.long)
    loss = F.ctc_loss(lp, flat, il.cpu(), tl, blank=0, reduction="none", zero_infinity=True)
    loss = loss / tl.clamp(min=1).to(loss.device)
    w = weights.to(loss.device) if weights is not None else torch.ones_like(loss)
    if float(w.sum()) == 0.0:  # a batch made only of zero-weight tiers: no signal (0/0 would be NaN)
        return (loss * 0.0).sum()
    return (loss * w).sum() / w.sum()


@torch.no_grad()
def evaluate(model, df, audio_root, fe, vocab, target, device, dtype, batch_seconds, max_lines=0):
    model.eval()
    inv = {v: k for k, v in vocab.items()}
    d = df if not max_lines or max_lines >= len(df) else df.sample(n=max_lines, random_state=0).reset_index(drop=True)
    batches = make_batches(d["duration"].to_numpy(), batch_seconds, 0, 0)
    ds = BatchSet(d, batches, audio_root, fe, vocab, target, {})
    preds = {}
    for b in range(len(ds)):
        inp, _, _, ids = ds[b]
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            logits = model(**inp).logits
        il = out_lengths(model, inp["attention_mask"], logits.shape[1])
        am = logits.argmax(-1).cpu()
        for j, i in enumerate(ids):
            preds[i] = decode_ids(am[j, : il[j]].tolist(), inv)
    model.train()
    hyp = [output_to_submission_text(preds[i], target) for i in d["id"]]
    ref = [output_to_submission_text(t, "nfc") for t in d["text"]]  # reference: syllabify(raw text)
    s = metric_score(ref, hyp, already_syl=True)
    out = pd.DataFrame({"id": d["id"], "raw_pred": [preds[i] for i in d["id"]], "text": hyp})
    by_group = {}
    if "group" in d:
        for g, sub in d.assign(_h=hyp, _r=ref).groupby("group"):
            by_group[g] = round(metric_score(sub["_r"].tolist(), sub["_h"].tolist(), already_syl=True), 5)
    return s, by_group, out


def ck_exists(out: Path) -> bool:
    return (out / "ckpt" / "last.pt").exists()


def save_model(model, fe, vocab, args, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    stale = path / "model_int8.pt"  # an int8 export of an OLDER model in this dir must never be used
    if stale.exists():
        stale.unlink()
    if sum(p.numel() for p in model.parameters()) > 600e6:  # 1B: fp16 on disk (3.9 -> 2 GB; 20 GB output cap)
        sd = {k: v.detach().to("cpu", torch.float16 if v.is_floating_point() else v.dtype) for k, v in model.state_dict().items()}
        model.save_pretrained(path, state_dict=sd, safe_serialization=True)
    else:
        model.save_pretrained(path, safe_serialization=True)
    fe.save_pretrained(path)
    save_vocab(vocab, path / "vocab.json")
    (path / "train_args.json").write_text(json.dumps(vars(args), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="data/train.csv")
    ap.add_argument("--folds", default="data/folds.csv")
    ap.add_argument("--val_fold", type=int, default=0, help="-1 = 100%% data, no scoring")
    ap.add_argument("--audio_root", default="data/raw")
    ap.add_argument("--base", default="facebook/wav2vec2-xls-r-300m")
    ap.add_argument("--init_from", default="", help="continue from one of our own saved models (best/ or final/)")
    ap.add_argument("--target", default="nfd", choices=["nfc", "nfd", "syl", "sylu"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.08, help="share of total steps")
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--batch_seconds", type=float, default=200.0, help="padded audio seconds per batch")
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_seconds", type=float, default=25.0, help="drop longer training clips")
    ap.add_argument("--min_seconds", type=float, default=0.5)
    ap.add_argument("--group_weights", default="", help='loss weight per quality group, e.g. "validated=1,uncertain=0.5"')
    ap.add_argument("--groups", default="", help="train only on these groups (comma list); empty = all")
    ap.add_argument("--speed_perturb", type=float, default=0.0, help="e.g. 0.1 = random speed 0.9-1.1 on half the clips")
    ap.add_argument("--config", default="{}", help='JSON config overrides, e.g. {"mask_time_prob":0.05,"layerdrop":0.05}')
    ap.add_argument("--head_init", default="", choices=["", "base"],
                    help="base: copy the base model's own CTC head rows into our vocab (omniASR, all 24 layers, target nfc)")
    ap.add_argument("--freeze_fe", type=int, default=1, help="freeze the CNN feature encoder (wav2vec2-type models)")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (big models / long clips on a T4)")
    ap.add_argument("--budget_min", type=float, default=0, help="stop training after this many minutes (0 = none)")
    ap.add_argument("--eval_reserve_min", type=float, default=20)
    ap.add_argument("--ckpt_every_min", type=float, default=60)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adamw8bit"], help="adamw8bit = bitsandbytes (1B on a T4)")
    ap.add_argument("--freeze_layers", type=int, default=0, help="freeze the first N transformer layers (+ projection)")
    ap.add_argument("--stop_if_exists", default="", help="stop (checkpoint + exit) as soon as this file exists, "
                    "e.g. the GATE_FAILED marker of the fold-0 twin run")
    ap.add_argument("--gate", default="",
                    help="stop early if val misses a target, e.g. '1:0.140,2:0.118' = stop after epoch 1 if val > 0.140 ...")
    ap.add_argument("--keep_last_epochs", type=int, default=0, help="save fp16 weights of the last N epochs (averaging)")
    ap.add_argument("--eval_max_lines", type=int, default=3000, help="per-epoch GPU eval on a fixed random sample of the fold (0 = all)")
    ap.add_argument("--max_train", type=int, default=0, help="debug: use only N training clips")
    ap.add_argument("--probe_steps", type=int, default=3000,
                    help="GPU-waste guard (keep it AFTER the LR warmup: e01 was still on the blank plateau at step 1000, learning by 1500): at this optimizer step, eval 200 val lines and ABORT if the model still "
                         "outputs (almost) only blanks or is no better than an empty output (0 = off)")
    ap.add_argument("--probe_lines", type=int, default=200)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"],
                    help="auto: bf16 if compute capability >= 8 else fp16 (T4). fp16 on a newer GPU rehearses the T4 path")
    args = ap.parse_args()
    gates = {int(k): float(v) for k, v in (p.split(":") for p in args.gate.split(",") if p.strip())}

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc = torch.cuda.get_device_capability() if device.type == "cuda" else (0, 0)
    dtype = {"auto": torch.bfloat16 if cc[0] >= 8 else torch.float16, "fp16": torch.float16,
             "bf16": torch.bfloat16}[args.dtype]
    log(f"device {device} cc {cc} -> autocast {dtype}" + (" (forced)" if args.dtype != "auto" else ""))

    df = pd.read_csv(args.train_csv, dtype={"id": str, "group": str, "speaker": str, "text": str}, keep_default_na=False)
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    n_nan = int(df["duration"].isna().sum())
    if n_nan:
        log(f"!! {n_nan} clips have no duration (unreadable at prep): dropped from training, "
            f"set to the median for scoring (else they would all land in one huge batch)")
    if args.val_fold >= 0:
        folds = pd.read_csv(args.folds, dtype={"id": str})
        df = df.merge(folds, on="id", how="left")
        val = df[df["fold"] == args.val_fold].reset_index(drop=True)
        val["duration"] = val["duration"].fillna(df["duration"].median())
        val = val[val["path"].astype(bool)].reset_index(drop=True)
        tr = df[df["fold"] != args.val_fold].reset_index(drop=True)
    else:
        val, tr = df.iloc[:0], df
    if args.groups:
        tr = tr[tr["group"].isin(args.groups.split(","))].reset_index(drop=True)
    n0 = len(tr)
    tr = tr[(tr["duration"] >= args.min_seconds) & (tr["duration"] <= args.max_seconds) & tr["path"].astype(bool)]
    log(f"kept {len(tr)}/{n0} training clips ({args.min_seconds}-{args.max_seconds} s, audio present)")
    if args.max_train:
        tr = tr.sample(n=min(args.max_train, len(tr)), random_state=args.seed)
    tr = tr.reset_index(drop=True)
    tr["_tgt"] = [to_target(t, args.target) for t in tr["text"]]
    tr = tr[tr["_tgt"].str.len() > 0].reset_index(drop=True)
    log(f"train {len(tr)} clips / {tr['duration'].sum() / 3600:.1f} h; val {len(val)} clips")

    from transformers import AutoFeatureExtractor, AutoModelForCTC

    if args.resume and (out / "vocab.json").exists():
        vocab = load_vocab(out / "vocab.json")
    elif args.init_from:
        vocab = load_vocab(Path(args.init_from) / "vocab.json")
    else:
        vocab = build_vocab(tr["_tgt"], unit=args.target == "sylu")
    save_vocab(vocab, out / "vocab.json")
    log(f"vocab {len(vocab)} symbols")
    src = args.init_from or args.base
    fe = AutoFeatureExtractor.from_pretrained(src)
    over = json.loads(args.config)
    model = AutoModelForCTC.from_pretrained(
        src, vocab_size=len(vocab), pad_token_id=0, ctc_loss_reduction="mean", ignore_mismatched_sizes=True, **over
    )
    if args.head_init == "base" and not args.init_from and not (args.resume and ck_exists(out)):
        from head_init import init_head_from_base
        init_head_from_base(model, vocab, args.base, log)
    if args.freeze_fe and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device).train()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    weights = {}
    for kv in filter(None, args.group_weights.split(",")):
        k, v = kv.split("=")
        weights[k.strip()] = float(v)

    durs = tr["duration"].to_numpy()
    n_batches = len(make_batches(durs, args.batch_seconds, args.seed, 0))
    total_steps = max(1, math.ceil(args.epochs * n_batches / args.grad_accum))
    if args.freeze_layers:
        base = getattr(model, model.base_model_prefix)
        frozen = [getattr(base, n) for n in ("feature_projection",) if hasattr(base, n)]
        enc = base.encoder
        frozen += [m for m in (getattr(enc, "pos_conv_embed", None),) if m is not None]
        frozen += list(enc.layers[: args.freeze_layers])
        for m in frozen:
            for p in m.parameters():
                p.requires_grad = False
        log(f"froze feature projection, pos conv and the first {args.freeze_layers} of {len(enc.layers)} layers")
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"trainable params {sum(p.numel() for p in params) / 1e6:.0f} M of {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M")
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98), eps=1e-8)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98), eps=1e-8)
    warm = max(1, int(args.warmup * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total_steps - s) / max(1, total_steps - warm)) if s >= warm else (s + 1) / warm
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device.type == "cuda"))
    state = {"epoch": 0, "batch": 0, "step": 0, "best": None, "history": []}
    ck = out / "ckpt" / "last.pt"
    if args.resume and ck.exists():
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"])
        opt.load_state_dict(sd["opt"])
        sched.load_state_dict(sd["sched"])
        scaler.load_state_dict(sd["scaler"])
        state = sd["state"]
        log(f"resumed at epoch {state['epoch']} batch {state['batch']} step {state['step']}")
    log(f"{n_batches} batches/epoch, {total_steps} optimizer steps in total, warmup {warm}")

    def save_ckpt():
        ck.parent.mkdir(parents=True, exist_ok=True)
        tmp = ck.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, tmp)
        os.replace(tmp, ck)
        log(f"checkpoint saved (epoch {state['epoch']} batch {state['batch']})")

    def abort(reason):
        # GPU-waste guard: stop the run with a clear reason; the notebook fails visibly and the session ends
        log(f"!! ABORT: {reason}")
        (out / "status.json").write_text(json.dumps({"done": False, "aborted": reason,
                                                     **{k: state[k] for k in ("epoch", "batch", "step", "best")}}))
        sys.exit(3)

    def probe():
        if not len(val):
            return
        s, _, preds = evaluate(model, val, args.audio_root, fe, vocab, args.target, device, dtype,
                               args.batch_seconds, args.probe_lines)
        d = val if args.probe_lines >= len(val) else val.sample(n=args.probe_lines, random_state=0)
        ref = [output_to_submission_text(t, "nfc") for t in d["text"]]
        s_empty = metric_score(ref, [""] * len(ref), already_syl=True)
        blank = float((preds["text"].str.strip() == "").mean())
        state["probe_done"] = True
        log(f"PROBE step {state['step']}: val {s:.4f} vs empty-output {s_empty:.4f}, blank lines {blank:.0%}")
        if blank >= 0.95 or s >= 0.95 * s_empty:
            abort(f"not learning at step {state['step']}: val {s:.4f} vs empty {s_empty:.4f}, "
                  f"{blank:.0%} blank lines (check lr / targets / audio)")

    def out_of_time():
        return args.budget_min and (time.time() - t0) / 60 > args.budget_min - args.eval_reserve_min

    last_ck = time.time()
    stopped = False
    n_epochs = math.ceil(args.epochs)
    while state["epoch"] < n_epochs and not stopped:
        ep = state["epoch"]
        batches = make_batches(durs, args.batch_seconds, args.seed, ep)
        if args.epochs - ep < 1:  # fractional last epoch
            batches = batches[: int(len(batches) * (args.epochs - ep))]
        ds = BatchSet(tr, batches[state["batch"] :], args.audio_root, fe, vocab, args.target, weights,
                      args.speed_perturb, seed=args.seed * 100 + ep)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=args.num_workers,
                                         persistent_workers=False, prefetch_factor=4 if args.num_workers else None)
        run_loss, run_n, tb = 0.0, 0, time.time()
        for inp, labels, w, _ in dl:
            inp = {k: v.to(device, non_blocking=True) for k, v in inp.items()}
            try:
                with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                    logits = model(**inp).logits
                loss = ctc_loss(model, logits, inp["attention_mask"], labels, w) / args.grad_accum
                scaler.scale(loss).backward()
            except torch.cuda.OutOfMemoryError:
                # one oversized batch must not kill an 11-hour run: drop it, free memory, carry on
                del inp
                logits = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                state["oom"] = state.get("oom", 0) + 1
                state["batch"] += 1
                log(f"!! CUDA OOM on batch {state['batch']} (total {state['oom']}): skipped. "
                    f"If this repeats, lower --batch_seconds / --max_seconds or add --grad_ckpt")
                if state["oom"] > 50:
                    raise
                continue
            state["batch"] += 1
            if state["batch"] % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                state["step"] += 1
            run_loss += loss.item() * args.grad_accum
            run_n += 1
            if args.probe_steps and not state.get("probe_done") and state["step"] >= args.probe_steps:
                probe()
            if state["batch"] % 50 == 0:
                if not math.isfinite(run_loss):
                    state["bad_hb"] = state.get("bad_hb", 0) + 1
                    log(f"!! non-finite loss over the last {run_n} batches ({state['bad_hb']} window(s) in a row)")
                    if state["bad_hb"] >= 2:
                        abort("loss is NaN/inf for 2 heartbeat windows in a row (diverged)")
                else:
                    state["bad_hb"] = 0
                el = time.time() - tb
                log(f"HB| ep {ep} batch {state['batch']}/{len(batches)} step {state['step']}/{total_steps} "
                    f"loss {run_loss / run_n:.4f} lr {sched.get_last_lr()[0]:.2e} {el / run_n:.2f}s/batch")
                run_loss, run_n, tb = 0.0, 0, time.time()
            if time.time() - last_ck > args.ckpt_every_min * 60:
                save_ckpt()
                last_ck = time.time()
            if args.stop_if_exists and state["step"] % 50 == 0 and Path(args.stop_if_exists).exists():
                log(f"{args.stop_if_exists} exists (twin run failed its gate): stopping")
                save_ckpt()
                (out / "GATE_FAILED").write_text("twin")
                stopped = True
                break
            if out_of_time():
                log("budget reached: stopping training")
                stopped = True
                break
        if not stopped:
            state["epoch"] += 1
            state["batch"] = 0
            if args.keep_last_epochs and state["epoch"] > n_epochs - args.keep_last_epochs:
                # fp16 weights of each of the last epochs, for checkpoint averaging (tools/avg_ckpt.py)
                try:  # never let this kill a training run
                    from safetensors.torch import save_file
                    (out / "epochs").mkdir(exist_ok=True)
                    sd = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in model.state_dict().items()}
                    save_file(sd, str(out / "epochs" / f"ep{state['epoch']:02d}.safetensors"))
                    log(f"saved epoch weights ep{state['epoch']:02d} (fp16) for averaging")
                except Exception as e:  # noqa: BLE001
                    log(f"!! epoch weights not saved: {e!r}")
        if len(val) and (not stopped or state["batch"] > 0):
            s, byg, preds = evaluate(model, val, args.audio_root, fe, vocab, args.target, device, dtype,
                                     args.batch_seconds, args.eval_max_lines)
            rec = {"epoch": state["epoch"], "batch": state["batch"], "step": state["step"], "val": round(s, 5),
                   "by_group": byg, "min": round((time.time() - t0) / 60, 1)}
            state["history"].append(rec)
            with open(out / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"EVAL {rec}")
            if state["best"] is None or s < state["best"]:
                state["best"] = s
                save_model(model, fe, vocab, args, out / "best")
                preds.to_csv(out / "best" / "val_pred.csv", index=False)
                log(f"new best {s:.5f} -> {out / 'best'}")
            g = gates.get(state["epoch"]) if state["batch"] == 0 else None
            if g is not None and s > g:
                log(f"GATE FAILED: epoch {state['epoch']} val {s:.5f} > {g} -> stopping to save GPU hours")
                save_ckpt()
                (out / "GATE_FAILED").write_text(json.dumps(rec))
                break
            if g is not None:
                log(f"gate passed: epoch {state['epoch']} val {s:.5f} <= {g}")
        save_ckpt()
        last_ck = time.time()
    save_model(model, fe, vocab, args, out / "final")
    (out / "status.json").write_text(json.dumps({"done": state["epoch"] >= n_epochs, **{k: state[k] for k in ("epoch", "batch", "step", "best")}}))
    log(f"finished: epoch {state['epoch']} best {state['best']} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
