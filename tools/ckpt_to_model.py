"""Turn a budget-stopped run's resume checkpoint (runs/<run>/ckpt/last.pt) into a loadable model dir (runs/<run>/final).

A run that stops at the budget keeps ckpt/ but not final/ (and a 100%-data run has no best/), so infer_cpu.py has no
model to load. This rebuilds the architecture exactly as train_ctc.py does and loads the checkpoint weights.
  python tools/ckpt_to_model.py --run runs/e20_omnictc16_nfd_full --base aadel4/omniASR-CTC-300M-v2 \
      --config '{"num_hidden_layers":16}' --target nfd
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from textnorm import load_vocab, save_vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--target", required=True)
    a = ap.parse_args()
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    run = Path(a.run)
    vocab = load_vocab(run / "vocab.json")
    model = AutoModelForCTC.from_pretrained(a.base, vocab_size=len(vocab), pad_token_id=0, ctc_loss_reduction="mean",
                                            ignore_mismatched_sizes=True, **json.loads(a.config))
    sd = torch.load(run / "ckpt" / "last.pt", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(sd["model"], strict=True), None
    print("loaded checkpoint state", {k: sd["state"].get(k) for k in ("epoch", "batch", "step")})
    out = run / "final"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoFeatureExtractor.from_pretrained(a.base).save_pretrained(out)
    save_vocab(vocab, out / "vocab.json")
    (out / "train_args.json").write_text(json.dumps({"base": a.base, "target": a.target, "config": a.config, "from_ckpt": True}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
