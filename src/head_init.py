"""Initialise our CTC head from the base model's own (Meta omniASR) output layer.

omniASR-CTC-300M-v2 already reads Fon (24 layers + its 10,288-token head: zero-shot rate 0.624 on val0). Our
vocabulary (target nfc: one token per precomposed character) is a subset of Meta's, so instead of a random head we
copy Meta's rows: blank <- '<s>' (id 0, the CTC blank / pad), <unk> <- '<unk>', word separator '|' <- ' ' (Meta's
word delimiter), every character <- the same character. Only useful with the TOP layers kept (all 24): a 16-layer
model with Meta's head outputs garbage (zero-shot 0.976).

  python src/head_init.py --base aadel4/omniASR-CTC-300M-v2 --vocab runs/x/vocab.json        # coverage report
"""
from __future__ import annotations

import json
import unicodedata

import torch

from textnorm import BLANK, SPACE, UNK

SPECIAL = {BLANK: ("<s>", "<pad>"), UNK: ("<unk>",), SPACE: (" ", "|")}


def base_rows(vocab: dict[str, int], base_vocab: dict[str, int]):
    """our id -> base id (None = not found); characters are matched in NFC."""
    m = {}
    for tok, i in vocab.items():
        cands = SPECIAL.get(tok, (tok, unicodedata.normalize("NFC", tok)))
        m[i] = next((base_vocab[c] for c in cands if c in base_vocab), None)
    return m


def load_base_head(base: str):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    bv = json.load(open(hf_hub_download(base, "vocab.json"), encoding="utf-8"))
    with safe_open(hf_hub_download(base, "model.safetensors"), "pt") as f:
        keys = set(f.keys())
        w = f.get_tensor("lm_head.weight")
        b = f.get_tensor("lm_head.bias") if "lm_head.bias" in keys else None
    return bv, w, b


@torch.no_grad()
def init_head_from_base(model, vocab: dict[str, int], base: str, log=print):
    bv, w, b = load_base_head(base)
    head = model.lm_head
    assert head.weight.shape[1] == w.shape[1], f"hidden size {head.weight.shape[1]} vs base head {w.shape[1]}"
    m = base_rows(vocab, bv)
    hit = [i for i, j in m.items() if j is not None]
    for i in hit:
        head.weight[i] = w[m[i]].to(head.weight.dtype)
        if head.bias is not None and b is not None:
            head.bias[i] = b[m[i]].to(head.bias.dtype)
    miss = sorted(t for t, i in vocab.items() if m[i] is None)
    log(f"head init from {base}: {len(hit)}/{len(vocab)} rows copied; missing (random init): {miss}")
    return len(hit), miss


if __name__ == "__main__":
    import argparse

    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="aadel4/omniASR-CTC-300M-v2")
    ap.add_argument("--vocab", required=True)
    a = ap.parse_args()
    v = json.load(open(a.vocab, encoding="utf-8"))
    bv = json.load(open(hf_hub_download(a.base, "vocab.json"), encoding="utf-8"))
    m = base_rows(v, bv)
    print(f"{sum(j is not None for j in m.values())}/{len(v)} mapped; missing:",
          [t for t, i in v.items() if m[i] is None])
