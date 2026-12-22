"""Pure-Python word n-gram LM (interpolated Kneser-Ney) for CTC beam search with pyctcdecode.

No kenlm and no compiled code: the same file runs on the laptop (Windows), on Kaggle and in the organisers' container,
and its size / RAM are easy to account for in the frugality limits.

  # build from training transcripts (fold != val fold), in the model's target form (nfd words):
  python src/ngram_lm.py build --train_csv data/train.csv --folds data/folds.csv --val_fold 0 \
      --groups reliable,religious --order 3 --out runs/lm/rr3.pkl.gz
  python src/ngram_lm.py check runs/lm/rr3.pkl.gz      # probabilities sum to 1 for sampled contexts

Model = for each order n a dict packed-int-key -> log10 p, and a dict packed-int-history -> log10 backoff (ARPA
semantics: p(w|h) = p_n(hw) if seen, else backoff(h) * p(w|h') ).  Keys pack word ids in 20-bit fields.
COMPACT mode (`--compact` / `compact` command; any order: ids packed at the minimum bit width, a split hi/lo key when an
 n-gram needs >64 bits): each table becomes two sorted numpy arrays (uint64 keys with 16-bit
fields, float64 values) searched with np.searchsorted: same numbers, ~10x less RAM than Python dicts (frugality).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import math
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BITS = 20
CBITS = 16  # compact keys: 16-bit word ids, order <= 4, top id < 2**15 -> keys < 2**63
BOS, EOS, UNK = "<s>", "</s>", "<unk>"


def pack(ids, bits: int = BITS) -> int:
    k = 0
    for i in ids:
        k = (k << bits) | i
    return k


def unpack(k: int, n: int, bits: int = BITS) -> tuple:
    out = []
    for _ in range(n):
        out.append(k & ((1 << bits) - 1))
        k >>= bits
    return tuple(reversed(out))


class NgramLM:
    def __init__(self, order: int, words: List[str], logp: List[Dict[int, float]], bow: List[Dict[int, float]],
                 cbits: int = CBITS):
        self.order = order
        self.cbits = cbits  # compact key field width (old compact pickles: 16)
        self.words = words
        self.wid = {w: i for i, w in enumerate(words)}
        self.logp = logp  # logp[n] for n = 1..order (index 0 unused)
        self.bow = bow    # bow[n] for histories of length n, n = 1..order-1 (index 0 unused)
        self.unk = self.wid[UNK]
        self.bos = self.wid[BOS]
        self.eos = self.wid[EOS]
        self.is_compact = bool(logp) and isinstance(logp[1], tuple)

    def _get(self, tabs, n: int, ids: tuple):
        t = tabs[n]
        if not self.is_compact:
            return t.get(pack(ids))
        if len(t) == 3:  # split key: (hi, lo, vals), sorted by (hi, lo)
            hi, lo, vals = t
            if not len(hi):
                return None
            m = 64 // self.cbits
            h, l = np.uint64(pack(ids[:-m], self.cbits)), np.uint64(pack(ids[-m:], self.cbits))
            i0, i1 = int(np.searchsorted(hi, h, "left")), int(np.searchsorted(hi, h, "right"))
            if i0 == i1:
                return None
            j = i0 + int(np.searchsorted(lo[i0:i1], l))
            return float(vals[j]) if j < i1 and lo[j] == l else None
        keys, vals = t
        if not len(keys):
            return None
        k = np.uint64(pack(ids, self.cbits))
        i = int(np.searchsorted(keys, k))
        if i < len(keys) and keys[i] == k:
            return float(vals[i])
        return None

    def compact(self) -> "NgramLM":
        """Same model, numpy sorted-array tables (much less RAM)."""
        if self.is_compact:
            return self
        cb = CBITS if (self.order <= 4 and len(self.words) < 2 ** (CBITS - 1)) else max(8, len(self.words).bit_length())
        m = 64 // cb  # ids per uint64; longer n-grams use a split (hi, lo) key
        assert self.order <= 2 * m, f"compact mode: order {self.order} > {2 * m} for {cb}-bit ids"

        def conv(d, n):
            vs = np.fromiter(d.values(), dtype=np.float64, count=len(d))
            if n <= m:
                ks = np.fromiter((pack(unpack(k, n), cb) for k in d.keys()), dtype=np.uint64, count=len(d))
                o = np.argsort(ks, kind="stable")
                return ks[o], vs[o]
            tup = [unpack(k, n) for k in d.keys()]
            hi = np.fromiter((pack(t[:-m], cb) for t in tup), dtype=np.uint64, count=len(d))
            lo = np.fromiter((pack(t[-m:], cb) for t in tup), dtype=np.uint64, count=len(d))
            o = np.lexsort((lo, hi))
            return hi[o], lo[o], vs[o]

        logp = [None] + [conv(self.logp[n], n) for n in range(1, self.order + 1)]
        bow = [None] + [conv(self.bow[n], n) for n in range(1, self.order)] + [(np.zeros(0, np.uint64), np.zeros(0))]
        lm = NgramLM(self.order, self.words, logp, bow, cb)
        lm.discounts = getattr(self, "discounts", None)
        return lm

    # ---- scoring (log10) ----
    def score_ids(self, ctx: Tuple[int, ...], w: int) -> float:
        """log10 p(w | ctx), ctx = up to order-1 previous word ids (oldest first)."""
        acc = 0.0
        ctx = ctx[-(self.order - 1):] if self.order > 1 else ()
        for n in range(len(ctx) + 1, 0, -1):
            h = ctx[len(ctx) - (n - 1):] if n > 1 else ()
            v = self._get(self.logp, n, h + (w,))
            if v is not None:
                return acc + v
            if n > 1:
                b = self._get(self.bow, n - 1, h)
                acc += b if b is not None else 0.0
        return acc + self._get(self.logp, 1, (self.unk,))

    def next_state(self, ctx: Tuple[int, ...], w: int) -> Tuple[int, ...]:
        return (ctx + (w,))[-(self.order - 1):] if self.order > 1 else ()

    def __contains__(self, word: str) -> bool:
        return word in self.wid

    # ---- io ----
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb", compresslevel=6) as f:
            pickle.dump({"order": self.order, "words": self.words, "logp": self.logp, "bow": self.bow,
                         "cbits": self.cbits}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path) -> "NgramLM":
        with gzip.open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["order"], d["words"], d["logp"], d["bow"], d.get("cbits", CBITS))

    def n_entries(self) -> list:
        return [len(self.logp[n][0]) if self.is_compact else len(self.logp[n]) for n in range(1, self.order + 1)]


def build(sentences: List[List[str]], order: int = 3, prune: Optional[List[int]] = None) -> NgramLM:
    """Interpolated Kneser-Ney with one absolute discount per order (D = n1 / (n1 + 2 n2) on adjusted counts).
    prune[n] = minimum RAW count kept for order n (applied after estimation; backoffs are kept as estimated)."""
    words = [BOS, EOS, UNK] + sorted({w for s in sentences for w in s} - {BOS, EOS, UNK})
    wid = {w: i for i, w in enumerate(words)}
    assert len(words) < 2 ** BITS
    raw = [None] + [collections.Counter() for _ in range(order)]
    for s in sentences:
        ids = (wid[BOS],) + tuple(wid[w] for w in s) + (wid[EOS],)
        L = len(ids)
        for n in range(1, order + 1):
            for i in range(L - n + 1):
                g = ids[i:i + n]
                if n == 1 and g[0] == wid[BOS]:
                    continue
                raw[n][g] += 1
    # adjusted counts: top order and n-grams starting with <s> use raw counts; the rest use continuation counts
    adj = [None] + [collections.Counter() for _ in range(order)]
    adj[order] = raw[order]
    for n in range(order - 1, 0, -1):
        cont = collections.Counter()
        for g in raw[n + 1]:
            cont[g[1:]] += 1
        a = adj[n]
        for g, c in raw[n].items():
            a[g] = c if g[0] == wid[BOS] else cont.get(g, 0)
        for g in list(a):
            if a[g] == 0:  # possible only for n-grams seen solely right after <s> (no left extension): keep raw
                a[g] = raw[n][g]
    disc = [None]
    for n in range(1, order + 1):
        cc = collections.Counter(adj[n].values())
        n1, n2 = cc.get(1, 0), cc.get(2, 0)
        disc.append(min(0.95, max(0.05, n1 / (n1 + 2 * n2))) if n1 + n2 else 0.5)
    # per-history sums and type counts
    logp = [None] + [{} for _ in range(order)]
    bow = [None] + [{} for _ in range(order)]
    V = len(words) - 1  # every word but <s> can be predicted
    # unigrams: interpolate with uniform
    tot1 = sum(adj[1].values())
    types1 = len(adj[1])
    gamma0 = disc[1] * types1 / tot1
    p1 = {}
    for i in range(len(words)):
        if i == wid[BOS]:
            continue
        p1[(i,)] = max(adj[1].get((i,), 0) - disc[1], 0) / tot1 + gamma0 / V
    prev = p1
    for g, p in p1.items():
        logp[1][pack(g)] = math.log10(p)
    logp[1][pack((wid[BOS],))] = -99.0
    for n in range(2, order + 1):
        D = disc[n]
        hsum, htypes = collections.Counter(), collections.Counter()
        for g, c in adj[n].items():
            hsum[g[:-1]] += c
            htypes[g[:-1]] += 1
        gamma = {h: D * htypes[h] / hsum[h] for h in hsum}
        cur = {}
        for g, c in adj[n].items():
            h = g[:-1]
            lower = prev.get(g[1:])
            if lower is None:  # lower-order prob via backoff chain
                lower = _backoff_prob(g[1:], prev_tables=None, lm_partial=(logp, bow, n - 1))
            cur[g] = max(c - D, 0) / hsum[h] + gamma[h] * lower
        for h, gm in gamma.items():
            bow[n - 1][pack(h)] = math.log10(gm)
        for g, p in cur.items():
            logp[n][pack(g)] = math.log10(p)
        prev = cur
    if prune:
        for n in range(3, order + 1):
            m = prune[n] if n < len(prune) else prune[-1]
            if m > 1:
                for g, c in raw[n].items():
                    if c < m:
                        logp[n].pop(pack(g), None)
                # a history whose continuations were all pruned keeps its backoff (harmless)
    lm = NgramLM(order, words, logp, bow)
    lm.discounts = disc
    return lm


def _backoff_prob(g, prev_tables, lm_partial) -> float:
    """p(g[-1] | g[:-1]) from the tables built so far (orders <= n), via ARPA backoff."""
    logp, bow, n = lm_partial
    acc = 0.0
    h = g[:-1]
    w = g[-1]
    while True:
        k = len(h) + 1
        v = logp[k].get(pack(h + (w,)))
        if v is not None:
            return 10 ** (acc + v)
        if not h:
            return 10 ** (acc + logp[1][pack((2,))])  # <unk>
        acc += bow[len(h)].get(pack(h), 0.0)
        h = h[1:]


def read_sentences(train_csv, folds, val_fold, groups, target, dedupe=True, unc_protocols=""):
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from textnorm import to_target

    df = pd.read_csv(train_csv, usecols=lambda c: c in ("id", "text", "group", "protocol"), dtype=str, keep_default_na=False)
    if "protocol" not in df:  # synthetic rehearsal data has no protocol column
        df["protocol"] = ""
    if unc_protocols:  # keep uncertain clips only from these protocols (e.g. "p2")
        df = df[(df["group"] != "uncertain") | df["protocol"].isin(unc_protocols.split(","))]
    if val_fold >= 0:
        f = pd.read_csv(folds, dtype={"id": str})
        df = df.merge(f, on="id")
        df = df[df["fold"] != val_fold]
    if groups:
        df = df[df["group"].isin(groups.split(","))]
    sents = [to_target(t, target).split() for t in df["text"]]
    sents = [s for s in sents if s]
    if dedupe:
        seen, out = set(), []
        for s in sents:
            k = " ".join(s)
            if k not in seen:
                seen.add(k)
                out.append(s)
        sents = out
    return sents


def check(lm: NgramLM, n_ctx: int = 20, seed: int = 0) -> float:
    """Max |sum_w p(w|h) - 1| over sampled histories (all words incl. </s> and <unk>)."""
    import random

    rnd = random.Random(seed)
    hists = [()]
    for n in range(2, lm.order + 1):
        if lm.is_compact:
            keys = [int(k) for k in lm.bow[n - 1][0]]
            bits = lm.cbits
        else:
            keys, bits = list(lm.bow[n - 1].keys()), BITS
        for k in rnd.sample(keys, min(n_ctx, len(keys))):
            hists.append(unpack(k, n - 1, bits))
    worst = 0.0
    for h in hists:
        s = sum(10 ** lm.score_ids(h, w) for w in range(len(lm.words)) if w != lm.bos)
        worst = max(worst, abs(s - 1))
    return worst


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--train_csv", default="data/train.csv")
    b.add_argument("--folds", default="data/folds.csv")
    b.add_argument("--val_fold", type=int, default=0, help="-1 = all data")
    b.add_argument("--groups", default="reliable,religious")
    b.add_argument("--target", default="nfd")
    b.add_argument("--order", type=int, default=3)
    b.add_argument("--prune", default="", help="min raw count per order from 3 up, e.g. '2' or '2,3'")
    b.add_argument("--no_dedupe", action="store_true")
    b.add_argument("--unc_protocols", default="", help="uncertain protocols to keep, e.g. p2 (empty = all)")
    b.add_argument("--compact", action="store_true", help="save numpy sorted-array tables (much less RAM)")
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("path")
    k = sub.add_parser("compact")
    k.add_argument("src")
    k.add_argument("dst")
    a = ap.parse_args()
    if a.cmd == "build":
        sents = read_sentences(a.train_csv, a.folds, a.val_fold, a.groups, a.target, not a.no_dedupe, a.unc_protocols)
        prune = None
        if a.prune:
            vals = [int(x) for x in a.prune.split(",")]
            prune = [0, 0, 0] + vals
        lm = build(sents, a.order, prune)
        if a.compact:
            lm = lm.compact()
        lm.save(a.out)
        print(f"{len(sents)} sentences, vocab {len(lm.words)}, entries {lm.n_entries()}, discounts "
              f"{[round(d, 3) for d in lm.discounts[1:]]}, {Path(a.out).stat().st_size / 2**20:.1f} MB -> {a.out}")
    elif a.cmd == "compact":
        lm = NgramLM.load(a.src).compact()
        lm.save(a.dst)
        print(f"compact: entries {lm.n_entries()}, {Path(a.dst).stat().st_size / 2**20:.1f} MB -> {a.dst}")
    else:
        lm = NgramLM.load(a.path)
        print(f"order {lm.order} entries {lm.n_entries()} max |sum p - 1| = {check(lm):.2e}")


if __name__ == "__main__":
    main()
