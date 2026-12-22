"""Minimum-Bayes-risk combination of N-best lists from several models (syllable level).

Each system's beam scores become a posterior over its N-best (softmax with temperature T); the systems are mixed with
weights w; the chosen hypothesis minimises the expected syllable edit distance to all hypotheses of all systems.
Hypotheses are already syllabified, so different CTC units / frame rates combine cleanly.
  python tools/mbr.py --nbest a.jsonl b.jsonl --ref data/val0_cpu.csv              # grid + split-half on val0
  python tools/mbr.py --nbest a.jsonl b.jsonl --w 0.5 --T 2 --out pred.csv          # apply chosen params
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import edit_distance, score  # noqa: E402
from syllabify import syllabify  # noqa: E402


def load(path):
    return {r["id"]: r["hyps"] for r in map(json.loads, open(path, encoding="utf-8"))}


def combine(lists, ws, T, norm=False):
    pool = {}
    for hyps, w in zip(lists, ws):
        if not hyps:
            continue
        m = max(s for _, s in hyps)
        ex = [math.exp((s - m) / T) for _, s in hyps]
        z = sum(ex)
        for (t, _), e in zip(hyps, ex):
            pool[t] = pool.get(t, 0.0) + w * e / z
    cands = list(pool)
    toks = {t: t.split() for t in cands}
    if norm:  # the metric divides each line's edits by the reference length: candidate c plays the reference
        return min(cands, key=lambda h: sum(p * edit_distance(toks[c], toks[h]) / max(1, len(toks[c])) for c, p in pool.items()))
    return min(cands, key=lambda h: sum(p * edit_distance(toks[h], toks[c]) for c, p in pool.items()))


def run(sys_lists, ids, ws, T, norm=False):
    return {i: combine([s.get(i, []) for s in sys_lists], ws, T, norm) for i in ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbest", nargs="+", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--w", type=float, default=None, help="weight of the FIRST system (2 systems); default grid")
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--norm", action="store_true", help="loss = edits / candidate length (new metric)")
    a = ap.parse_args()
    S = [load(p) for p in a.nbest]
    ids = sorted(set.intersection(*[set(s) for s in S]))
    print(f"{len(ids)} utterances in all {len(S)} systems")
    if a.ref:
        ref = pd.read_csv(a.ref, dtype={"id": str}, keep_default_na=False).set_index("id").loc[ids]
        refs = {i: syllabify(t) for i, t in zip(ids, ref["text"])}
        A, B = ids[0::2], ids[1::2]
        sc = lambda hyp, sub: score([refs[i] for i in sub], [hyp[i] for i in sub], already_syl=True)
        for k, s in enumerate(S):
            top = {i: s[i][0][0] for i in ids}
            print(f"system {k} top-1: all {sc(top, ids):.4f}  A {sc(top, A):.4f}  B {sc(top, B):.4f}")
        grid = []
        ws = [a.w] if a.w is not None else ([0.3, 0.4, 0.5, 0.6, 0.7] if len(S) == 2 else [None])
        Ts = [a.T] if a.T is not None else [0.5, 1.0, 2.0, 4.0, 8.0]
        for w in ws:
            wv = [w, 1 - w] if len(S) == 2 else [1.0 / len(S)] * len(S)
            for T in Ts:
                hyp = run(S, ids, wv, T, a.norm)
                r = {"w": w, "T": T, "all": sc(hyp, ids), "A": sc(hyp, A), "B": sc(hyp, B)}
                grid.append(r)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
        bA, bB = min(grid, key=lambda r: r["A"]), min(grid, key=lambda r: r["B"])
        print(f"split-half honest: {(bA['B'] + bB['A']) / 2:.4f} (chosen on A {bA['w']},{bA['T']} -> B {bA['B']:.4f}; "
              f"chosen on B {bB['w']},{bB['T']} -> A {bB['A']:.4f})")
    if a.out:
        wv = [a.w, 1 - a.w] if len(S) == 2 else [1.0 / len(S)] * len(S)
        hyp = run(S, ids, wv, a.T, a.norm)
        pd.DataFrame({"id": ids, "text": [hyp[i] for i in ids]}).to_csv(a.out, index=False)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
