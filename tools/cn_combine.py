"""Syllable-level CONSENSUS combination of several models' N-best lists (ROVER over N-best with a pivot alignment).

As in tools/mbr.py, each system's beam scores give a posterior over its N-best (softmax, temperature T) and the systems
are mixed with weights w. Instead of choosing ONE whole hypothesis, every hypothesis is aligned to a pivot (the MBR
choice) and each pivot slot takes the syllable (or deletion) with the most posterior mass; an insertion between slots
is kept when its mass beats "no insertion". The output can mix parts of different hypotheses.
  python tools/cn_combine.py --nbest a.jsonl b.jsonl --ref data/val0_cpu.csv     # grid + split-half vs MBR
  python tools/cn_combine.py --nbest a.jsonl b.jsonl --w 0.4 --T 2 --out pred.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mbr import load  # noqa: E402
from metric import edit_distance, score  # noqa: E402
from syllabify import syllabify  # noqa: E402

EPS = "<eps>"


def pool_of(lists, ws, T):
    pool = {}
    for hyps, w in zip(lists, ws):
        if not hyps:
            continue
        m = max(s for _, s in hyps)
        ex = [math.exp((s - m) / T) for _, s in hyps]
        z = sum(ex)
        for (t, _), e in zip(hyps, ex):
            pool[t] = pool.get(t, 0.0) + w * e / z
    tot = sum(pool.values()) or 1.0
    return {t: p / tot for t, p in pool.items()}


def align_ops(piv, h):
    """Levenshtein alignment of h to the pivot: returns (slot_tokens[len(piv)], gap_tokens[len(piv)+1])."""
    n, k = len(piv), len(h)
    d = [list(range(k + 1))] + [[i] + [0] * k for i in range(1, n + 1)]
    for i in range(1, n + 1):
        pi, row, prev = piv[i - 1], d[i], d[i - 1]
        for j in range(1, k + 1):
            c = prev[j - 1] + (pi != h[j - 1])
            a = prev[j] + 1
            b = row[j - 1] + 1
            row[j] = c if c <= a and c <= b else (a if a <= b else b)
    slots = [EPS] * n
    gaps = [[] for _ in range(n + 1)]
    i, j = n, k
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (piv[i - 1] != h[j - 1]):
            slots[i - 1] = h[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            slots[i - 1] = EPS
            i -= 1
        else:
            gaps[i].insert(0, h[j - 1])
            j -= 1
    return slots, [" ".join(g) for g in gaps]


def consensus(lists, ws, T, pivot="mbr", ins_bias=0.0):
    pool = pool_of(lists, ws, T)
    if not pool:
        return ""
    toks = {t: t.split() for t in pool}
    if pivot == "mbr":
        piv = min(pool, key=lambda h: sum(p * edit_distance(toks[h], toks[c]) for c, p in pool.items()))
    else:
        piv = max(pool, key=pool.get)
    P = toks[piv]
    n = len(P)
    slot_votes = [dict() for _ in range(n)]
    gap_votes = [dict() for _ in range(n + 1)]
    for h, p in pool.items():
        s, g = align_ops(P, toks[h])
        for i, t in enumerate(s):
            slot_votes[i][t] = slot_votes[i].get(t, 0.0) + p
        for i, t in enumerate(g):
            gap_votes[i][t] = gap_votes[i].get(t, 0.0) + p
    out = []
    for i in range(n + 1):
        gv = gap_votes[i]
        best = max(gv, key=gv.get)
        if best and gv[best] > gv.get("", 0.0) + ins_bias:
            out.append(best)
        if i < n:
            sv = slot_votes[i]
            t = max(sv, key=sv.get)
            if t != EPS:
                out.append(t)
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbest", nargs="+", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--w", type=float, default=None)
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--pivot", default="mbr", choices=["mbr", "map"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    S = [load(p) for p in a.nbest]
    ids = sorted(set.intersection(*[set(s) for s in S]))
    print(f"{len(ids)} utterances in all {len(S)} systems")
    if a.ref:
        from mbr import run as mbr_run
        ref = pd.read_csv(a.ref, dtype={"id": str}, keep_default_na=False).set_index("id").loc[ids]
        refs = {i: syllabify(t) for i, t in zip(ids, ref["text"])}
        A, B = ids[0::2], ids[1::2]
        sc = lambda hyp, sub: score([refs[i] for i in sub], [hyp[i] for i in sub], already_syl=True)
        ws = [a.w] if a.w is not None else ([0.3, 0.4, 0.5, 0.6] if len(S) == 2 else [None])
        Ts = [a.T] if a.T is not None else [1.0, 2.0, 4.0, 8.0]
        grid = []
        for w in ws:
            wv = [w, 1 - w] if len(S) == 2 else [1.0 / len(S)] * len(S)
            for T in Ts:
                hm = mbr_run(S, ids, wv, T)
                hc = {i: consensus([s.get(i, []) for s in S], wv, T, a.pivot) for i in ids}
                r = {"w": w, "T": T, "mbr": sc(hm, ids), "cn": sc(hc, ids), "cnA": sc(hc, A), "cnB": sc(hc, B),
                     "mbrA": sc(hm, A), "mbrB": sc(hm, B)}
                grid.append(r)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
        for key in ("mbr", "cn"):
            bA, bB = min(grid, key=lambda r: r[key + "A"]), min(grid, key=lambda r: r[key + "B"])
            print(f"{key} split-half honest: {(bA[key + 'B'] + bB[key + 'A']) / 2:.4f} "
                  f"(A-> {bA['w']},{bA['T']}; B-> {bB['w']},{bB['T']})")
    if a.out:
        wv = [a.w, 1 - a.w] if len(S) == 2 else [1.0 / len(S)] * len(S)
        hyp = {i: consensus([s.get(i, []) for s in S], wv, a.T, a.pivot) for i in ids}
        pd.DataFrame({"id": ids, "text": [hyp[i] for i in ids]}).to_csv(a.out, index=False)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
