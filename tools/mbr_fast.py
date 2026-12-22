"""Fast MBR grid search (same decision rule as tools/mbr.py): pairwise syllable edit distances are computed ONCE per
utterance (rapidfuzz), then every (weights, T) point is a matrix-vector product. Prints per-point scores on val0 and
the split-half honest score; can also write test predictions for the chosen point.
  python tools/mbr_fast.py --nbest a.jsonl b.jsonl --ref val0_cpu.csv                    # 2 systems: w grid x T grid
  python tools/mbr_fast.py --nbest a.jsonl b.jsonl c.jsonl --ref val0_cpu.csv            # K systems: equal weights x T
  python tools/mbr_fast.py --nbest "A/*.jsonl" "B/*.jsonl" --w 0.4 --T 2 --out pred.csv  # apply (globs allowed)
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402
from syllabify import syllabify  # noqa: E402


def load(pat):
    d = {}
    files = sorted(glob.glob(pat)) or [pat]
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            d[r["id"]] = r["hyps"]
    return d


def prepare(systems, ids):
    """Per utterance: candidate strings, distance matrix, and per-system (indices, scores)."""
    prep = {}
    for i in ids:
        cands, index, per_sys = [], {}, []
        for s in systems:
            idx, sc = [], []
            for t, v in s.get(i, []):
                if t not in index:
                    index[t] = len(cands)
                    cands.append(t)
                idx.append(index[t])
                sc.append(v)
            per_sys.append((np.array(idx, dtype=np.int64), np.array(sc, dtype=np.float64)))
        toks = [c.split() for c in cands]
        n = len(cands)
        D = np.zeros((n, n), dtype=np.float32)
        for a in range(n):
            for b in range(a + 1, n):
                D[a, b] = D[b, a] = Levenshtein.distance(toks[a], toks[b])
        prep[i] = (cands, D, per_sys)
    return prep


def decide(prep, ws, T):
    out = {}
    for i, (cands, D, per_sys) in prep.items():
        if not cands:
            out[i] = ""
            continue
        p = np.zeros(len(cands))
        for (idx, sc), w in zip(per_sys, ws):
            if len(idx) == 0:
                continue
            e = np.exp((sc - sc.max()) / T)
            np.add.at(p, idx, w * e / e.sum())
        out[i] = cands[int(np.argmin(D @ p))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbest", nargs="+", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--w", type=float, default=None, help="weight of the FIRST system (2 systems)")
    ap.add_argument("--ws", default="", help="comma weights for K systems, e.g. 0.3,0.3,0.2,0.2")
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    S = [load(p) for p in a.nbest]
    ids = sorted(set.intersection(*[set(s) for s in S]))
    print(f"{len(ids)} utterances in all {len(S)} systems", flush=True)
    prep = prepare(S, ids)
    K = len(S)

    def weight_sets():
        if a.ws:
            return [[float(x) for x in a.ws.split(",")]]
        if K == 2:
            return [[w, 1 - w] for w in ([a.w] if a.w is not None else [0.3, 0.4, 0.5, 0.6, 0.7])]
        return [[1.0 / K] * K]

    Ts = [a.T] if a.T is not None else [1.0, 2.0, 4.0, 8.0]
    if a.ref:
        ref = pd.read_csv(a.ref, dtype={"id": str}, keep_default_na=False).set_index("id").loc[ids]
        refs = {i: syllabify(t) for i, t in zip(ids, ref["text"])}
        A, B = ids[0::2], ids[1::2]
        sc = lambda h, sub: score([refs[i] for i in sub], [h[i] for i in sub], already_syl=True)  # noqa: E731
        for k, s in enumerate(S):
            top = {i: (s[i][0][0] if s[i] else "") for i in ids}
            print(f"system {k} top-1: all {sc(top, ids):.4f}  A {sc(top, A):.4f}  B {sc(top, B):.4f}")
        grid = []
        for ws in weight_sets():
            for T in Ts:
                h = decide(prep, ws, T)
                r = {"ws": [round(x, 3) for x in ws], "T": T, "all": sc(h, ids), "A": sc(h, A), "B": sc(h, B)}
                grid.append(r)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        bA, bB = min(grid, key=lambda r: r["A"]), min(grid, key=lambda r: r["B"])
        best = min(grid, key=lambda r: r["all"])
        print(f"split-half honest: {(bA['B'] + bB['A']) / 2:.4f} (A-> {bA['ws']},{bA['T']}; B-> {bB['ws']},{bB['T']}); "
              f"best all {best['all']:.4f} at {best['ws']},{best['T']}")
    if a.out:
        ws = weight_sets()[0]
        h = decide(prep, ws, a.T if a.T is not None else 2.0)
        pd.DataFrame({"id": ids, "text": [h[i] for i in ids]}).to_csv(a.out, index=False)
        print(f"-> {a.out} ({len(ids)} lines, ws {ws}, T {a.T})")


if __name__ == "__main__":
    main()
