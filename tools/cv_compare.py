"""Is system B really better than system A? Paired comparison on the CPU-CV set with a SPEAKER bootstrap.

val0 has 14 general-speech voices whose error rates differ 6x, so a -2% difference can be pure voice luck.
This resamples whole speakers (Bible lines: whole chapters) with replacement and reports the 95% interval of the
relative difference B/A - 1, overall and on general speech only. Rule (30 Nov, after sub13): hand over a submission
only if the GENERAL-speech interval is entirely below 0.

  python tools/cv_compare.py --ref data/val0_cpu.csv --a sub12_val0.csv --b new_val0.csv        # id,text (syllabified)
  python tools/cv_compare.py --ref data/val0_cpu.csv --a A.jsonl --b B.jsonl                    # N-best: top-1 used
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import line_errors  # noqa: E402
from syllabify import syllabify  # noqa: E402


def load_pred(p: str) -> dict[str, str]:
    if p.endswith(".jsonl"):
        out = {}
        for f in sorted(Path().glob(p)) if any(c in p for c in "*?") else [Path(p)]:
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                out[r["id"]] = r["hyps"][0][0] if r["hyps"] else ""
        return out
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    tcol = "text" if "text" in d.columns else "Target"
    icol = "id" if "id" in d.columns else "ID"
    return dict(zip(d[icol], d[tcol]))


def parts(ref: pd.DataFrame, pred: dict, syl: bool):
    e, n = [], []
    for i, t in zip(ref.index, ref["text"]):
        h = pred.get(i, "")
        ee, nn = line_errors(syllabify(t), h if syl else syllabify(h))
        e.append(ee)
        n.append(nn)
    return np.array(e, float), np.array(n, float)


def rate(e, n, idx=None):
    if idx is not None:
        e, n = e[idx], n[idx]
    ok = n > 0
    w = np.sqrt(n[ok])
    return float((w * e[ok] / n[ok]).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="+", required=True, help="one or more CV csvs (id,text,group,speaker)")
    ap.add_argument("--groups_csv", default="data/train.csv")
    ap.add_argument("--a", nargs="+", required=True, help="system A predictions (one file/glob per ref, or one for all)")
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--raw", action="store_true", help="predictions are raw text (syllabify them)")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    ref = pd.concat([pd.read_csv(r, dtype=str, keep_default_na=False) for r in a.ref]).drop_duplicates("id").set_index("id")
    A, B = {}, {}
    for p in a.a:
        A.update(load_pred(p))
    for p in a.b:
        B.update(load_pred(p))
    ref = ref.loc[[i for i in ref.index if i in A and i in B]]
    tr = pd.read_csv(a.groups_csv, dtype=str, keep_default_na=False).set_index("id")
    grp = np.array([tr.at[i, "speaker"] if ref.at[i, "group"] != "religious" else f"bib_{tr.at[i, 'chapter']}"
                    for i in ref.index])
    gen = (ref["group"] != "religious").values
    ea, n = parts(ref, A, not a.raw)
    eb, _ = parts(ref, B, not a.raw)
    print(f"{len(ref)} lines ({gen.sum()} general / {(~gen).sum()} Bible), {len(set(grp[gen]))} voices, "
          f"{len(set(grp[~gen]))} Bible chapters")
    rng = np.random.default_rng(0)
    for name, mask in (("all", np.ones(len(ref), bool)), ("general", gen), ("bible", ~gen)):
        idx0 = np.where(mask)[0]
        if not len(idx0):
            continue
        ra, rb = rate(ea, n, idx0), rate(eb, n, idx0)
        groups = {}
        for k in idx0:
            groups.setdefault(grp[k], []).append(k)
        keys = list(groups)
        d = []
        for _ in range(a.boot):
            pick = rng.choice(len(keys), len(keys))
            idx = np.concatenate([groups[keys[j]] for j in pick])
            d.append(rate(eb, n, idx) / rate(ea, n, idx) - 1)
        lo, hi = np.percentile(d, [2.5, 97.5]) * 100
        better = sum(rate(eb, n, groups[k]) < rate(ea, n, groups[k]) for k in keys)
        verdict = "B better" if hi < 0 else ("B worse" if lo > 0 else "no clear difference")
        print(f"{name:8s} A {ra:.4f}  B {rb:.4f}  {(rb / ra - 1) * 100:+.1f}%  95% CI [{lo:+.1f}, {hi:+.1f}]%  "
              f"B better on {better}/{len(keys)} groups -> {verdict}")


if __name__ == "__main__":
    main()
