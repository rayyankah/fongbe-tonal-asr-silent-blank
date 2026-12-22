"""P2 v1: a trained chooser (re-ranker) over the pooled N-best of K systems, instead of MBR.

Per line, every distinct hypothesis of any system becomes a row; features come only from what the decoders already
store (beam scores, ranks, posteriors, MBR expected loss, lengths, agreement). LightGBM learns which row has the
fewest syllable edits. CV on val0 with groups = speaker (general) / chapter (Bible), so no voice is in train and test.

  python tools/rerank.py --nbest A_val0.jsonl B_val0.jsonl --ref data/val0_cpu.csv              # CV report
  python tools/rerank.py --nbest A_val0.jsonl B_val0.jsonl --ref data/val0_cpu.csv \
         --apply "A_test/*.jsonl" "B_test/*.jsonl" --out pred.csv                                # fit on all val0, apply
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402
from syllabify import syllabify  # noqa: E402

TONES = set("123")


def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)) or [pat]:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            d[r["id"]] = r["hyps"]
    return d


def ntone(toks):
    return sum(t[-1] in TONES for t in toks)


def line_rows(systems, i, ws=None):
    """All features for one line -> (cands, feature matrix)."""
    K = len(systems)
    ws = ws or [1.0 / K] * K
    cands, index = [], {}
    per = []
    for s in systems:
        hy = s.get(i, [])
        per.append(hy)
        for t, _ in hy:
            if t not in index:
                index[t] = len(cands)
                cands.append(t)
    n = len(cands)
    toks = [c.split() for c in cands]
    D = np.zeros((n, n), dtype=np.float32)
    for a in range(n):
        for b in range(a + 1, n):
            D[a, b] = D[b, a] = Levenshtein.distance(toks[a], toks[b])
    F = {}
    present = np.zeros((n, K))
    posts = {T: np.zeros((n, K)) for T in (1.0, 2.0, 8.0)}
    for k, hy in enumerate(per):
        sc_rel = np.full(n, np.nan)
        rank = np.full(n, np.nan)
        per_syl = np.full(n, np.nan)
        if hy:
            sc = np.array([v for _, v in hy])
            for r, (t, v) in enumerate(hy):
                j = index[t]
                sc_rel[j], rank[j], present[j, k] = v - sc.max(), r, 1
                per_syl[j] = v / max(1, len(toks[j]))
            for T in posts:
                e = np.exp((sc - sc.max()) / T)
                e /= e.sum()
                for r, (t, _) in enumerate(hy):
                    posts[T][index[t], k] += e[r]
            top = toks[index[hy[0][0]]]
            dtop = np.array([Levenshtein.distance(tk, top) for tk in toks], dtype=float)
            F[f"d_top{k}"] = dtop
            F[f"d_top{k}_rel"] = dtop / max(1, len(top))
            F[f"len_diff{k}"] = np.array([len(tk) - len(top) for tk in toks], dtype=float)
            F[f"tone_diff{k}"] = np.array([ntone(tk) - ntone(top) for tk in toks], dtype=float)
            # gap between this system's 1st and 2nd score (its confidence on this line)
            F[f"gap{k}"] = np.full(n, (sc[0] - sc[1]) if len(sc) > 1 else 10.0)
        else:
            for nm in ("d_top", "d_top_rel", "len_diff", "tone_diff", "gap"):
                F[f"{nm}{k}"] = np.full(n, np.nan)
        F[f"sc_rel{k}"], F[f"rank{k}"], F[f"per_syl{k}"] = sc_rel, rank, per_syl
        for T in posts:
            F[f"post{k}_T{T:g}"] = posts[T][:, k]
    F["n_sys"] = present.sum(1)
    for T, P in posts.items():
        p = (P * np.array(ws)).sum(1)
        L = D @ p
        F[f"mbr_T{T:g}"] = L
        F[f"mbr_T{T:g}_rel"] = L - L.min()
        F[f"mbr_T{T:g}_rank"] = np.argsort(np.argsort(L)).astype(float)
        F[f"post_mix_T{T:g}"] = p
    nsyl = np.array([len(t) for t in toks], dtype=float)
    F["n_syl"] = nsyl
    F["tone_frac"] = np.array([ntone(t) / max(1, len(t)) for t in toks])
    F["n_cands"] = np.full(n, float(n))
    if K >= 2 and per[0] and per[1]:
        a, b = toks[index[per[0][0][0]]], toks[index[per[1][0][0]]]
        F["top_disagree"] = np.full(n, Levenshtein.distance(a, b) / max(1, len(a), len(b)))
    else:
        F["top_disagree"] = np.full(n, np.nan)
    F["mean_d"] = D.mean(1) / max(1.0, nsyl.mean())
    return cands, pd.DataFrame(F)


def build(systems, ids, refs=None):
    rows, meta = [], []
    for i in ids:
        cands, X = line_rows(systems, i)
        X.insert(0, "_id", i)
        X.insert(1, "_cand", cands)
        if refs is not None:
            r = refs[i].split()
            X["_err"] = [Levenshtein.distance(c.split(), r) for c in cands]
            X["_nref"] = len(r)
        rows.append(X)
    return pd.concat(rows, ignore_index=True)


FEATS = None
ROUNDS = 300
PARAMS = dict(objective="lambdarank", learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, bagging_fraction=0.8,
              bagging_freq=1, feature_fraction=0.8, lambda_l2=1.0, verbose=-1, lambdarank_truncation_level=4,
              num_threads=4)


def labels(df):
    """relevance: 0 errors more than the line's best -> 4, +1 -> 3, ... ; >= 4 more -> 0."""
    best = df.groupby("_id")["_err"].transform("min")
    return np.clip(4 - (df["_err"] - best), 0, 4).astype(int)


def fit(df, feats, seed=0):
    df = df.sort_values(["_id"], kind="stable")
    grp = df.groupby("_id", sort=False).size().values
    ds = lgb.Dataset(df[feats], labels(df), group=grp)
    return lgb.train(dict(PARAMS, seed=seed), ds, num_boost_round=ROUNDS)


def choose(df, pred):
    d = df.assign(_p=pred)
    return d.loc[d.groupby("_id")["_p"].idxmax()].set_index("_id")["_cand"].to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbest", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--groups_csv", default="data/train.csv", help="for speaker / chapter groups")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--apply", nargs="*", default=[])
    ap.add_argument("--out", default="")
    ap.add_argument("--oof_out", default="", help="write the out-of-fold val picks (id,text) for tools/cv_compare.py")
    a = ap.parse_args()
    S = [load(p) for p in a.nbest]
    ids = sorted(set.intersection(*[set(s) for s in S]))
    ref = pd.read_csv(a.ref, dtype={"id": str}, keep_default_na=False).set_index("id").loc[ids]
    refs = {i: syllabify(t) for i, t in zip(ids, ref["text"])}
    tr = pd.read_csv(a.groups_csv, dtype=str, keep_default_na=False).set_index("id")
    grp = {i: (tr.at[i, "speaker"] if tr.at[i, "group"] != "religious" else f"{tr.at[i, 'book']}_{tr.at[i, 'chapter']}")
           for i in ids}
    df = build(S, ids, refs)
    feats = [c for c in df.columns if not c.startswith("_")]
    print(f"{len(ids)} lines, {len(df)} candidates ({len(df) / len(ids):.1f}/line), {len(feats)} features, "
          f"{len(set(grp.values()))} groups", flush=True)
    sc = lambda h, sub: score([refs[i] for i in sub], [h[i] for i in sub], already_syl=True)  # noqa: E731
    oracle = df.loc[df.groupby("_id")["_err"].idxmin()].set_index("_id")["_cand"].to_dict()
    mbr = df.loc[df.groupby("_id")["mbr_T8"].idxmin()].set_index("_id")["_cand"].to_dict()
    tops = [{i: (s[i][0][0] if s[i] else "") for i in ids} for s in S]
    print("top-1s:", " ".join(f"{sc(t, ids):.4f}" for t in tops), f"| MBR(w eq, T8) {sc(mbr, ids):.4f} | oracle {sc(oracle, ids):.4f}")

    # grouped K-fold: whole groups go to one fold (balanced by line count)
    gl = pd.Series(grp).value_counts()
    fold_of, load_ = {}, [0] * a.folds
    for g, c in gl.items():
        f = int(np.argmin(load_))
        fold_of[g], load_[f] = f, load_[f] + c
    df["_fold"] = df["_id"].map(lambda i: fold_of[grp[i]])
    oof = np.zeros(len(df))
    for f in range(a.folds):
        trn, tst = df[df._fold != f], df[df._fold == f]
        p = np.mean([fit(trn, feats, s).predict(tst[feats]) for s in range(a.seeds)], 0)
        oof[tst.index] = p
    ch = choose(df, oof)
    if a.oof_out:
        pd.DataFrame({"id": ids, "text": [ch[i] for i in ids]}).to_csv(a.oof_out, index=False)
    per_fold = []
    for f in range(a.folds):
        sub = sorted(set(df[df._fold == f]._id))
        per_fold.append((sc(ch, sub), sc(mbr, sub)))
    gen = [i for i in ids if ref.at[i, "group"] != "religious"]
    bib = [i for i in ids if ref.at[i, "group"] == "religious"]
    print(f"CV rerank {sc(ch, ids):.4f} vs MBR {sc(mbr, ids):.4f} ({(sc(ch, ids) / sc(mbr, ids) - 1) * 100:+.1f} %) | "
          f"general {sc(ch, gen):.4f} vs {sc(mbr, gen):.4f} | bible {sc(ch, bib):.4f} vs {sc(mbr, bib):.4f}")
    print("per fold (rerank, MBR):", " ".join(f"({x:.4f},{y:.4f})" for x, y in per_fold))
    m = fit(df, feats, 0)
    imp = sorted(zip(m.feature_importance("gain"), feats), reverse=True)[:12]
    print("top features:", ", ".join(f"{n} {v:.0f}" for v, n in imp))

    if a.apply:
        T = [load(p) for p in a.apply]
        tids = sorted(set().union(*[set(s) for s in T]))
        dt = build(T, tids)
        models = [fit(df, feats, s) for s in range(a.seeds)]
        h = choose(dt, np.mean([mm.predict(dt[feats]) for mm in models], 0))
        pd.DataFrame({"id": tids, "text": [h.get(i, "") for i in tids]}).to_csv(a.out, index=False)
        print(f"-> {a.out} ({len(tids)} lines)")


if __name__ == "__main__":
    main()
