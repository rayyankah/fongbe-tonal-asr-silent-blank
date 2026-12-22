"""5 grouped folds, seed 42 -> data/folds.csv (id, fold) + data/val0_cpu.csv (the fixed CPU-CV subset of fold 0).

Grouping (--group_by):
  speaker+text (auto default): a speaker never sits on both sides AND identical sentences stay together.  Read speech
                often reuses prompts across many speakers, which can chain almost everything into one giant group;
                if the largest group exceeds --max_group_share of the data, auto falls back to `speaker` and warns.
  speaker     : speakers kept apart; identical sentences may sit on both sides (only fine if the test shares
                sentences with train too: check, e.g. Bible verses).
  text        : identical sentences kept apart (when there is no speaker column).
Folds are filled greedily (biggest groups first, into the emptiest fold) so tiers spread evenly.
Everyone must use the same file: compare the printed sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import unicodedata

import numpy as np
import pandas as pd


def norm_text(t: str) -> str:
    t = unicodedata.normalize("NFD", str(t).lower())
    return " ".join("".join(c for c in t if c.isalnum() or c.isspace()).split())


def components(keys_a, keys_b) -> list[str]:
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ka, kb in zip(keys_a, keys_b):
        ra, rb = find(ka), find(kb)
        if ra != rb:
            parent[ra] = rb
    return [find(k) for k in keys_a]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--out", default="data/folds.csv")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group_by", default="auto", choices=["auto", "speaker+text", "speaker", "text", "id"])
    ap.add_argument("--max_group_share", type=float, default=0.05)
    ap.add_argument("--cpu_cv_hours", type=float, default=3.0, help="size of the fixed int8-CPU CV subset of fold 0")
    ap.add_argument("--scheme", default="auto", choices=["auto", "official", "grouped"],
                    help="auto = official when the recommended_validation column exists")
    ap.add_argument("--val_books", default="1KI", help="religious books held out in fold 0 (comma list)")
    a = ap.parse_args()
    df = pd.read_csv(a.train, dtype=str, keep_default_na=False)
    has_spk = df["speaker"].astype(str).str.len().gt(0).mean() > 0.9
    txt = "t:" + df["text"].map(norm_text)
    spk = "s:" + df["speaker"].astype(str)
    how = a.group_by
    if how == "auto":
        how = "speaker+text" if has_spk else "text"
    if how in ("speaker+text", "speaker") and not has_spk:
        raise SystemExit("no usable speaker column: use --group_by text")
    gid = {"speaker+text": lambda: components(list(spk), list(txt)), "speaker": lambda: list(spk),
           "text": lambda: list(txt), "id": lambda: list(df["id"])}[how]()
    share = pd.Series(gid).value_counts(normalize=True).iloc[0]
    if a.group_by == "auto" and how == "speaker+text" and share > a.max_group_share:
        print(f"!! speaker+text chains {share:.0%} of the data into one group (shared prompts): falling back to "
              f"speaker-only grouping; identical sentences can now sit on both sides of the fold")
        how, gid = "speaker", list(spk)
        share = pd.Series(gid).value_counts(normalize=True).iloc[0]
    df["_g"] = gid
    rng = np.random.default_rng(a.seed)
    official = a.scheme == "official" or (a.scheme == "auto" and "recommended_validation" in df.columns)
    if official:
        # fold 0 = the organisers' held-out voices (reliable, recommended_validation = 1, unseen like the test's 60
        # voices) + whole held-out Bible books (the test's religious part holds out whole books). Uncertain data is
        # never validation (its tones are not trusted). Folds 1..k-1 hold everything else, grouped as above.
        rv = df["recommended_validation"].astype(str) if "recommended_validation" in df else pd.Series("", index=df.index)
        book = df["book"].astype(str) if "book" in df else pd.Series("", index=df.index)
        val = ((df["group"] == "reliable") & (rv == "1")) | ((df["group"] == "religious") & book.isin(a.val_books.split(",")))
        first = 1
    else:
        val = pd.Series(False, index=df.index)
        first = 0
    sizes = np.zeros(a.k)
    fold = {}
    gsize = df[~val].groupby("_g").size().sample(frac=1, random_state=a.seed).sort_values(ascending=False, kind="stable")
    for g, n in gsize.items():
        f = first + int(np.argmin(sizes[first:] + rng.random(a.k - first) * 1e-6))
        fold[g] = f
        sizes[f] += n
    df["fold"] = df["_g"].map(fold)
    df.loc[val, "fold"] = 0
    df["fold"] = df["fold"].astype(int)
    if official:
        print(f"OFFICIAL scheme: fold 0 = recommended_validation voices + religious books {a.val_books}")
    df[["id", "fold"]].to_csv(a.out, index=False)
    print(f"grouped by {how}: {df['_g'].nunique()} groups (largest {share:.1%} of lines); "
          f"fold sizes {np.bincount(df['fold'], minlength=a.k).tolist()}")
    print(df.groupby(["fold", "group"]).size().unstack(fill_value=0))
    seen = set(df.loc[df["fold"] != 0, "text"].map(norm_text))
    v0 = df[df["fold"] == 0]
    print(f"fold-0 lines whose exact sentence also occurs in folds 1-4: {v0['text'].map(norm_text).isin(seen).mean():.1%}")
    print("sha256", hashlib.sha256(open(a.out, "rb").read()).hexdigest()[:16])

    # the SAME fold-0 lines for every experiment's int8 single-thread CPU score, stratified by tier
    v = v0.copy()
    v["duration"] = pd.to_numeric(v["duration"], errors="coerce") if "duration" in v else np.nan
    v = v[v["duration"].notna() & v["path"].astype(bool)]
    frac = min(1.0, a.cpu_cv_hours * 3600 / max(v["duration"].sum(), 1e-9))
    sub = v.groupby("group", group_keys=False).sample(frac=frac, random_state=a.seed)
    cols = [c for c in ("id", "path", "text", "duration", "group", "speaker") if c in sub.columns]
    dst = a.out.replace("folds.csv", "val0_cpu.csv")
    sub[cols].to_csv(dst, index=False)
    print(f"CPU-CV subset: {len(sub)} lines, {sub['duration'].sum() / 3600:.2f} h, tiers "
          f"{sub['group'].value_counts().to_dict()} -> {dst}")


if __name__ == "__main__":
    main()
