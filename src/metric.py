"""Leaderboard metric: weighted syllable error rate (lower is better).

From the challenge page: WER on syllables (both sides passed through syllabify()); every transcription is weighted by
sqrt(number of reference units); score = sum(weighted errors) / sum(weights).

DEFAULT = "rate" since the organisers' 25 Nov update (length-normalised, then sqrt-weighted). Before: "count", set from the day-1 probe on 21 Nov: "a" x 50 on every
test line scored 48.98 on the public board; predicted count 49.4, tser 1.80, rate 2.06.  The organisers' score.py
TSER = sum_i e_i / sum_i n_i is NOT the leaderboard despite the README (still reported for reference). The challenge page also mentions sqrt(n) weighting, so the alternatives stay:
  * "rate"  (default): sum_i sqrt(n_i) * (e_i / n_i)        / sum_i sqrt(n_i)
  * "rate_clip"      : same, with each line's rate capped at 1
  * "count"          : sum_i sqrt(n_i) * e_i                / sum_i sqrt(n_i)
  * "pooled"         : sum_i sqrt(n_i) * e_i                / sum_i sqrt(n_i) * n_i
A probe of "a" on every line cannot tell rate / rate_clip / pooled apart (all ~1.0).  The day-1 probe is
"a" repeated 50 times on every line: tools/make_probe.py prints what each reading predicts from the training
transcripts; the public score then identifies the reading.  Set DEFAULT_VARIANT accordingly.

Usage:
  python src/metric.py --ref data/train.csv --hyp runs/x/best/val_pred.csv
  The reference column holds RAW text (syllabified here); the prediction column 'text' of every file our scripts write
  is ALREADY syllabified and is not touched (syllabify() is not idempotent: re-applying it corrupts tone digits).
  Use --hyp_raw if a prediction file holds raw text.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from syllabify import syllabify  # noqa: E402


def edit_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def line_errors(ref_syl: str, hyp_syl: str) -> tuple[int, int]:
    r, h = ref_syl.split(), hyp_syl.split()
    return edit_distance(r, h), len(r)


DEFAULT_VARIANT = "rate"  # 25 Nov 23:52 organisers switched to length-normalised (was "count")
VARIANTS = ("tser", "rate", "rate_clip", "count", "pooled")


def score(refs, hyps, already_syl: bool = False, variant: str = DEFAULT_VARIANT, return_parts: bool = False,
          hyp_syl: bool | None = None):
    """already_syl: both sides syllabified.  hyp_syl overrides it for the predictions only."""
    hyp_syl = already_syl if hyp_syl is None else hyp_syl
    num = den = 0.0
    parts = []
    for ref, hyp in zip(refs, hyps):
        rs = ref if already_syl else syllabify(ref)
        hs = hyp if hyp_syl else syllabify(hyp)
        e, n = line_errors(rs, hs)
        if variant == "tser":  # official: total syllable edits / total reference syllables (no cap, no weights)
            num, den = num + e, den + n
            parts.append((e, n, e / n if n else 0.0))
            continue
        if n == 0:
            parts.append((e, n, 0.0))
            continue
        w = math.sqrt(n)
        if variant == "rate":
            num, den = num + w * e / n, den + w
        elif variant == "rate_clip":
            num, den = num + w * min(1.0, e / n), den + w
        elif variant == "count":
            num, den = num + w * e, den + w
        elif variant == "pooled":
            num, den = num + w * e, den + w * n
        else:
            raise ValueError(variant)
        parts.append((e, n, e / n))
    s = num / den if den else 0.0
    return (s, parts) if return_parts else s


def tone_free(s: str) -> str:
    """Syllables with the tone digit removed: tells tone errors apart from segment errors."""
    return " ".join(t.rstrip("0123456789") for t in s.split())


def breakdown(refs, hyps, already_syl: bool = False, hyp_syl: bool | None = None) -> dict:
    hyp_syl = already_syl if hyp_syl is None else hyp_syl
    rs = [r if already_syl else syllabify(r) for r in refs]
    hs = [h if hyp_syl else syllabify(h) for h in hyps]
    full = score(rs, hs, already_syl=True)
    notone = score([tone_free(r) for r in rs], [tone_free(h) for h in hs], already_syl=True)
    return {"score": full, "score_ignoring_tones": notone, "tone_share_of_errors": (full - notone) / full if full else 0}


if __name__ == "__main__":
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--ref_col", default="text")
    ap.add_argument("--hyp_col", default="text")
    ap.add_argument("--ref_syl", action="store_true", help="the reference column is already syllabified")
    ap.add_argument("--hyp_raw", action="store_true", help="the prediction column is raw text (syllabify it)")
    ap.add_argument("--variant", default=DEFAULT_VARIANT, choices=VARIANTS)
    a = ap.parse_args()
    ref = pd.read_csv(a.ref, dtype=str, keep_default_na=False)
    hyp = pd.read_csv(a.hyp, dtype=str, keep_default_na=False)
    m = ref.merge(hyp, on=a.id_col, suffixes=("_ref", "_hyp"), how="left")
    rc = a.ref_col + "_ref" if a.ref_col == a.hyp_col else a.ref_col
    hc = a.hyp_col + "_hyp" if a.ref_col == a.hyp_col else a.hyp_col
    missing = m[hc].isna().sum()
    if missing:
        print(f"WARNING: {missing} reference lines have no prediction (scored as empty)")
    m[hc] = m[hc].fillna("")
    hs = not a.hyp_raw
    print(f"score ({a.variant}) = {score(m[rc], m[hc], a.ref_syl, a.variant, hyp_syl=hs):.5f}  on {len(m)} lines"
          f"   [tser {score(m[rc], m[hc], a.ref_syl, 'tser', hyp_syl=hs):.5f}]")
    print(breakdown(m[rc].tolist(), m[hc].tolist(), a.ref_syl, hyp_syl=hs))
    gcol = "group_ref" if "group_ref" in m else ("group" if "group" in m else None)
    if gcol:
        for g, sub in m.groupby(gcol):
            print(f"   tier {g!s:20s} n={len(sub):6d}  {score(sub[rc], sub[hc], a.ref_syl, a.variant, hyp_syl=hs):.5f}")
