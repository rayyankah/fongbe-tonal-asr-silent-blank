"""Tone relabelling of Train_uncertain by a 3-way vote: human transcript + two fold-0 models' greedy outputs.

Per clip (H = human syllables, A/B = model syllables, all in the scorer's form "base[tone digits]"):
  d_a, d_b = toneless syllable edit distance(H, A|B) / len(H)
  drop the clip if min(d_a, d_b) > --tau_drop (the transcript does not match the audio), if it is empty, or if the
  relabelled text has a syllable unit / character outside the students' vocabularies;
  otherwise keep the HUMAN segments (and word boundaries) and set each syllable's tone by vote: when the syllable is
  aligned (same toneless base) in both A and B and A's tone == B's tone, take it; else keep the human tone.
The new tone is written back into the human orthographic text (official normalisation, NFC), so every target mode
(nfc / nfd / sylu) reads it, and syllabify(new_text) is checked to equal the voted syllables.
Writes id,path,text,group,speaker,duration,protocol,source,d_a,d_b,n_syl,n_changed
(source = vote: both students | vote_nfc: char model only (a syllable outside the unit vocab) | vote_sylu | drop_*).
  python tools/relabel_vote.py --unc unc_prepped.csv --a "g21/*greedy.shard*.csv" --b "g22/*greedy.shard*.csv" \
      --vocab_nfc g21/vocab.json --vocab_sylu g22/vocab.json --out data/unc_rl.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from official_syllabify import TONE_DIGIT, TONES, VOWELS, _units, syllabify, tonal_target  # noqa: E402

DIGIT_MARK = {d: m for m, d in TONE_DIGIT.items()}


def split_tok(tok: str):
    base = tok.rstrip("12345")
    return base, tok[len(base):]


def word_syllables(word: str):
    """Mirror of official syllables() for ONE normalised word: [(base, tone_marks, tone_unit_index or None)]."""
    u = _units(word)
    res, i, onset = [], 0, ""
    while i < len(u):
        b, m = u[i]
        tone = "".join(sorted(x for x in m if x in TONES))
        other = "".join(x for x in m if x not in TONES)
        if b in VOWELS:
            base = onset + b + other
            onset = ""
            ti = i
            if i + 1 < len(u) and u[i + 1][0] == "n" and not u[i + 1][1] and (i + 2 >= len(u) or u[i + 2][0] not in VOWELS):
                base += "n"
                i += 1
            res.append((base, tone, ti))
            i += 1
        elif tone:
            res.append((onset + b + other, tone, i))
            onset = ""
            i += 1
        else:
            onset += b + other
            i += 1
    if onset:
        res.append((onset, "", None))
    return res, u


def retone(text: str, new_digits: list[str]):
    """Rewrite the tone marks of `text` (normalised) so that its syllables carry new_digits (one per syllable).
    A change on a syllable without a tone-bearing unit (a trailing consonant cluster) is skipped.
    Returns (new NFC text, digits actually written), or (None, None) if the syllable count does not match."""
    words = tonal_target(text).split()
    out_words, k, applied = [], 0, []
    for w in words:
        syls, u = word_syllables(w)
        units = [[b, list(m)] for b, m in u]
        for base, tone, ti in syls:
            if k >= len(new_digits):
                return None, None
            want = new_digits[k]
            k += 1
            have = "".join(TONE_DIGIT[t] for t in tone)
            if want == have or ti is None:
                applied.append(have)
                continue
            applied.append(want)
            marks = units[ti][1]
            new_marks = [DIGIT_MARK[d] for d in want]
            pos = next((j for j, x in enumerate(marks) if x in TONES), None)
            kept = [x for x in marks if x not in TONES]
            if pos is None:
                units[ti][1] = kept + new_marks
            else:  # put the new tone where the old one was (relative to the other marks)
                n_other_before = sum(1 for x in marks[:pos] if x not in TONES)
                units[ti][1] = kept[:n_other_before] + new_marks + kept[n_other_before:]
        out_words.append("".join(b + "".join(m) for b, m in units))
    if k != len(new_digits):
        return None, None
    return unicodedata.normalize("NFC", " ".join(out_words)), applied


def align(h: list[str], m: list[str]):
    """Levenshtein distance + {i_h: j_m} for aligned EQUAL tokens (one DP, plain lists)."""
    n, k = len(h), len(m)
    if not n or not k:
        return max(n, k), {}
    d = [list(range(k + 1))] + [[i] + [0] * k for i in range(1, n + 1)]
    for i in range(1, n + 1):
        hi, row, prev = h[i - 1], d[i], d[i - 1]
        for j in range(1, k + 1):
            c = prev[j - 1] + (hi != m[j - 1])
            a = prev[j] + 1
            b = row[j - 1] + 1
            row[j] = c if c <= a and c <= b else (a if a <= b else b)
    out, i, j = {}, n, k
    while i > 0 and j > 0:
        if h[i - 1] == m[j - 1] and d[i][j] == d[i - 1][j - 1]:
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j - 1] + 1:
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return d[n][k], out


def load_hyps(pat):
    d = {}
    files = sorted(glob.glob(pat))
    if not files:
        sys.exit(f"no files for {pat}")
    for f in files:
        c = pd.read_csv(f, dtype={"id": str, "hyp": str}, keep_default_na=False)
        d.update(zip(c.id, c.hyp))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unc", required=True, help="prepped uncertain rows (id,path,text,group,speaker,duration,...)")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--vocab_nfc", default="")
    ap.add_argument("--vocab_sylu", default="")
    ap.add_argument("--tau_drop", type=float, default=0.30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = pd.read_csv(a.unc, dtype={"id": str}, keep_default_na=False)
    A, B = load_hyps(a.a), load_hyps(a.b)
    vn = set(json.loads(Path(a.vocab_nfc).read_text(encoding="utf-8"))) if a.vocab_nfc else None
    vs = set(json.loads(Path(a.vocab_sylu).read_text(encoding="utf-8"))) if a.vocab_sylu else None
    rows, stats = [], {"syl": 0, "changed": 0, "both_aligned": 0, "agree_models": 0}
    for r in t.itertuples(index=False):
        hs = syllabify(r.text).split()
        base = dict(id=r.id, path=r.path, group="uncertain", speaker=getattr(r, "speaker", ""), duration=r.duration,
                    protocol=getattr(r, "protocol", ""), text=r.text, d_a=np.nan, d_b=np.nan, n_syl=len(hs), n_changed=0)
        if not hs:
            rows.append({**base, "source": "drop_empty"})
            continue
        if r.id not in A or r.id not in B:
            rows.append({**base, "source": "drop_nohyp"})
            continue
        ha = [split_tok(x) for x in A[r.id].split()]
        hb = [split_tok(x) for x in B[r.id].split()]
        hh = [split_tok(x) for x in hs]
        hbase = [x[0] for x in hh]
        abase, bbase = [x[0] for x in ha], [x[0] for x in hb]
        ea, ma = align(hbase, abase)
        eb, mb = align(hbase, bbase)
        d_a, d_b = ea / len(hbase), eb / len(hbase)
        base.update(d_a=round(d_a, 4), d_b=round(d_b, 4))
        if min(d_a, d_b) > a.tau_drop:
            rows.append({**base, "source": "drop_mismatch"})
            continue
        new = []
        for i, (bs, tn) in enumerate(hh):
            if i in ma and i in mb:
                stats["both_aligned"] += 1
                ta, tb = ha[ma[i]][1], hb[mb[i]][1]
                if ta == tb:
                    stats["agree_models"] += 1
                    new.append(ta)
                    continue
            new.append(tn)
        stats["syl"] += len(hh)
        txt, new = retone(r.text, new)
        if txt is None:
            rows.append({**base, "source": "drop_retone"})
            continue
        nch = sum(1 for (bs, tn), nt in zip(hh, new) if tn != nt)
        want = " ".join(bs + nt for (bs, _), nt in zip(hh, new))
        if syllabify(txt) != want:
            rows.append({**base, "source": "drop_check"})
            continue
        oov_s = vs is not None and any(x not in vs for x in want.split())
        oov_n = vn is not None and any(c not in vn for c in txt.replace(" ", ""))
        # vote = usable by both students; vote_nfc = only the char (nfc) model; vote_sylu = only the syllable-unit model
        src = "drop_oov" if (oov_s and oov_n) else ("vote_nfc" if oov_s else ("vote_sylu" if oov_n else "vote"))
        if src != "drop_oov":
            stats["changed"] += nch
        rows.append({**base, "text": txt, "n_changed": nch, "source": src})
    o = pd.DataFrame(rows)
    o["duration"] = pd.to_numeric(o["duration"], errors="coerce")
    print("clips by source:", o.source.value_counts().to_dict())
    print("hours by source:", o.groupby("source").duration.sum().div(3600).round(1).to_dict())
    kept = o[o.source.str.startswith("vote")]
    print(f"syllables in kept-candidates {stats['syl']}, aligned in both models {stats['both_aligned']}, "
          f"models agree on tone {stats['agree_models']}, tones changed {stats['changed']} "
          f"({stats['changed'] / max(1, stats['syl']):.1%})")
    for p, g in o.groupby("protocol"):
        q = np.nanquantile(np.minimum(g.d_a, g.d_b), [0.1, 0.25, 0.5, 0.75, 0.9]).round(3)
        print(f"  {p}: n {len(g)}  min(d_a,d_b) quantiles 10/25/50/75/90% {q}  kept {int(g.source.str.startswith('vote').sum())}"
              f"  changed-tone share {g.n_changed.sum() / max(1, g.n_syl[g.source.str.startswith('vote')].sum()):.1%}")
    o.to_csv(a.out, index=False)
    print(f"-> {a.out}: {len(kept)} kept clips, {kept.duration.sum() / 3600:.1f} h")


if __name__ == "__main__":
    main()
