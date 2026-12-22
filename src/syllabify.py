"""Fongbe syllabifier used by the metric.

!!! PROVISIONAL !!!  The organisers publish the official `syllabify()` with the data.  As soon as it is available:
  1. save it as  src/official_syllabify.py  (keep its function name `syllabify`);
  2. run  python src/syllabify.py --selftest  -> it then reports "using OFFICIAL syllabify";
  3. never build a submission with the provisional version (check_submission.py refuses unless --allow_provisional).

The provisional rules are inferred from the single example on the challenge page:
    "Un nɔ́ ɖu nǔ"  ->  "un nɔ1 ɖu nu3"
  * lower-case, Unicode-normalise, drop punctuation;
  * split every word into syllables  (onset consonants + one vowel + optional nasal 'n' coda);
  * remove tone diacritics from the vowel and append the tone as a digit at the end of the syllable;
    acute (high) = 1 and caron (rising) = 3 are CONFIRMED by the example; grave = 2 and circumflex = 4 / macron = 5
    are GUESSES.  Unmarked syllables get no digit.
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata

TONE_DIGIT = {
    "́": "1",  # acute  (confirmed: nɔ́ -> nɔ1)
    "̀": "2",  # grave  (guess)
    "̌": "3",  # caron  (confirmed: nǔ -> nu3)
    "̂": "4",  # circumflex (guess)
    "̄": "5",  # macron (guess)
}
VOWELS = set("aeiouɛɔə")
_PUNCT = re.compile(r"[^\w\s̀-ͯ'’-]", re.UNICODE)


def _syllables_of_word(word: str) -> list[str]:
    """word is NFD, lower-case.  Returns syllables with tone digits."""
    # group base characters with their combining marks
    units: list[tuple[str, str]] = []  # (base, marks)
    for ch in word:
        if unicodedata.combining(ch):
            if units:
                b, m = units[-1]
                units[-1] = (b, m + ch)
            continue
        units.append((ch, ""))
    sylls: list[str] = []
    cur, tone, seen_vowel = "", "", False
    i = 0
    while i < len(units):
        base, marks = units[i]
        tone_marks = "".join(TONE_DIGIT[c] for c in marks if c in TONE_DIGIT)
        other = "".join(c for c in marks if c not in TONE_DIGIT)
        if base in VOWELS:
            if seen_vowel:  # a second vowel starts a new syllable
                sylls.append(cur + tone)
                cur, tone = "", ""
            cur += base + other
            tone = tone_marks[:1] or tone
            seen_vowel = True
        elif base == "n" and seen_vowel and (i + 1 == len(units) or units[i + 1][0] not in VOWELS):
            cur += base + other  # nasal coda: an / ɛn / un
            tone = tone_marks[:1] or tone
        else:
            if seen_vowel:
                sylls.append(cur + tone)
                cur, tone, seen_vowel = "", "", False
            cur += base + other
            tone = tone_marks[:1] or tone
        i += 1
    if cur:
        sylls.append(cur + tone)
    return [unicodedata.normalize("NFC", s) for s in sylls if s.strip("'’-")]


def provisional_syllabify(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = unicodedata.normalize("NFD", text)
    text = _PUNCT.sub(" ", text)
    out: list[str] = []
    for w in text.split():
        w = w.strip("'’-")
        if w:
            out.extend(_syllables_of_word(w))
    return " ".join(out)


try:  # the official function wins whenever it is present
    from official_syllabify import syllabify as _official  # type: ignore

    OFFICIAL = True
except Exception:  # noqa: BLE001
    try:
        from src.official_syllabify import syllabify as _official  # type: ignore

        OFFICIAL = True
    except Exception:  # noqa: BLE001
        _official = None
        OFFICIAL = False


def syllabify(text: str) -> str:
    return _official(text) if OFFICIAL else provisional_syllabify(text)


def _selftest() -> int:
    ex = "Un nɔ́ ɖu nǔ"
    want = "un nɔ1 ɖu nu3"
    got = syllabify(ex)
    print("using", "OFFICIAL syllabify" if OFFICIAL else "PROVISIONAL syllabify (replace with the official one!)")
    print(f"{ex!r} -> {got!r}  ({'OK' if got == want else 'MISMATCH, want ' + repr(want)})")
    idem = syllabify(got) == got
    print("idempotent on its own output:", idem, "(if False, never re-syllabify a syllabified model output)")
    return 0 if got == want else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("text", nargs="*")
    a = ap.parse_args()
    if a.selftest or not a.text:
        sys.exit(_selftest())
    print(syllabify(" ".join(a.text)))
