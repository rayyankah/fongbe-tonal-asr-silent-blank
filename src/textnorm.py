"""Training targets, the CTC vocabulary, and conversions between the three text forms.

All targets start from the OFFICIAL normalisation (normalize.tonal_target: NFD, lower case, look-alike letters fixed,
punctuation / digits / elision apostrophes removed, tones kept), exactly what the score sees.

target modes (train_ctc.py --target):
  nfd : tonal_target(text) (NFD). Tone marks are SEPARATE tokens (e + U+0301): the base letter is shared and the tone
        is its own symbol. This is the organisers' starter-notebook target.
  nfc : NFC of the same. Each tone-marked vowel is ONE token (é, è, ě ... separate classes).
  syl : syllabify(text) -> "un nɔ1 ɖu nu3": the metric's own form; tone = digit token, spaces = syllable breaks.
        (CHARACTER-level CTC over that string: lost to nfd on XLS-R and w2v-BERT.)
  sylu: SYLLABLE-UNIT CTC: the same syllabified string, but every tone-marked syllable ("nɔ1", "ɖu", "nu3") is ONE
        CTC token (≈1.8k classes + <unk>). ~3x shorter sequences on the 25 Hz adapter grid; one token = one scored unit.

Two outputs per prediction (infer_cpu.py writes both):
  transcription : PLAIN Fongbe text (what score.py and the organisers' measure_frugality.py expect: they syllabify it
                  themselves; feeding them syllabified text would erase every tone, since digits are stripped);
  text          : syllabify(transcription), the submission's Target column.
For syl models, syl_to_plain() rebuilds plain text such that syllabify(syl_to_plain(s)) == s (checked on all
training transcripts by `python src/textnorm.py`).
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from normalize import tonal_target
from syllabify import syllabify

BLANK, UNK, SPACE = "<blank>", "<unk>", "|"
UNIT_MODES = ("sylu",)
_UNIT_CACHE: dict = {}


def is_unit_vocab(vocab) -> bool:
    """True for a syllable-unit vocabulary (multi-character tokens); works on vocab {tok: id} or inverse {id: tok}."""
    k = id(vocab)
    if k not in _UNIT_CACHE:
        toks = vocab.values() if vocab and isinstance(next(iter(vocab)), int) else vocab.keys()
        _UNIT_CACHE[k] = any(len(t) > 1 and t not in (BLANK, UNK, SPACE) and not t.startswith("<") for t in toks)
    return _UNIT_CACHE[k]
DIGIT_TONE = {"1": "́", "2": "̀", "3": "̌", "4": "̂", "5": "̄"}
VOWELS = set("aeiouɛɔə")


def to_target(text: str, mode: str) -> str:
    if mode in ("syl",) + UNIT_MODES:
        return syllabify(text)
    t = tonal_target(str(text))
    return unicodedata.normalize("NFC", t) if mode == "nfc" else t


def syl_to_plain(syl: str) -> str:
    """'un nɔ1 ɖu nu3' -> 'un nɔ́ ɖu nǔ' (one word per syllable: word splitting does not change the score)."""
    words = []
    for tok in syl.split():
        base = tok.rstrip("12345")
        marks = "".join(DIGIT_TONE[d] for d in tok[len(base):])
        b = unicodedata.normalize("NFD", base)
        if not marks:
            words.append(base)
            continue
        idx = next((i for i, c in enumerate(b) if c in VOWELS), None)
        if idx is None:  # syllabic consonant carrying the tone (ń): the mark goes after its letter
            idx = len(b.rstrip("̀́̂̃̄̌")) - 1
        j = idx + 1  # after the vowel and the non-tonal marks already on it
        while j < len(b) and unicodedata.combining(b[j]):
            j += 1
        words.append(unicodedata.normalize("NFC", b[:j] + marks + b[j:]))
    return " ".join(words)


def to_plain(pred: str, mode: str) -> str:
    pred = " ".join(pred.split())
    return syl_to_plain(pred) if mode in ("syl",) + UNIT_MODES else unicodedata.normalize("NFC", pred)


def output_to_submission_text(pred: str, mode: str) -> str:
    """The submission's Target: always the syllabified form."""
    pred = " ".join(pred.split())
    return pred if mode in ("syl",) + UNIT_MODES else syllabify(pred)


def build_vocab(targets, unit: bool = False) -> dict[str, int]:
    if unit:  # one token per syllable (sorted: deterministic ids)
        vocab = {BLANK: 0, UNK: 1, SPACE: 2}
        for tok in sorted({tok for t in targets for tok in t.split()}):
            vocab.setdefault(tok, len(vocab))
        return vocab
    chars = sorted({c for t in targets for c in t if c != " "})
    vocab = {BLANK: 0, UNK: 1, SPACE: 2}
    for c in chars:
        vocab.setdefault(c, len(vocab))
    return vocab


def encode(t: str, vocab: dict[str, int]) -> list[int]:
    if is_unit_vocab(vocab):
        return [vocab.get(tok, vocab[UNK]) for tok in t.split()]
    return [vocab[SPACE] if c == " " else vocab.get(c, vocab[UNK]) for c in t]


def decode_ids(ids, inv: dict[int, str]) -> str:
    if is_unit_vocab(inv):  # syllable units: collapse repeats, drop blanks / <unk> / separators, join with spaces
        out, prev = [], None
        for i in ids:
            i = int(i)
            if i != prev and i != 0 and inv[i] not in (UNK, SPACE):
                out.append(inv[i])
            prev = i
        return " ".join(out)
    out, prev = [], None
    for i in ids:
        i = int(i)
        if i != prev and i != 0:
            out.append(" " if inv[i] == SPACE else ("" if inv[i] == UNK else inv[i]))
        prev = i
    return " ".join("".join(out).split())


def save_vocab(vocab, path: Path):
    path.write_text(json.dumps(vocab, ensure_ascii=False, indent=0), encoding="utf-8")


def load_vocab(path: Path) -> dict[str, int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":  # round-trip check on every training transcript
    import glob

    import pandas as pd

    texts = []
    for f in glob.glob(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "Train_*.csv")):
        texts += pd.read_csv(f, dtype=str, keep_default_na=False)["transcription"].tolist()
    bad = [t for t in texts if syllabify(syl_to_plain(syllabify(t))) != syllabify(t)]
    bad_nfd = [t for t in texts if syllabify(to_target(t, "nfd")) != syllabify(t)]
    bad_nfc = [t for t in texts if syllabify(to_target(t, "nfc")) != syllabify(t)]
    print(f"{len(texts)} transcripts: syl->plain round trip fails on {len(bad)}; nfd target changes the score form "
          f"on {len(bad_nfd)}; nfc on {len(bad_nfc)}")
    for t in bad[:5]:
        print("  ", repr(t[:80]), "|", syllabify(t)[:60], "|", syllabify(syl_to_plain(syllabify(t)))[:60])
