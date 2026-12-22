"""CTC beam search + our pure-Python n-gram LM (src/ngram_lm.py), on saved log-probs (infer_cpu.py --save_logprobs).

  # tune alpha/beta on HALF of val0 (select) and report the OTHER half (honest), plus timing per audio second:
  python src/lm_decode.py tune --lp_dir runs/e01_xlsr16_nfd_f0/lp_val0 --vocab runs/.../best/vocab.json \
      --ref data/val0_cpu.csv --lm runs/lm/rr3.pkl.gz --target nfd
  # decode a directory of log-probs with fixed parameters into a prediction csv (id,text = syllabified):
  python src/lm_decode.py decode --lp_dir ... --vocab ... --lm ... --alpha 0.5 --beta 1.0 --out pred.csv

Greedy decoding of the same log-probs is reported as the baseline (it equals infer_cpu.py's output).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ngram_lm import EOS, NgramLM  # noqa: E402
from textnorm import BLANK, SPACE, UNK, decode_ids, is_unit_vocab, load_vocab, output_to_submission_text  # noqa: E402

LOG10_TO_LN = 1.0 / math.log10(math.e)
AVG_TOKEN_LEN = 6


def make_lm_class():
    from pyctcdecode.language_model import AbstractLanguageModel
    from pygtrie import CharTrie

    class PyNgramLanguageModel(AbstractLanguageModel):
        """pyctcdecode language model backed by NgramLM; state = tuple of previous word ids."""

        def __init__(self, lm: NgramLM, alpha=0.5, beta=1.0, unk_score_offset=-10.0, score_boundary=True):
            self.lm = lm
            self._trie = CharTrie.fromkeys([w for w in lm.words if not w.startswith("<")])
            self.alpha, self.beta, self.unk_score_offset, self.score_boundary = alpha, beta, unk_score_offset, score_boundary

        @property
        def order(self) -> int:
            return self.lm.order

        def get_start_state(self):
            return (self.lm.bos,) if self.score_boundary else ()

        def score_partial_token(self, partial_token: str) -> float:
            is_oov = int(self._trie.has_node(partial_token) == 0)
            s = self.unk_score_offset * is_oov
            if len(partial_token) > AVG_TOKEN_LEN:
                s = s * len(partial_token) / AVG_TOKEN_LEN
            return s

        def score(self, prev_state, word: str, is_last_word: bool = False):
            lm = self.lm
            w = lm.wid.get(word, lm.unk)
            s = lm.score_ids(prev_state, w)
            if w == lm.unk:
                s += self.unk_score_offset
            end = lm.next_state(prev_state, w)
            if is_last_word and self.score_boundary:
                s += lm.score_ids(end, lm.eos)
            return self.alpha * s * LOG10_TO_LN + self.beta, end

        def reset_params(self, **p):
            for k in ("alpha", "beta", "unk_score_offset"):
                if p.get(k) is not None:
                    setattr(self, k, float(p[k]))

    return PyNgramLanguageModel


def labels_from_vocab(vocab: Dict[str, int]) -> List[str]:
    inv = {i: c for c, i in vocab.items()}
    if is_unit_vocab(vocab):  # syllable units: BPE-style labels, every syllable starts a new "word" for the LM
        return ["" if inv[i] == BLANK else "<unk>" if inv[i] == UNK else "▁" if inv[i] == SPACE else "▁" + inv[i]
                for i in range(len(inv))]
    out = []
    for i in range(len(inv)):
        c = inv[i]
        out.append("" if c == BLANK else " " if c == SPACE else "⁇" if c == UNK else c)
    return out


def build_decoder(vocab, lm: NgramLM | None, alpha, beta, unk_offset=-10.0):
    from pyctcdecode.alphabet import Alphabet
    from pyctcdecode.decoder import BeamSearchDecoderCTC

    labels = labels_from_vocab(vocab)
    alphabet = Alphabet.build_alphabet(labels) if is_unit_vocab(vocab) else Alphabet(labels, False)
    lang = make_lm_class()(lm, alpha, beta, unk_offset) if lm is not None else None
    return BeamSearchDecoderCTC(alphabet, lang)


def clean(text: str) -> str:
    return " ".join(text.replace("▁⁇▁", " ").replace("⁇", "").replace("▁", " ").split())


def load_lps(lp_dir, ids):
    return {i: np.load(Path(lp_dir) / f"{i}.npy").astype(np.float32) for i in ids}


def decode_all(dec, lps, ids, beam_width, target, token_min_logp=-5.0, prune_logp=-10.0):
    t = time.perf_counter()
    out = {}
    for i in ids:
        out[i] = output_to_submission_text(clean(dec.decode(lps[i], beam_width=beam_width, token_min_logp=token_min_logp,
                                                            beam_prune_logp=prune_logp)), target)
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tune", "decode", "nbest"):
        p = sub.add_parser(name)
        p.add_argument("--lp_dir", required=True)
        p.add_argument("--vocab", required=True)
        p.add_argument("--lm", default="")
        p.add_argument("--target", default="nfd")
        p.add_argument("--beam", type=int, default=32)
        p.add_argument("--unk", type=float, default=-10.0)
        p.add_argument("--token_min_logp", type=float, default=-5.0, help="pyctcdecode: skip chars below this frame log-prob")
        p.add_argument("--prune_logp", type=float, default=-10.0, help="pyctcdecode: drop beams this far below the best")
        if name == "tune":
            p.add_argument("--ref", required=True)
            p.add_argument("--alphas", default="0.3,0.5,0.7,0.9")
            p.add_argument("--betas", default="0.0,1.0,2.0")
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--out_json", default="")
        else:
            if name == "nbest":
                p.add_argument("--n", type=int, default=8, help="hypotheses kept per utterance")
            p.add_argument("--alpha", type=float, default=0.5)
            p.add_argument("--beta", type=float, default=1.0)
            p.add_argument("--csv", default="", help="ids to decode (default: every .npy in lp_dir)")
            p.add_argument("--out", required=True)
    a = ap.parse_args()

    import pandas as pd

    from metric import score as metric_score

    vocab = load_vocab(Path(a.vocab))
    inv = {v: k for k, v in vocab.items()}
    lm = NgramLM.load(a.lm) if a.lm else None
    if a.cmd == "nbest":  # top-N syllabified hypotheses + total (acoustic + LM) beam score, for MBR system combination
        ids = (pd.read_csv(a.csv, dtype={"id": str})["id"].tolist() if a.csv
               else sorted(p.stem for p in Path(a.lp_dir).glob("*.npy")))
        dec = build_decoder(vocab, lm, a.alpha, a.beta, a.unk)
        with open(a.out, "w", encoding="utf-8") as fh:
            for i in ids:
                lp = np.load(Path(a.lp_dir) / f"{i}.npy").astype(np.float32)
                beams = dec.decode_beams(lp, beam_width=a.beam, token_min_logp=a.token_min_logp, beam_prune_logp=a.prune_logp)
                hyps, seen = [], set()
                for bm in beams:
                    t = output_to_submission_text(clean(bm[0]), a.target)
                    if t in seen:
                        continue
                    seen.add(t)
                    hyps.append([t, float(bm[-1])])  # last field = combined logit + LM score
                    if len(hyps) >= a.n:
                        break
                fh.write(json.dumps({"id": i, "hyps": hyps}, ensure_ascii=False) + chr(10))
        print(f"n-best for {len(ids)} utterances -> {a.out}")
        return
    if a.cmd == "decode":
        ids = (pd.read_csv(a.csv, dtype={"id": str})["id"].tolist() if a.csv
               else sorted(p.stem for p in Path(a.lp_dir).glob("*.npy")))
        lps = load_lps(a.lp_dir, ids)
        dec = build_decoder(vocab, lm, a.alpha, a.beta, a.unk)
        out, sec = decode_all(dec, lps, ids, a.beam, a.target, a.token_min_logp, a.prune_logp)
        pd.DataFrame({"id": ids, "text": [out[i] for i in ids]}).to_csv(a.out, index=False)
        frames = sum(len(v) for v in lps.values())
        print(f"decoded {len(ids)} lines in {sec:.0f} s = {sec / (frames / 50):.3f} s per audio second -> {a.out}")
        return

    ref = pd.read_csv(a.ref, dtype={"id": str}, keep_default_na=False)
    if a.limit:
        ref = ref.iloc[: a.limit]
    ids = ref["id"].tolist()
    refs = dict(zip(ids, [output_to_submission_text(t, "nfc") for t in ref["text"]]))
    groups = dict(zip(ids, ref["group"])) if "group" in ref else {}
    lps = load_lps(a.lp_dir, ids)
    audio_s = sum(len(v) for v in lps.values()) / 50.0  # 20 ms frames (wav2vec2-type)
    half_a, half_b = ids[0::2], ids[1::2]  # split-half: select on A, report on B (and vice versa)

    def sc(hyp, sub_ids):
        return metric_score([refs[i] for i in sub_ids], [hyp[i] for i in sub_ids], already_syl=True)

    greedy = {i: output_to_submission_text(decode_ids(lps[i].argmax(-1).tolist(), inv), a.target) for i in ids}
    res = {"greedy": {"all": sc(greedy, ids), "A": sc(greedy, half_a), "B": sc(greedy, half_b)}}
    print(f"greedy: all {res['greedy']['all']:.4f}  A {res['greedy']['A']:.4f}  B {res['greedy']['B']:.4f}", flush=True)
    dec = build_decoder(vocab, lm, 0.5, 1.0, a.unk)
    grid = []
    alphas = [float(x) for x in a.alphas.split(",")] if lm else [0.0]
    betas = [float(x) for x in a.betas.split(",")] if lm else [0.0]
    for al in alphas:
        for be in betas:
            if lm:
                dec.reset_params(alpha=al, beta=be)
            hyp, sec = decode_all(dec, lps, ids, a.beam, a.target, a.token_min_logp, a.prune_logp)
            r = {"alpha": al, "beta": be, "all": sc(hyp, ids), "A": sc(hyp, half_a), "B": sc(hyp, half_b),
                 "s_per_audio_s": sec / audio_s}
            if groups:
                for g in sorted(set(groups.values())):
                    gi = [i for i in ids if groups[i] == g]
                    r[g] = sc(hyp, gi)
            grid.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    bestA = min(grid, key=lambda r: r["A"])
    bestB = min(grid, key=lambda r: r["B"])
    honest = (bestA["B"] + bestB["A"]) / 2
    g_honest = (res["greedy"]["A"] + res["greedy"]["B"]) / 2
    change = f"{(honest / g_honest - 1) * 100:+.1f}%" if g_honest else "n/a: greedy has no errors"
    print(f"split-half: params chosen on A score {bestA['B']:.4f} on B; chosen on B score {bestB['A']:.4f} on A; "
          f"honest mean {honest:.4f} vs greedy {g_honest:.4f} ({change})")
    print(f"best on all (optimistic): {min(grid, key=lambda r: r['all'])}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"greedy": res, "grid": grid, "honest": honest}, indent=1))


if __name__ == "__main__":
    main()
