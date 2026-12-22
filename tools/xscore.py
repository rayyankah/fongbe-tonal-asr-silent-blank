"""Cross-model rescoring, step 2 (runs on Kaggle CPU): exact CTC log-likelihood of EVERY pooled candidate under one
model's saved per-frame log-probs (lp tars from the CPU decode notebooks).
  python xscore.py --pool pool.jsonl --vocab vocab_used.json --tars lp_val0.tar --out scores.jsonl
Syllable-unit vocab: candidate syllables -> unit ids (OOV -> <unk>). Character vocab (nfc / nfd, detected): candidate
-> plain text -> model target with the word separator removed, and the separator's probability is merged into blank
(candidates carry no word boundaries; this sums over all separator placements). Output: {"id", "nll": [...]} per line
(inf -> 1e4)."""
import argparse, io, json, sys, tarfile, unicodedata
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from textnorm import is_unit_vocab, syl_to_plain, to_target, BLANK, UNK, SPACE  # noqa: E402
torch.set_num_threads(1)
ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True); ap.add_argument("--vocab", required=True)
ap.add_argument("--tars", nargs="+", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
vocab = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
unit = is_unit_vocab(vocab)
mode = "sylu" if unit else ("nfc" if any(len(t) == 1 and unicodedata.decomposition(t) and not unicodedata.decomposition(t).startswith("<") for t in vocab) else "nfd")
print("vocab", len(vocab), "mode", mode, flush=True)
pool = {}
for line in open(a.pool, encoding="utf-8"):
    r = json.loads(line); pool[r["id"]] = r["cands"]
unk, sp = vocab[UNK], vocab.get(SPACE)
def enc(c):
    if unit:
        return [vocab.get(u, unk) for u in c.split()]
    t = to_target(syl_to_plain(c), mode).replace(" ", "")
    return [vocab.get(ch, unk) for ch in t]
done, n_oov = 0, 0
with open(a.out, "w", encoding="utf-8") as fh:
    for tp in a.tars:
        with tarfile.open(tp, "r|*") as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".npy"):
                    continue
                uid = Path(m.name).stem
                if uid not in pool:
                    continue
                lp = torch.from_numpy(np.load(io.BytesIO(tf.extractfile(m).read())).astype(np.float32))
                lp = torch.log_softmax(lp, -1)
                if not unit and sp is not None:
                    lp[:, 0] = torch.logaddexp(lp[:, 0], lp[:, sp]); lp[:, sp] = -1e4
                cands = pool[uid]
                tg = [enc(c) for c in cands]
                n_oov += sum(unk in t for t in tg)
                T = lp.shape[0]; B = len(cands)
                lens = torch.tensor([len(t) for t in tg], dtype=torch.long)
                flat = torch.tensor([x for t in tg for x in t] or [0], dtype=torch.long)
                nll = torch.nn.functional.ctc_loss(lp.unsqueeze(1).expand(T, B, lp.shape[1]), flat if lens.sum() else flat[:0],
                                                   torch.full((B,), T, dtype=torch.long), lens, blank=0,
                                                   reduction="none", zero_infinity=False)
                nll = [float(x) if np.isfinite(float(x)) else 1e4 for x in nll]
                fh.write(json.dumps({"id": uid, "T": T, "nll": [round(x, 3) for x in nll]}) + "\n")
                done += 1
                if done % 500 == 0:
                    print(done, flush=True)
print(f"scored {done}/{len(pool)} lines; candidates with <unk>: {n_oov}", flush=True)
