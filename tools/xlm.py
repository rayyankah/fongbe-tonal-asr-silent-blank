"""Cross-model rescoring, LM feature (Kaggle CPU): syllable n-gram log10 score of every pooled candidate.
  python xlm.py --train train.csv --folds folds.csv --pool pool_val0.jsonl --val_fold 0 --order 6 --out lm_val0.jsonl
(--val_fold -1 for test: LM on all training text). Output {"id", "lm": [...], "oov": [...]}."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ngram_lm import build, read_sentences  # noqa: E402
ap = argparse.ArgumentParser()
for k in ("train", "folds", "pool", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--val_fold", type=int, required=True); ap.add_argument("--order", type=int, default=6)
ap.add_argument("--groups", default="reliable,religious")
a = ap.parse_args()
sents = read_sentences(a.train, a.folds, a.val_fold, a.groups, "sylu")
print(len(sents), "sentences", flush=True)
lm = build(sents, order=a.order).compact()
with open(a.out, "w") as fh:
    for line in open(a.pool, encoding="utf-8"):
        r = json.loads(line); out, oov = [], []
        for c in r["cands"]:
            ctx, s, o = (lm.bos,), 0.0, 0
            for u in c.split():
                w = lm.wid.get(u, lm.unk); o += w == lm.unk
                s += lm.score_ids(ctx, w); ctx = lm.next_state(ctx, w)
            s += lm.score_ids(ctx, lm.eos)
            out.append(round(s, 3)); oov.append(o)
        fh.write(json.dumps({"id": r["id"], "lm": out, "oov": oov}) + "\n")
print("done", a.out, flush=True)
