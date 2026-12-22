"""Cross-model rescoring, step 3: combine per-model CTC log-likelihoods of every pooled candidate (tools/xscore.py
outputs) + the old MBR posterior + length into one score S, then MBR with q = softmax(S) and syllable edit distance.
Weights by coordinate descent on the competition metric; honest = tuned on one half of val0, scored on the other.
  python tools/xcombine.py tune  --pool runs/xscore/pool_val0.jsonl --scores DIR --split val0 --ref data/val0_cpu.csv --ws 1,1,... --out w.json
  python tools/xcombine.py apply --pool runs/xscore/pool_test.jsonl --scores DIR --split test --ws ... --weights w.json --out pred.csv"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from syllabify import syllabify  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["tune", "apply"])
ap.add_argument("--pool", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--models", default="s21,s22,s23,s24,w18,l2w,l2wavg,l2o,l2oavg")
ap.add_argument("--ws", required=True, help="MBR member weights of the pool's systems (old posterior feature)")
ap.add_argument("--ref", default=""); ap.add_argument("--weights", default=""); ap.add_argument("--out", required=True)
ap.add_argument("--T", type=float, default=2.0)
a = ap.parse_args()
models = a.models.split(","); ws = [float(x) for x in a.ws.split(",")]
pool = [json.loads(l) for l in open(a.pool, encoding="utf-8")]
sc = {m: {} for m in models}
for m in models:
    for l in open(Path(a.scores) / f"{m}_{a.split}.jsonl", encoding="utf-8"):
        r = json.loads(l); sc[m][r["id"]] = r["nll"]
pool = [p for p in pool if all(p["id"] in sc[m] for m in models)]
print(f"{len(pool)} lines with all {len(models)} scorers", flush=True)
L = []  # per line: cands, D, F (features x cands)
for p in pool:
    c = p["cands"]; n = len(c); toks = [x.split() for x in c]
    D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = Levenshtein.distance(toks[i], toks[j])
    pm = np.zeros(n)
    for row, w in zip(p["sys"], ws):
        if row:
            idx = np.array([r[0] for r in row]); s = np.array([r[1] for r in row])
            e = np.exp((s - s.max()) / a.T); np.add.at(pm, idx, w * e / e.sum())
    feats = []
    for m in models:
        ll = -np.minimum(np.array(sc[m][p["id"]], dtype=np.float64), 1e4)
        feats.append(np.maximum(ll - ll.max(), -60.0))
    feats.append(np.log(pm / pm.sum() + 1e-6))
    feats.append(np.array([len(t) for t in toks], dtype=np.float64))
    L.append((p["id"], c, D, np.stack(feats)))
names = models + ["mbr", "len"]

def decide(W, mbr=True):
    out = []
    for _, c, D, F in L:
        S = W @ F; S = S - S.max(); q = np.exp(S); q /= q.sum()
        out.append(int(np.argmin(D @ q)) if mbr else int(np.argmax(S)))
    return out

if a.cmd == "tune":
    ref = pd.read_csv(a.ref, dtype={"id": str}, keep_default_na=False).set_index("id")
    E, Nw = [], []
    for i, c, D, F in L:
        r = syllabify(ref.loc[i, "text"]).split(); n = max(len(r), 1)
        E.append(np.array([Levenshtein.distance(r, x.split()) / n for x in c])); Nw.append(math.sqrt(n))
    Nw = np.array(Nw)
    def metric(ch, sub):
        return float(sum(Nw[k] * E[k][ch[k]] for k in sub) / Nw[sub].sum())
    allk = np.arange(len(L)); A, B = allk[0::2], allk[1::2]
    W0 = np.zeros(len(names)); W0[names.index("mbr")] = 1.0
    base = decide(W0)
    print(f"old MBR (feature only): all {metric(base, allk):.4f} A {metric(base, A):.4f} B {metric(base, B):.4f}")
    orc = [int(np.argmin(e)) for e in E]; print(f"oracle {metric(orc, allk):.4f}")
    def fit(sub, W=None, rounds=3):
        W = W0.copy() if W is None else W.copy()
        best = metric(decide(W), sub)
        grid = {"len": [-0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5], "mbr": [0, 0.5, 1, 2, 4]}
        for _ in range(rounds):
            for k, nm in enumerate(names):
                for v in grid.get(nm, [0, 0.02, 0.05, 0.1, 0.2, 0.4]):
                    W2 = W.copy(); W2[k] = v; s = metric(decide(W2), sub)
                    if s < best - 1e-6:
                        best, W = s, W2
            print("  round", _, round(best, 4), dict(zip(names, np.round(W, 3))), flush=True)
        return W
    WA = fit(A); WB = fit(B)
    hA, hB = decide(WA), decide(WB)
    print(f"HONEST split-half: tuned on A -> B {metric(hA, B):.4f} (old {metric(base, B):.4f}); tuned on B -> A {metric(hB, A):.4f} (old {metric(base, A):.4f})")
    print(f"honest mean {(metric(hA, B) + metric(hB, A)) / 2:.4f} vs old {(metric(base, A) + metric(base, B)) / 2:.4f}")
    W = fit(allk, (WA + WB) / 2, rounds=2)
    h = decide(W); print(f"all-data fit: all {metric(h, allk):.4f}  MAP instead of MBR: {metric(decide(W, mbr=False), allk):.4f}")
    json.dump({"names": names, "W": W.tolist(), "WA": WA.tolist(), "WB": WB.tolist()}, open(a.out, "w"), indent=1)
else:
    W = np.array(json.load(open(a.weights))["W"])
    ch = decide(W)
    pd.DataFrame({"id": [x[0] for x in L], "text": [x[1][k] for x, k in zip(L, ch)]}).to_csv(a.out, index=False)
    print(f"-> {a.out} ({len(L)} lines)")
