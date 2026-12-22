"""Cross-model rescoring, step 1: pool every distinct candidate of the given N-best members per line.
  python tools/xpool.py --out runs/xscore/pool_val0.jsonl --nbest A.jsonl "B/*.jsonl" ...
Writes {"id", "cands": [...], "sys": [[[cand_idx, beam_score], ...] per member]} (sys kept for the MBR features)."""
import argparse, glob, json
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--nbest", nargs="+", required=True)
a = ap.parse_args()
S = []
for pat in a.nbest:
    d = {}
    for f in sorted(glob.glob(pat)) or [pat]:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line); d[r["id"]] = r["hyps"]
    S.append(d); print(pat, len(d), flush=True)
ids = sorted(set.intersection(*[set(s) for s in S]))
with open(a.out, "w", encoding="utf-8") as fh:
    n = 0
    for i in ids:
        cands, index, sysl = [], {}, []
        for s in S:
            row = []
            for t, v in s[i]:
                if t not in index:
                    index[t] = len(cands); cands.append(t)
                row.append([index[t], v])
            sysl.append(row)
        n += len(cands)
        fh.write(json.dumps({"id": i, "cands": cands, "sys": sysl}, ensure_ascii=False) + "\n")
print(f"{len(ids)} lines, {n / len(ids):.1f} cands/line -> {a.out}")
