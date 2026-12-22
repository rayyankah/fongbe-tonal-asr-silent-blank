"""Compare two prediction files line by line (e.g. the same int8 model run on the laptop and on a Kaggle CPU).

The organisers re-run our code on THEIR CPU and exclude us if the recomputed score differs from the leaderboard
score.  int8 kernels can take different code paths on different CPUs (AVX2 / AVX-512 / VNNI), so measure the drift:
  python tools/compare_preds.py runs/X/test_cpu_laptop.csv runs/X/test_cpu_kaggle.csv [--ref data/val0_cpu.csv]
Any differing line is a reproducibility risk worth reporting to staff before the final selection.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metric import score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--ref", default="", help="a csv with id,text (raw reference text): also compare the scores")
a = ap.parse_args()
x = pd.read_csv(a.a, dtype=str, keep_default_na=False).set_index("id")
y = pd.read_csv(a.b, dtype=str, keep_default_na=False).set_index("id")
common = x.index.intersection(y.index)
diff = common[x.loc[common, "text"].values != y.loc[common, "text"].values]
print(f"{len(common)} common lines ({len(x)} vs {len(y)}); {len(diff)} differ ({len(diff) / max(len(common), 1):.2%})")
for i in diff[:10]:
    print(f"  {i}\n    A: {x.at[i, 'text']}\n    B: {y.at[i, 'text']}")
if a.ref:
    r = pd.read_csv(a.ref, dtype=str, keep_default_na=False).set_index("id")
    ids = common.intersection(r.index)
    sa = score(r.loc[ids, "text"], x.loc[ids, "text"], hyp_syl=True)
    sb = score(r.loc[ids, "text"], y.loc[ids, "text"], hyp_syl=True)
    print(f"score A {sa:.5f}  B {sb:.5f}  delta {sb - sa:+.5f} on {len(ids)} lines")
