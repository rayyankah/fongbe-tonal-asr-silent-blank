"""Put relabelled Train_uncertain rows (tools/relabel.py output) into train.csv as group "unc_ok" (rows with
source given/e20; dropped rows stay group "uncertain" and are not trained on). Run after prep, before training:
  python tools/merge_relabel.py --train /tmp/fon/data/train.csv --relabel /tmp/fon/raw/unc_relabel.csv
then train with --groups reliable,religious,unc_ok. Uncertain audio has no fold-0 speakers/sentences, so fold-0 CV
stays clean."""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--relabel", required=True)
ap.add_argument("--sources", default="given,e20")
a = ap.parse_args()
t = pd.read_csv(a.train, dtype={"id": str}, keep_default_na=False)
r = pd.read_csv(a.relabel, dtype={"id": str}, keep_default_na=False)
r = r[r.source.isin(a.sources.split(","))].set_index("id")
m = t.id.isin(r.index) & (t.group == "uncertain")
t.loc[m, "text"] = t.loc[m, "id"].map(r.text)
t.loc[m, "group"] = "unc_ok"
t.to_csv(a.train, index=False)
print(f"unc_ok rows {int(m.sum())} / relabel rows {len(r)}; hours {t.loc[m, 'duration'].astype(float).sum() / 3600:.1f}")
print(t.groupby("group").size().to_dict())
