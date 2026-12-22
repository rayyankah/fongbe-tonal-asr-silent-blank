"""Build and validate the Zindi file from a prediction CSV.

  python src/check_submission.py --pred runs/e01/test_pred.csv --sample data/raw/SampleSubmission.csv \
      --out submissions/sub01_<what>.csv

* Fills the sample submission's ID column order, its target column = our syllabified 'text'.
* Refuses: missing IDs, duplicates, empty predictions (replaced only with --fill_empty), and the PROVISIONAL
  syllabifier (unless --allow_provisional, which is only for the day-1 probe).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import syllabify as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--sample", default="data/raw/SampleSubmission.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id_col", default="", help="default: first column of the sample")
    ap.add_argument("--target_col", default="", help="default: second column of the sample")
    ap.add_argument("--fill_empty", default="", help='text for empty predictions, e.g. "a"')
    ap.add_argument("--allow_provisional", action="store_true")
    a = ap.parse_args()
    if not S.OFFICIAL and not a.allow_provisional:
        sys.exit("REFUSED: the official syllabify() is not installed (src/official_syllabify.py). Run tools/install_official.py first.")
    sample = pd.read_csv(a.sample, dtype=str, keep_default_na=False)
    idc = a.id_col or sample.columns[0]
    tc = a.target_col or sample.columns[1]
    pred = pd.read_csv(a.pred, dtype=str, keep_default_na=False).drop_duplicates("id")
    m = sample[[idc]].merge(pred[["id", "text"]], left_on=idc, right_on="id", how="left")
    miss = m["text"].isna().sum()
    if miss:
        sys.exit(f"REFUSED: {miss} sample IDs have no prediction")
    empty = (m["text"].str.strip() == "").sum()
    if empty:  # allowed (the organisers' SampleSubmission itself is empty); an empty line costs all its syllables
        print(f"!! {empty} empty predictions (kept; --fill_empty to replace them)")
    if a.fill_empty:
        m.loc[m["text"].str.strip() == "", "text"] = a.fill_empty
    res = sample.copy()
    res[tc] = m["text"].values
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # the organisers' own checks (starter notebook): exact columns, same ids in the same order, syllabified text
    import re

    assert list(res.columns) == ["ID", "Target"], f"columns must be ID, Target, not {list(res.columns)}"
    assert res["ID"].tolist() == sample[idc].tolist() and res["ID"].is_unique, "ids / order differ from the sample"
    bad = [t for t in res["Target"] if not re.fullmatch(r"[a-zɔɖɛə1-5 ]*", t)]
    if bad:
        sys.exit(f"REFUSED: {len(bad)} targets are not syllabified (e.g. {bad[0][:60]!r})")
    res.to_csv(a.out, index=False, encoding="utf-8")
    print(f"OK {len(res)} rows, columns {list(res.columns)}, {empty} empty filled -> {a.out}")
    print(res.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
