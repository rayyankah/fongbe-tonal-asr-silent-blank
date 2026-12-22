"""Turn the raw competition files into one clean schema every other script uses.

  data/train.csv : id, path, text, duration, group, speaker
  data/test.csv  : id, path, duration

The raw layout is unknown until the data is released, so columns are auto-detected (override with flags):
  python src/prep_data.py --raw data/raw --out data              # auto-detect; prints every choice it made
  python src/prep_data.py --raw data/raw --out data --text_col transcription --audio_col audio_path --group_col source

* ALL csv files whose name contains "train" are concatenated (tiers may come as separate files); without a group column
  the group is the file's stem, else the top-level audio folder (if it has 2-10 values), else "all".
* Audio is found with os.walk(followlinks=True): a Kaggle dataset can be SYMLINKED into --raw instead of copied
  (Python 3.12's Path.rglob does not descend into symlinked folders).
* Paths are written with forward slashes, so a CSV made on Windows works on Kaggle.
'group' = the data-quality tier (validated / uncertain-tone / bible ...): it drives loss weights and per-tier CV.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path, PurePosixPath

import pandas as pd

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm")


def pick(cols, wanted, explicit):
    if explicit:
        if explicit not in cols:
            sys.exit(f"column {explicit!r} not in {cols}")
        return explicit
    low = {c.lower(): c for c in cols}
    for w in wanted:  # exact names first
        if w in low:
            return low[w]
    for w in wanted:  # then substrings
        for lc, c in low.items():
            if w in lc:
                return c
    return None


def find_csvs(raw: Path, kind: str) -> list[Path]:
    out = []
    for r, _, files in os.walk(raw, followlinks=True):
        out += [Path(r) / f for f in files if f.lower().endswith(".csv") and kind in f.lower()
                and "sample" not in f.lower() and "submission" not in f.lower()]
    return sorted(out)


def index_audio(raw: Path) -> dict[str, str]:
    """name / stem / relative path -> posix path relative to raw."""
    idx: dict[str, str] = {}
    for r, _, files in os.walk(raw, followlinks=True):
        for f in files:
            if f.lower().endswith(AUDIO_EXT):
                rel = PurePosixPath(Path(os.path.relpath(Path(r) / f, raw)).as_posix())
                for key in (str(rel), rel.name, rel.stem):
                    idx.setdefault(key, str(rel))
    return idx


def resolve(val: str, idx: dict[str, str]) -> str | None:
    v = str(val).replace("\\", "/").lstrip("./")
    return idx.get(v) or idx.get(PurePosixPath(v).name) or idx.get(PurePosixPath(v).stem)


def duration_of(path: Path) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return info.frames / info.samplerate
    except Exception:  # noqa: BLE001
        try:
            import librosa

            return float(librosa.get_duration(path=str(path)))
        except Exception:  # noqa: BLE001
            return float("nan")


def load_kind(srcs: list[Path]) -> pd.DataFrame:  # noqa: D103
    parts = []
    for s in srcs:
        d = pd.read_csv(s, dtype=str, keep_default_na=False)
        d["_file"] = s.stem
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the unzipped competition files (may contain symlinks)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--train_csv", nargs="*", default=None, help="default: every *train*.csv under --raw")
    ap.add_argument("--test_csv", nargs="*", default=None, help="default: every *test*.csv under --raw")
    ap.add_argument("--id_col"), ap.add_argument("--audio_col"), ap.add_argument("--text_col")
    ap.add_argument("--group_col"), ap.add_argument("--speaker_col")
    ap.add_argument("--no_durations", action="store_true")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = index_audio(raw)
    n_audio = len(set(idx.values()))
    print(f"audio files found under {raw}: {n_audio}")
    if not n_audio:
        print("!! no audio under --raw: keeping the csv's audio paths as they are (fine for analysis on a machine "
              "without the audio; training/inference needs the archives extracted into --raw)")
    for kind, given in (("train", a.train_csv), ("test", a.test_csv)):
        srcs = [Path(p) for p in given] if given else find_csvs(raw, kind)
        if not srcs:
            print(f"!! no {kind} csv found; pass --{kind}_csv")
            continue
        df = load_kind(srcs)
        cols = [c for c in df.columns if c != "_file"]
        idc = pick(cols, ["id", "utt_id", "audio_id", "file_id", "uid"], a.id_col)
        auc = pick(cols, ["path", "audio_path", "audio", "file", "filename", "file_name", "audio_file"], a.audio_col) or idc
        txc = pick(cols, ["text", "transcription", "transcript", "sentence", "target", "label"], a.text_col) if kind == "train" else None
        grc = pick(cols, ["group", "quality", "tier", "source", "subset", "domain", "category"], a.group_col)
        spc = pick(cols, ["speaker", "speaker_id", "client_id", "spk", "voice"], a.speaker_col)
        print(f"[{kind}] {[s.name for s in srcs]}: {len(df)} rows; columns {cols}")
        print(f"   picked id={idc} audio={auc} text={txc if kind == 'train' else '-'} group={grc} speaker={spc}")
        if idc is None or (kind == "train" and txc is None):
            sys.exit("   could not detect the id/text column: pass --id_col / --text_col")
        res = pd.DataFrame({"id": df[idc].astype(str)})
        res["path"] = ([resolve(v, idx) for v in df[auc]] if n_audio
                       else [str(v).replace("\\", "/") for v in df[auc]])
        bad = res["path"].isna()
        if bad.any():
            print(f"   !! {bad.sum()} rows without an audio file, e.g. {df[auc][bad].head(3).tolist()}")
        res["path"] = res["path"].fillna("")
        dup = res["id"].duplicated().sum()
        if dup:
            print(f"   !! {dup} duplicated ids (kept; check whether the same clip appears in two tier files)")
        if kind == "train":
            res["text"] = df[txc].astype(str).str.strip()
            if grc:
                res["group"] = df[grc].astype(str)
                how = f"column {grc!r}"
            elif len(srcs) > 1:  # Train_reliable.csv -> "reliable"
                res["group"] = df["_file"].str.replace(r"(?i)^train_?", "", regex=True).str.lower()
                how = "csv file name"
            else:
                top = res["path"].map(lambda p: p.split("/")[0] if "/" in p else "")
                if 2 <= top.nunique() <= 10:
                    res["group"], how = top, "top-level audio folder"
                else:
                    res["group"], how = "all", "none found (single group 'all')"
            print(f"   group from {how}: {res['group'].value_counts().to_dict()}")
            res["speaker"] = df[spc].astype(str) if spc else ""
            for meta in ("recommended_validation", "protocol", "book", "chapter"):
                if meta in df.columns:
                    res[meta] = df[meta]
            empty = (res["text"] == "").sum()
            if empty:
                print(f"   !! {empty} rows with empty text")
        dc = "duration" if "duration" in df.columns else None
        if dc and pd.to_numeric(df[dc], errors="coerce").notna().mean() > 0.99:
            res["duration"] = pd.to_numeric(df[dc], errors="coerce").values  # given by the organisers: no audio scan
            d = res["duration"]
            print(f"   durations from the csv: hours {d.sum() / 3600:.1f}; s min/median/p99/max {d.min():.1f}/"
                  f"{d.median():.1f}/{d.quantile(.99):.1f}/{d.max():.1f}")
            if kind == "train" and "group" in res:
                print("   hours per group:", (res.groupby("group")["duration"].sum() / 3600).round(1).to_dict())
        elif not a.no_durations:
            res["duration"] = [duration_of(raw / p) if p else float("nan") for p in res["path"]]
            d = res["duration"]
            print(f"   hours {d.sum() / 3600:.1f}; seconds min/median/p99/max {d.min():.1f}/{d.median():.1f}/"
                  f"{d.quantile(.99):.1f}/{d.max():.1f}; unreadable {d.isna().sum()}")
            if kind == "train" and "group" in res:
                print("   hours per group:", (res.groupby("group")["duration"].sum() / 3600).round(1).to_dict())
        res.to_csv(out / f"{kind}.csv", index=False)
        print(f"   -> {out / f'{kind}.csv'}  (audio paths are relative to --raw = {raw})")


if __name__ == "__main__":
    sys.exit(main())
