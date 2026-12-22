"""The complete frugal system: audio -> tonal transcription with TWO int8 CTC models + n-gram LMs + MBR, one CPU thread.

Runs src/infer_cpu.py for model A, then for model B (sequential processes: peak RAM = the larger of the two, RTF = the
sum), each writing its N-best list; then the syllable-level MBR (tools/mbr.py) picks one hypothesis per line.
Writes the submission format (ID, Target = syllabified text). This is the command given to the organisers'
measure_frugality.py:
  python src/system.py --csv {csv} --root {root} --output {output} --cfg system.json
system.json: {"a": {"model": "...", "lm": "...", "alpha": 0.5, "beta": 1.0, "int8_exclude": ""},
              "b": {"model": "...", "lm": "...", "alpha": 0.3, "beta": 1.0, "int8_exclude": "lm_head"},
              "w": 0.4, "T": 2.0, "beam": 64, "nbest_n": 8}
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from mbr import combine  # noqa: E402


def run_model(m: dict, csv: str, root: str, work: Path, tag: str, beam: int, n: int):
    nb = work / f"nbest_{tag}.jsonl"
    cmd = [sys.executable, str(HERE / "infer_cpu.py"), "--model", m["model"], "--csv", csv, "--audio_root", root,
           "--out", str(work / f"top1_{tag}.csv"), "--lm", m["lm"], "--lm_alpha", str(m["alpha"]),
           "--lm_beta", str(m["beta"]), "--beam", str(beam), "--nbest_out", str(nb), "--nbest_n", str(n)]
    if m.get("int8_exclude"):
        cmd += ["--int8_exclude", m["int8_exclude"]]
    cmd += ["--trim"]  # malloc_trim after loading: -0.16 GB peak RAM (measured 29 Nov), same outputs
    subprocess.run(cmd, check=True)
    return {r["id"]: r["hyps"] for r in map(json.loads, open(nb, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cfg", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.cfg).read_text())
    df = pd.read_csv(a.csv, dtype={"id": str}, keep_default_na=False)
    idc = "id" if "id" in df.columns else "ID"
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        A = run_model(cfg["a"], a.csv, a.root, work, "a", cfg.get("beam", 64), cfg.get("nbest_n", 8))
        B = run_model(cfg["b"], a.csv, a.root, work, "b", cfg.get("beam", 64), cfg.get("nbest_n", 8))
    w, T = cfg.get("w", 0.4), cfg.get("T", 2.0)
    out = [combine([A.get(i, []), B.get(i, [])], [w, 1 - w], T) for i in df[idc]]
    pd.DataFrame({"ID": df[idc], "Target": out}).to_csv(a.output, index=False)
    print(f"-> {a.output}: {len(out)} lines (MBR w {w} T {T})")


if __name__ == "__main__":
    main()
