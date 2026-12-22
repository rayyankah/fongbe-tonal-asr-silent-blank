"""Copy the organisers' scoring scripts from YOUR download of the competition data into this repo.

The competition files are confidential and may not be redistributed, so they are not in this repository.
  python tools/install_official.py --src data/raw          # the folder that holds syllabify.py, normalize.py, ...
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {"syllabify.py": "src/official_syllabify.py", "normalize.py": "src/normalize.py", "score.py": "src/score.py",
         "measure_frugality.py": "tools/measure_frugality.py"}

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
src = Path(ap.parse_args().src)
missing = [f for f in FILES if not (src / f).exists()]
if missing:
    sys.exit(f"not found in {src}: {missing}")
for f, dst in FILES.items():
    shutil.copyfile(src / f, ROOT / dst)
    print(f"{src / f} -> {dst}")
