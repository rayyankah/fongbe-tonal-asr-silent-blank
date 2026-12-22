"""Build a one-click, self-contained Kaggle notebook from a JSON spec (one training job per T4, or CPU-only).

  KAGGLE_USERNAME=<you> python tools/make_notebook.py configs/01_xlsr_16L.json   # -> kaggle/<name>/{<name>.ipynb, kernel-metadata.json}
  kaggle kernels push -p kaggle/<name> --accelerator NvidiaTeslaT4   (GPU)
  kaggle kernels push -p kaggle/<name>                               (CPU-only: no GPU quota)

Spec keys (see configs/*.json):
  name, username (default: $KAGGLE_USERNAME), comment, gpu (default true), pip (default "soundfile"),
  dataset_sources [...], kernel_sources [...],
  data_setup [shell lines leaving the competition files in /tmp/fon/raw: wget/unzip, or SYMLINK a Kaggle dataset:
              "ln -s /kaggle/input/<dataset>/* /tmp/fon/raw/" (prep follows symlinks; copying 40 GB wastes disk/time)],
  prep_args, jobs [{gpu, run, args}] (train_ctc.py args; --out runs/<run> is added),
  resume_from "<user>/<kernel>": a previous SESSION of these jobs; its runs/<run> folders are copied in and every job
              gets --resume (12 h sessions: name sessions e01-s1, e01-s2, ... each resuming the previous one),
  post [shell lines after training], post_reserve_min (default 30), budget_min (whole session, default 690 = 11.5 h),
  keep [extra glob patterns to copy to /kaggle/working], post_prep [shell lines after prep/folds, before training].
The notebook embeds src/*.py, runs a pre-flight cell (GPU type, fp16, imports, disk), prints a heartbeat every minute,
always finishes inside 12 h, and FAILS at the end (kernel status "error") if any job failed, after saving outputs.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = "YOUR_KAGGLE_USERNAME"
CODE, RAW, DATA = "/tmp/fon/code", "/tmp/fon/raw", "/tmp/fon/data"


def cell(src: str, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def main(spec_path: str):
    text = Path(spec_path).read_text(encoding="utf-8")
    user = json.loads(text).get("username") or os.environ.get("KAGGLE_USERNAME", "")
    if not user:
        sys.exit("set KAGGLE_USERNAME (or \"username\" in the spec)")
    spec = json.loads(text.replace(PLACEHOLDER, user))
    name, gpu = spec["name"], spec.get("gpu", True)
    tpu = bool(spec.get("tpu", False))  # TPU v3-8 (Tpu1VmV38): one job = src/<script> over all 8 cores
    if tpu:
        gpu = False
    jobs = spec.get("jobs", [])
    if jobs and not (gpu or tpu):
        sys.exit("training jobs need gpu: true")
    for j in jobs:
        if "--out" in j["args"]:
            sys.exit(f"job {j['run']}: do not pass --out (it is runs/<run>)")
        if len(jobs) > 1 and not tpu and "--num_workers" not in j["args"]:
            j["args"] += " --num_workers 2"  # 2 jobs share the T4 machine's 4 CPU cores
    out = ROOT / "kaggle" / name
    out.mkdir(parents=True, exist_ok=True)
    cells = [cell(f"# {name}\n{spec.get('comment', '')}\n\nBuilt by tools/make_notebook.py from `{spec_path}`.", "markdown"),
             cell(f"import os\nfor d in ('{CODE}/src', '{RAW}', '{DATA}', '{CODE}/runs'):\n    os.makedirs(d, exist_ok=True)")]
    files = sorted((ROOT / "src").glob("*.py"))
    for f in files:
        cells.append(cell(f"%%writefile {CODE}/src/{f.name}\n" + f.read_text(encoding="utf-8")))
    for t in spec.get("tools", []):  # optional extra scripts from tools/, e.g. ["bench_rtf.py"]
        cells.append(cell(f"os.makedirs('{CODE}/tools', exist_ok=True)"))
        cells.append(cell(f"%%writefile {CODE}/tools/{t}\n" + (ROOT / "tools" / t).read_text(encoding="utf-8")))
    gpu_check = (
        "n = torch.cuda.device_count(); print('GPUs', n, [torch.cuda.get_device_name(i) for i in range(n)])\n"
        "assert n >= 1, 'no GPU: set the accelerator to T4 x2'\n"
        f"assert n >= {max([j['gpu'] for j in jobs], default=0) + 1}, 'the spec uses more GPUs than this session has'\n"
        "cc = torch.cuda.get_device_capability(0); print('compute capability', cc, '-> fp16' if cc[0] < 8 else '-> bf16')\n"
        "x = torch.randn(64, 64, device='cuda', dtype=torch.float16); assert torch.isfinite(x @ x).all()\n"
        if gpu else
        ("import torch_xla, torch_xla.core.xla_model as xm\n"
         "print('torch_xla', torch_xla.__version__, 'TPU devices', xm.get_xla_supported_devices(), 'cores', os.cpu_count())\n"
         "assert xm.get_xla_supported_devices(), 'no TPU: set the accelerator to Tpu1VmV38'\n")
        if tpu else "print('CPU-only session: no GPU quota used; cores', os.cpu_count())\n")
    cells.append(cell(
        "# PRE-FLIGHT: fail in minute 1, not in hour 9\n"
        "import subprocess, sys, shutil, time, os, json, glob\n"
        "T0 = time.time()\n"
        f"r = subprocess.run('pip install -q -U {spec.get('pip', 'soundfile')}', shell=True); print('pip rc', r.returncode)\n"
        "import torch, transformers, soundfile, scipy, psutil, pandas\n"
        "print('torch', torch.__version__, 'transformers', transformers.__version__, 'soundfile', soundfile.__version__,\n"
        "      'libsndfile', soundfile.__libsndfile_version__)\n"
        + gpu_check +
        "print('free disk /tmp GB', round(shutil.disk_usage('/tmp').free / 1e9, 1), '| /kaggle/working GB',\n"
        "      round(shutil.disk_usage('/kaggle/working').free / 1e9, 1), '| RAM GB', round(psutil.virtual_memory().total / 1e9, 1))\n"
        "FAILED = []\n"
    ))
    # resume_api: the previous session ended in ERROR, and Kaggle does not mount an ERROR kernel's output as an input.
    # Download it with this account's own token instead (private dataset <user>/fon-kg-key, never printed).
    RROOT = "/tmp/resume_src" if spec.get("resume_api") else "/kaggle/input"
    if spec.get("resume_from") and spec.get("resume_api"):
        slug0 = spec["resume_from"].split("/")[-1]
        cells.append(cell(
            "# RESUME VIA API: download the previous session's runs/ with this account's token\n"
            "_t = sorted(glob.glob('/kaggle/input/**/kg_token.txt', recursive=True))\n"
            "assert _t, 'NO KAGGLE TOKEN: attach <user>/fon-kg-key'\n"
            "subprocess.run('pip install -q --target /tmp/kgcli \"kaggle>=2.2\"', shell=True, check=True)\n"
            "_env = dict(os.environ, KAGGLE_API_TOKEN=open(_t[0]).read().strip(), PYTHONPATH='/tmp/kgcli')\n"
            f"_r = subprocess.run([sys.executable, '-m', 'kaggle', 'kernels', 'output', {json.dumps(spec['resume_from'])}, '-p', "
            f"'{RROOT}/{slug0}', '--file-pattern', 'runs/.*'], env=_env, capture_output=True, text=True)\n"
            "print('download rc', _r.returncode, _r.stderr[-400:])\n"
            "del _env\n"
            f"print(subprocess.run('du -sh {RROOT}/*/runs/*', shell=True, capture_output=True, text=True).stdout)\n"))
    if spec.get("resume_from"):  # fail in minute 1 (before the data download) if the previous session's checkpoint is missing
        slug0 = spec["resume_from"].split("/")[-1]
        cells.append(cell(
            "# RESUME PRE-CHECK: every job's checkpoint must exist in the attached previous session, else STOP (no GPU wasted)\n"
            f"for j in {json.dumps([j['run'] for j in jobs])}:\n"
            f"    ck = sorted(set(glob.glob(f'{RROOT}/**/{slug0}/runs/{{j}}/ckpt/last.pt', recursive=True)))\n"
            "    assert len(ck) == 1, f'NO CHECKPOINT for {j} in the resume_from kernel output: {ck}'\n"
            "    print('checkpoint found', j, ck[0], round(os.path.getsize(ck[0]) / 1e9, 2), 'GB')\n"))
    if spec.get("hf_secret"):  # gated HF dataset: the token lives in the account's Kaggle Secrets as HF_TOKEN (never printed)
        cells.append(cell(
            "from kaggle_secrets import UserSecretsClient\n"
            "os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN').strip()\n"
            "print('HF_TOKEN loaded:', len(os.environ['HF_TOKEN']) > 0)\n"))
    if spec.get("hf_dataset"):  # API-only accounts: token in a private dataset <user>/fon-hf-key
        cells.append(cell(
            "_k = sorted(glob.glob('/kaggle/input/**/hf_token.txt', recursive=True))\n"
            "assert _k, 'NO HF KEY: attach your private dataset <user>/fon-hf-key holding hf_token.txt'\n"
            "os.environ['HF_TOKEN'] = open(_k[0]).read().strip()\n"
            "print('HF_TOKEN loaded:', len(os.environ['HF_TOKEN']) > 0)\n"))
    cells.append(cell("%%bash\nset -e\ncd /tmp/fon\n" + "\n".join(spec.get("data_setup",["echo 'no data_setup: fill it in the spec'; exit 1"]))))
    if not spec.get("skip_prep"):  # skip_prep: a benchmark notebook without the competition CSVs
        cells.append(cell(
            f"%%bash\nset -e\ncd {CODE}\nexport PYTHONUTF8=1\n"
            f"python src/prep_data.py --raw {RAW} --out {DATA} {spec.get('prep_args', '')}\n"
            f"python src/make_folds.py --train {DATA}/train.csv --out {DATA}/folds.csv {spec.get('folds_args', '')}\n"
            + "".join(x + chr(10) for x in spec.get("post_prep", []))  # e.g. merge relabelled uncertain rows
        ))
    if spec.get("resume_from"):
        slug = spec["resume_from"].split("/")[-1]
        cells.append(cell(
            "# RESUME: bring back the previous session's run folders (checkpoint, best/, history)\n"
            f"for j in {json.dumps([j['run'] for j in jobs])}:\n"
            f"    hits = sorted(set(glob.glob(f'{RROOT}/**/{slug}/runs/{{j}}', recursive=True)))\n"
            "    assert len(hits) == 1, f'expected exactly 1 previous run folder for {j} (only under the resume_from kernel), found {hits}'\n"
            f"    shutil.copytree(hits[0], f'{CODE}/runs/{{j}}', dirs_exist_ok=True)\n"
            f"    print('restored', j, 'from', hits[0], '| checkpoint:', os.path.exists(f'{CODE}/runs/{{j}}/ckpt/last.pt'))\n"
            f"    assert os.path.exists(f'{CODE}/runs/{{j}}/ckpt/last.pt'), f'checkpoint not restored for {{j}}'\n"
        ))
    budget = spec.get("budget_min", 690)
    if jobs:
        resume = " --resume" if spec.get("resume_from") else ""
        cells.append(cell(
            "# TRAINING: one job per GPU, in the background; heartbeat every minute\n"
            f"jobs = {json.dumps(jobs)}\n"
            f"left = {budget} - (time.time() - T0) / 60 - {spec.get('post_reserve_min', 30)}\n"
            "print(f'training budget {left:.0f} min')\n"
            "procs = []\n"
            "for j in jobs:\n"
            + ("    env = dict(os.environ, PJRT_DEVICE='TPU', PYTHONUTF8='1')\n" if tpu else
               "    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(j['gpu']), PYTHONUTF8='1')\n") +
            f"    cmd = (f'python src/{{j.get(\"script\", \"train_ctc.py\")}} --train_csv {DATA}/train.csv --folds {DATA}/folds.csv --audio_root {RAW} '\n"
            f"           + j['args'] + f\" --out runs/{{j['run']}} --budget_min {{left:.0f}}{resume}\")\n"
            "    log = open(f\"/kaggle/working/{j['run']}.log\", 'a')\n"
            "    print('launch', cmd, flush=True)\n"
            f"    procs.append((j, subprocess.Popen(cmd, shell=True, cwd='{CODE}', env=env, stdout=log, stderr=subprocess.STDOUT)))\n"
            "while any(p.poll() is None for _, p in procs):\n"
            "    time.sleep(60)\n"
            "    for j, p in procs:\n"
            "        lines = open(f\"/kaggle/working/{j['run']}.log\", errors='replace').read().splitlines()\n"
            "        hb = [l for l in lines if 'HB|' in l or 'EVAL' in l or 'Error' in l or 'OOM' in l]\n"
            "        print(time.strftime('%H:%M'), j['run'], 'rc', p.poll(), (hb or lines or [''])[-1][:220], flush=True)\n"
            "for j, p in procs:\n"
            "    print('=' * 20, j['run'], 'exit code', p.returncode)\n"
            "    print(open(f\"/kaggle/working/{j['run']}.log\", errors='replace').read()[-3000:])\n"
            "    if p.returncode != 0:\n"
            "        FAILED.append(j['run'])\n"
        ))
    post = spec.get("post", [])
    if post:
        cells.append(cell(
            "# POST (each line's failure is recorded, the outputs are still kept)\n"
            f"post = {json.dumps(post)}\n"
            f"r = subprocess.run('set -e\\ncd {CODE}\\nexport PYTHONUTF8=1\\n' + '\\n'.join(post), shell=True, executable='/bin/bash')\n"
            "print('post rc', r.returncode)\n"
            "if r.returncode != 0:\n"
            # Training kernels: post is only bookkeeping, and an ERROR status makes Kaggle refuse to mount this
            # kernel's output as an input of the next session / decode (9 Dec: stranded w18pl3 + w18v3 s1). Warn only.
            + ("    FAILED.append('post')\n" if spec.get("post_fatal", not spec.get("jobs")) else
               "    print('WARNING: post failed (not fatal: keeps the kernel COMPLETE so its output stays attachable)')\n")
        ))
    extra = spec.get("keep", [])
    cells.append(cell(
        "# KEEP the outputs. Finished run: best/ + final/ (resume checkpoint dropped). Unfinished run: best/ + ckpt/\n"
        "# (final/ dropped: the checkpoint holds the same weights). /kaggle/working holds at most 20 GB.\n"
        f"for rd in (sorted(glob.glob('{CODE}/runs/*')) if {bool(spec.get('keep_runs', True))} else []):\n"
        "    run = os.path.basename(rd)\n"
        "    st = json.load(open(f'{rd}/status.json')) if os.path.exists(f'{rd}/status.json') else {}\n"
        "    done = st.get('done', False)\n"
        "    for item in sorted(os.listdir(rd)):\n"
        "        if (item == 'ckpt' and done) or (item == 'final' and not done and os.path.exists(f'{rd}/ckpt/last.pt')):\n"
        "            print('skip', run, item); continue\n"
        "        src, dst = f'{rd}/{item}', f'/kaggle/working/runs/{run}/{item}'\n"
        "        os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
        "        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)\n"
        f"for pat in {json.dumps(extra)}:\n"
        f"    for src in glob.glob('{CODE}/' + pat):\n"
        f"        dst = '/kaggle/working/' + os.path.relpath(src, '{CODE}')\n"
        "        os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
        "        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)\n"
        "print(subprocess.run('du -sh /kaggle/working/* /kaggle/working/runs/* 2>/dev/null', shell=True, capture_output=True, text=True).stdout)\n"
    ))
    cells.append(cell(
        "# FINAL STATUS: make the kernel fail visibly if anything failed (outputs above are already saved)\n"
        "print('elapsed min', round((time.time() - T0) / 60))\n"
        "assert not FAILED, f'FAILED: {FAILED}'\n"
        "print('ALL OK')\n"
    ))
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (out / f"{name}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    ksrc = list(spec.get("kernel_sources", []))
    if spec.get("resume_from") and not spec.get("resume_api") and spec["resume_from"] not in ksrc:
        ksrc.append(spec["resume_from"])
    meta = {"id": f"{user}/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": bool(gpu), "enable_tpu": tpu, "enable_internet": True,
            "dataset_sources": spec.get("dataset_sources", []), "kernel_sources": ksrc,
            "competition_sources": [], "model_sources": spec.get("model_sources", [])}
    accel = spec.get("accelerator", "NvidiaTeslaT4")  # "NvidiaTeslaT4" = T4 x2; "NvidiaTeslaP100" = 1 x P100 (often less queued)
    if tpu:
        accel = "Tpu1VmV38"
    if gpu or tpu:
        meta["machine_shape"] = accel
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    acc = f" --accelerator {accel}" if (gpu or tpu) else ""
    print(f"-> {out}  ({len(files)} source files embedded, {len(jobs)} job(s), account {user}, "
          f"{'TPU' if tpu else 'GPU' if gpu else 'CPU-only'})")
    print(f"push: kaggle kernels push -p kaggle/{name}{acc}")


if __name__ == "__main__":
    main(sys.argv[1])
