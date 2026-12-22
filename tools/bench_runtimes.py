"""1-thread CPU speed of w2v-BERT 2.0 at several depths under every runtime we could ship.

Runtimes: torch int8 (our current path), ONNX Runtime fp32, ONNX Runtime int8 per-channel (MatMul/Gemm/Conv),
CTranslate2 int8 (Wav2Vec2Bert, since CT2 4.5). Each is wrapped in try/except: a failure is reported, not fatal.
Untrained weights (speed depends on the architecture only). Prints the CPU's SIMD flags (VNNI / AVX-512 decide int8
speed).
  python tools/bench_runtimes.py --layers 12 16 20 24 --adapter 1 0
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402


def timed(fn, reps, seconds):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps / seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="facebook/w2v-bert-2.0")
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 16, 20, 24])
    ap.add_argument("--adapter", type=int, nargs="+", default=[1, 0])
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--vocab", type=int, default=37)
    ap.add_argument("--workdir", default="rt_bench")
    ap.add_argument("--only", default="", help="comma list of runtimes to run: torch,ort,ct2 (default all)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    try:
        flags = subprocess.run("grep -o -w -E 'avx2|avx512f|avx512_vnni|avx_vnni|amx_int8' /proc/cpuinfo | sort -u | tr '\\n' ' '",
                               shell=True, capture_output=True, text=True).stdout
        model = subprocess.run("grep -m1 'model name' /proc/cpuinfo", shell=True, capture_output=True, text=True).stdout.strip()
        print(f"CPU: {model} | SIMD: {flags}", flush=True)
    except Exception as e:  # noqa: BLE001
        print("cpuinfo failed", e)
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    fe = AutoFeatureExtractor.from_pretrained(a.base)
    wav = (np.random.default_rng(0).standard_normal(int(a.seconds * 16000)) * 0.1).astype(np.float32)
    inp = fe([wav], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    x, am = inp["input_features"], inp["attention_mask"]
    rows = []
    for ad in a.adapter:
        for L in a.layers:
            r = {"layers": L, "adapter": ad}
            shutil.rmtree(a.workdir, ignore_errors=True)
            os.makedirs(a.workdir)
            model = AutoModelForCTC.from_pretrained(a.base, vocab_size=a.vocab, ignore_mismatched_sizes=True,
                                                    num_hidden_layers=L, add_adapter=bool(ad)).eval()
            only = set(filter(None, a.only.split(",")))
            # torch int8 (current path)
            try:
                if only and "torch" not in only:
                    raise RuntimeError("skipped")
                qm = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                with torch.inference_mode():
                    r["torch_int8"] = timed(lambda: qm(x, attention_mask=am), a.reps, a.seconds)
                del qm
            except Exception as e:  # noqa: BLE001
                r["torch_int8"] = f"ERR {type(e).__name__}: {str(e)[:80]}"
            # ONNX Runtime fp32 + int8 per-channel
            try:
                if only and "ort" not in only:
                    raise RuntimeError("skipped")
                import onnxruntime as ort
                from onnxruntime.quantization import QuantType, quantize_dynamic

                f32 = os.path.join(a.workdir, "m.onnx")
                q8 = os.path.join(a.workdir, "m.int8.onnx")
                big = sum(p.numel() for p in model.parameters()) * 4 > 1.8e9
                with torch.inference_mode():
                    torch.onnx.export(model, (x, am), f32, input_names=["input_features", "attention_mask"], output_names=["logits"],
                                      dynamic_axes={"input_features": {0: "B", 1: "T"}, "attention_mask": {0: "B", 1: "T"},
                                                    "logits": {0: "B", 1: "T2"}}, opset_version=17, do_constant_folding=True, dynamo=False)
                quantize_dynamic(f32, q8, weight_type=QuantType.QInt8, per_channel=True,
                                 op_types_to_quantize=["MatMul", "Gemm", "Conv"], use_external_data_format=big)
                so = ort.SessionOptions()
                so.intra_op_num_threads = 1
                so.inter_op_num_threads = 1
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                feeds = {"input_features": x.numpy(), "attention_mask": am.numpy()}
                for tag, path in (("ort_fp32", f32), ("ort_int8_pc", q8)):
                    try:
                        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
                        r[tag] = timed(lambda: sess.run(None, feeds), a.reps, a.seconds)
                        del sess
                    except Exception as e:  # noqa: BLE001
                        r[tag] = f"ERR {type(e).__name__}: {str(e)[:80]}"
                r["ort_int8_mb"] = sum(os.path.getsize(os.path.join(a.workdir, f)) for f in os.listdir(a.workdir) if f.startswith("m.int8")) / 2**20
            except Exception as e:  # noqa: BLE001
                r["ort"] = f"ERR {type(e).__name__}: {str(e)[:100]}"
            # CTranslate2 int8
            try:
                if only and "ct2" not in only:
                    raise RuntimeError("skipped")
                import ctranslate2

                hf = os.path.join(a.workdir, "hf")
                model.save_pretrained(hf)
                fe.save_pretrained(hf)
                # the CT2 converter needs a tokenizer next to the model (vocab.json): write a dummy CTC vocab
                from transformers import Wav2Vec2CTCTokenizer
                vf = os.path.join(a.workdir, "vocab.json")
                with open(vf, "w", encoding="utf-8") as fh:
                    json.dump({**{"<pad>": 0, "<unk>": 1, "|": 2}, **{f"t{i}": i for i in range(3, a.vocab)}}, fh)
                Wav2Vec2CTCTokenizer(vf, unk_token="<unk>", pad_token="<pad>", word_delimiter_token="|", bos_token=None, eos_token=None).save_pretrained(hf)
                ct = os.path.join(a.workdir, "ct2")
                ctranslate2.converters.TransformersConverter(hf).convert(ct, quantization="int8", force=True)
                cm = ctranslate2.models.Wav2Vec2Bert(ct, device="cpu", compute_type="int8", intra_threads=1, inter_threads=1)
                feat = ctranslate2.StorageView.from_array(np.ascontiguousarray(x.numpy().astype(np.float32)))
                r["ct2_int8"] = timed(lambda: cm.encode(feat, to_cpu=True), a.reps, a.seconds)
                r["ct2_mb"] = sum(os.path.getsize(os.path.join(ct, f)) for f in os.listdir(ct)) / 2**20
                del cm
            except Exception as e:  # noqa: BLE001
                r["ct2_int8"] = f"ERR {type(e).__name__}: {str(e)[:120]}"
            del model
            rows.append(r)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    print("\nSUMMARY (1-thread RTF; lower is faster)")
    for r in rows:
        print(" ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
