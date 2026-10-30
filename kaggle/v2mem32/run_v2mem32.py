"""Kaggle job (CPU): 32M Phase 0.1 / 0.3 / 0.5 memory bench (doc/V2_32M_ROADMAP.md). No training, no evaluation set.

1. ettin-encoder-32m (pinned revision) + fresh head, exported as: dense fp32 (the v2rss32 baseline graph), chunked
   fp32 at q_chunk 64 / 128 / 256 (l_max 1,536), and chunked q_chunk 128 as weight-only INT8 and INT8 + embed8.
2. Parity of every chunked fp32 graph against the dense fp32 graph on synthetic items (max |dlogit|, argmax).
3. scripts/microbench_onnx.py (one process per cell, ORT single-threaded, limits not enforced) at 9 cells spanning
   sequence lengths ~165 to 1,536 tokens, then a least-squares fit peak(L) = base + a*L + b*L^2 per variant (Phase 0.5;
   the coefficients are what server/app/memcap.py inverts).
Writes /kaggle/working/mem32/{export.json, parity.json, bench_<variant>.json, summary.json}.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

T0 = time.time()
WORK, INPUT, TEMP = "/kaggle/working", "/kaggle/input", "/kaggle/temp"
PY = sys.executable
JOB = {}  # replaced by scripts/kaggle_stage_v2mem32.py
MICROBENCH = ""  # replaced by scripts/kaggle_stage_v2mem32.py
BUDGET_MB = 400


def log(*a):
    print(f"[v2mem32] [{time.time() - T0:6.0f}s]", *a, flush=True)


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"[v2mem32] not found: {pattern}")
    return hits[0]


def sh(cmd, env):
    log("$", cmd)
    if subprocess.run(cmd, shell=True, env=env).returncode:
        raise SystemExit(f"command failed: {cmd}")


src = os.path.dirname(os.path.dirname(one(f"{INPUT}/**/src/mayaz/__init__.py")))
code = f"{TEMP}/mayaz"
shutil.copytree(os.path.dirname(src), code, dirs_exist_ok=True)
open(f"{code}/scripts/microbench_onnx.py", "w").write(MICROBENCH)
env = {**os.environ, "PYTHONPATH": f"{code}/src:{code}/scripts", "PYTHONDONTWRITEBYTECODE": "1"}
sh(f"{PY} -m pip install -q " + " ".join(JOB["pip"]), env)
out, m32 = f"{WORK}/mem32", f"{TEMP}/m32"
os.makedirs(out, exist_ok=True)
os.makedirs(m32, exist_ok=True)

EXPORT = r"""
import json, sys, torch, numpy as np
from huggingface_hub import snapshot_download
from mayaz.export.onnx import export_onnx, quantize_int8, quantize_embed8
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import load_encoder
from mayaz.model.render import TextEncoder, collate, render_item
from mayaz.runtime import INPUT_NAMES, Session
repo, rev, dst, chunks = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
path = snapshot_download(repo, revision=rev, local_dir="/kaggle/temp/backbone32",
                         allow_patterns=["*.json", "*.safetensors", "*.bin"])
torch.manual_seed(0)
enc = load_encoder(path)
model = MayaZ(enc.cfg, encoder=enc).eval()
words = "the agent must check the policy clause before it approves any refund request".split()
def item(k, reps):
    return {"type": "choice", "state": " ".join(words * reps), "question": "Which option should the agent take?",
            "options": [{"key": f"o{i}", "text": f"option {i}: " + " ".join(words[i % 13:] + words[:i % 13])}
                        for i in range(k)]}
export_onnx(model, f"{dst}/dense_fp32.onnx", item(5, 20))
for qc in chunks:
    export_onnx(model, f"{dst}/c{qc}_fp32.onnx", item(5, 20), chunk=(qc, 1536))
qi = quantize_int8(f"{dst}/c128_fp32.onnx", f"{dst}/c128_int8.onnx")
qe = quantize_embed8(f"{dst}/c128_int8.onnx", f"{dst}/c128_int8_embed8.onnx")
tok, dense = TextEncoder(), Session(f"{dst}/dense_fp32.onnx", threads=2)
par = {}
for name in [f"c{qc}_fp32" for qc in chunks] + ["c128_int8", "c128_int8_embed8"]:
    s, d, agree, n = Session(f"{dst}/{name}.onnx", threads=2), 0.0, 0, 0
    for k, reps in ((2, 3), (5, 20), (20, 40), (40, 60), (64, 80)):
        b = collate([render_item(item(k, reps), tok)])
        za, zb = dense.logits(b)[0], s.logits(b)[0]
        d, agree, n = max(d, float(np.abs(za - zb).max())), agree + int(za.argmax() == zb.argmax()), n + 1
    par[name] = {"max_abs_dlogit_vs_dense": d, "argmax_agree": f"{agree}/{n}"}
print(json.dumps({"backbone": repo, "revision": rev, "params": sum(p.numel() for p in model.parameters()),
                  "int8": {k: v for k, v in qi.items() if k != "excluded"}, "embed8": qe, "parity": par}))
"""
log("export")
p = subprocess.run([PY, "-c", EXPORT, JOB["backbone"], JOB["revision"], m32, json.dumps(JOB["chunks"])], env=env,
                   capture_output=True, text=True)
sys.stdout.write(p.stderr[-3000:])
if p.returncode:
    raise SystemExit("export failed")
exp = json.loads(p.stdout.strip().splitlines()[-1])
exp["size_mb"] = {f: round(os.path.getsize(f"{m32}/{f}") / 2**20, 1) for f in sorted(os.listdir(m32))}
json.dump(exp, open(f"{out}/export.json", "w"), indent=1, default=str)
log("export", json.dumps({"size_mb": exp["size_mb"], "parity": exp["parity"]}))

summary = {"label": "synthetic items; Kaggle CPU, limits not enforced; latency at one full core",
           "budget_mb": BUDGET_MB, "variants": {}}
for name in JOB["variants"]:
    sh(f"{PY} {code}/scripts/microbench_onnx.py --model {m32}/{name}.onnx --cells {JOB['cells']} "
       f"--max-tokens 1536 --runs {JOB['runs']} --no-scope --out {out}/bench_{name}.json", env)
    cells = [c for c in json.load(open(f"{out}/bench_{name}.json"))["cells"] if "error" not in c]
    L = np.array([c["seq_len"] for c in cells], float)
    y = np.array([c["vmhwm_mb"] for c in cells], float) * 2**20
    coef, *_ = np.linalg.lstsq(np.stack([np.ones_like(L), L, L * L], 1), y, rcond=None)
    pred = np.stack([np.ones_like(L), L, L * L], 1) @ coef
    at = {int(c["seq_len"]): c["vmhwm_mb"] for c in cells}
    summary["variants"][name] = {
        "mem_model": {"base": float(coef[0]), "a": float(coef[1]), "b": float(coef[2]),
                      "max_abs_resid_mb": float(np.abs(pred - y).max() / 2**20)},
        "vmhwm_mb_by_len": at, "peak_at_1536_mb": max((v for k, v in at.items() if k >= 1500), default=None),
        "latency_s_by_len": {int(c["seq_len"]): c["latency_s_median"] for c in cells},
        "errors": len(json.load(open(f"{out}/bench_{name}.json"))["cells"]) - len(cells)}
    log(name, json.dumps({k: summary["variants"][name][k] for k in ("peak_at_1536_mb", "mem_model")}))
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
log("done")
