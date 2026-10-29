"""Kaggle job (CPU): the 32M peak-memory and latency bench at 512 positions (engineer decision 2026-10-29: step 1 of
the 32M amendment in doc/V2_17M_ROADMAP.md; Fable G20-2). No training, no evaluation set is read.

1. jhu-clsp/ettin-encoder-32m at a pinned revision, built as run_v2_candidates.build_model builds every candidate
   (pretrained encoder, fresh head). Weights do not change memory or latency, so the untrained head is enough.
2. fp32 ONNX (opset 17) and weight-only INT8 (MatMulNBits, head fp32), as every release is exported.
3. scripts/microbench_onnx.py (synthetic items, one process per cell, ORT single-threaded) on 32M fp32, 32M INT8 and
   the 17M champion's fp32 release as the control, at positions 512,1024,1536 x K 2,20,64 and max_tokens 1536 (the
   champion's render.json). Kaggle has no systemd scope (--no-scope): VmHWM is measured but the 512 MB cap is not
   enforced, and latency is at one full core (Render free's 0.1 vCPU is about 10x slower).
Writes /kaggle/working/rss32/{export.json, bench_<model>.json, summary.json}.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
WORK, INPUT, TEMP = "/kaggle/working", "/kaggle/input", "/kaggle/temp"
PY = sys.executable
JOB = {}  # replaced by scripts/kaggle_stage_v2rss32.py
MICROBENCH = ""  # replaced by scripts/kaggle_stage_v2rss32.py
BUDGET_MB = 400  # mayaz-lean-deploy: peak RSS <= 400 MB under 512 MB


def log(*a):
    print(f"[v2rss32] [{time.time() - T0:6.0f}s]", *a, flush=True)


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"[v2rss32] not found: {pattern}")
    return hits[0]


def sh(cmd, env):
    log("$", cmd)
    if subprocess.run(cmd, shell=True, env=env).returncode:
        raise SystemExit(f"command failed: {cmd}")


src = os.path.dirname(os.path.dirname(one(f"{INPUT}/**/code/src/mayaz/__init__.py")))
code = f"{TEMP}/mayaz"
shutil.copytree(os.path.dirname(src), code, dirs_exist_ok=True)
open(f"{code}/scripts/microbench_onnx.py", "w").write(MICROBENCH)
env = {**os.environ, "PYTHONPATH": f"{code}/src:{code}/scripts", "PYTHONDONTWRITEBYTECODE": "1"}
sh(f"{PY} -m pip install -q " + " ".join(JOB["pip"]), env)
out = f"{WORK}/rss32"
os.makedirs(out, exist_ok=True)

EXPORT = r"""
import json, sys, torch
from huggingface_hub import snapshot_download
from mayaz.export.onnx import export_onnx, quantize_int8
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import load_encoder
repo, rev, dst = sys.argv[1], sys.argv[2], sys.argv[3]
path = snapshot_download(repo, revision=rev, local_dir="/kaggle/temp/backbone32",
                         allow_patterns=["*.json", "*.safetensors", "*.bin"])
torch.manual_seed(0)
enc = load_encoder(path)
model = MayaZ(enc.cfg, encoder=enc).eval()
words = "the agent must check the policy clause before it approves any refund request".split()
item = {"type": "choice", "state": " ".join(words * 20), "question": "Which option should the agent take?",
        "options": [{"key": f"o{i}", "text": f"option {i}: " + " ".join(words[i:] + words[:i])} for i in range(5)]}
export_onnx(model, f"{dst}/mayaz_fp32.onnx", item)
q = quantize_int8(f"{dst}/mayaz_fp32.onnx", f"{dst}/mayaz_int8.onnx")
print(json.dumps({"backbone": repo, "revision": rev, "params": sum(p.numel() for p in model.parameters()),
                  "enc_cfg": vars(enc.cfg), "int8": {k: v for k, v in q.items() if k != "excluded"}}))
"""
m32 = f"{TEMP}/m32"
os.makedirs(m32, exist_ok=True)
log("export 32M")
p = subprocess.run([PY, "-c", EXPORT, JOB["backbone"], JOB["revision"], m32], env=env, capture_output=True, text=True)
sys.stdout.write(p.stderr[-3000:])
if p.returncode:
    raise SystemExit("32M export failed")
exp = json.loads(p.stdout.strip().splitlines()[-1])
exp["size_mb"] = {f: round(os.path.getsize(f"{m32}/{f}") / 2**20, 1) for f in ("mayaz_fp32.onnx", "mayaz_int8.onnx")}
json.dump(exp, open(f"{out}/export.json", "w"), indent=1, default=str)
log("export", json.dumps({k: exp[k] for k in ("params", "size_mb")}))

models = {"32m_fp32": f"{m32}/mayaz_fp32.onnx", "32m_int8": f"{m32}/mayaz_int8.onnx",
          "17m_champion_fp32": one(f"{INPUT}/**/mayaz-v2-17m-champion/**/mayaz-17m/mayaz_fp32.onnx")}
summary = {"label": "synthetic items; Kaggle CPU, limits not enforced; latency at one full core",
           "budget_mb": BUDGET_MB, "models": {},
           "export": {k: exp[k] for k in ("backbone", "revision", "params", "size_mb")}}
for name, path in models.items():
    sh(f"{PY} {code}/scripts/microbench_onnx.py --model {path} --positions {JOB['positions']} --k {JOB['k']} "
       f"--max-tokens {JOB['max_tokens']} --runs {JOB['runs']} --no-scope --out {out}/bench_{name}.json", env)
    cells = json.load(open(f"{out}/bench_{name}.json"))["cells"]
    at512 = [c for c in cells if c.get("positions") == 512]
    peak = max((c.get("vmhwm_mb", 1e9) for c in at512), default=None)
    summary["models"][name] = {
        "peak_vmhwm_512_mb": peak, "fits_budget_512": bool(peak is not None and peak <= BUDGET_MB),
        "peak_vmhwm_all_mb": max((c.get("vmhwm_mb", 1e9) for c in cells), default=None),
        "after_load_mb": min((c.get("vmhwm_after_load_mb", 1e9) for c in cells), default=None),
        "latency_s_median_512": {c["k"]: c.get("latency_s_median") for c in at512},
        "errors": [c for c in cells if "error" in c]}
    log(name, json.dumps(summary["models"][name]))
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
log("done")
