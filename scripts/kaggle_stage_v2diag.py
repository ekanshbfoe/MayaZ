"""Stage the V2 diagnostic suite on Kaggle (CPU-only kernels; no GPU quota).

Usage: python scripts/kaggle_stage_v2diag.py [--continue e2:1 ...]
Then:  kaggle datasets create|version -p data/kaggle/v2diag_code -r zip
       kaggle kernels push -p data/kaggle/v2diag_k0            (wait for COMPLETE)
       kaggle kernels push -p data/kaggle/v2diag_e{1,2,3}      (in parallel)
       kaggle kernels push -p data/kaggle/v2diag_k5            (after E1-E3)
smoke = preflight + a checkpoint/resume test (with --continue smoke:1) before E1-E3.
Each E kernel stops scoring at BUDGET_S (11 h, under
Kaggle's 12 h limit) and keeps what it scored. If a run_*.json says complete=false, `--continue e2:1` stages kernel
mayaz-v2diag-e2c1 (part 1: attaches e2's output, scores only the missing items); e2:2 attaches e2 and e2c1, and so on.
K5 attaches every continuation named on the same command line.
E1 = 17M + 32M (all items), E2 / E3 = 68M shards 0 / 1. Each E kernel runs 4 single-threaded worker processes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "aclresearch")  # Kaggle account that owns datasets/kernels
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3"]
K0 = f"{USER}/mayaz-v2diag-k0"
BUDGET_S = 11 * 3600
STAGES = {
    "k0": {"stage": "ingest", "sources": ["mayaz-v2diag-code", "mayaz-v1"], "kernels": []},
    "e1": {"stage": "eval", "budget_s": BUDGET_S, "tiers": ["mayaz-17m", "mayaz-32m"], "shard": 0, "n_shards": 1,
           "workers": 4,
           "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    "e2": {"stage": "eval", "budget_s": BUDGET_S, "tiers": ["mayaz-68m"], "shard": 0, "n_shards": 2, "workers": 4,
           "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    "e3": {"stage": "eval", "budget_s": BUDGET_S, "tiers": ["mayaz-68m"], "shard": 1, "n_shards": 2, "workers": 4,
           "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    # checkpoint test: 200 items with a 45 s budget, so 68M stops part-way and 17M is left for `--continue smoke:1`
    "smoke": {"stage": "eval", "budget_s": 45, "tiers": ["mayaz-68m", "mayaz-17m"], "shard": 0, "n_shards": 1,
              "workers": 2, "limit": 200, "sources": ["mayaz-v2diag-code", "mayaz-jevbench-input"], "kernels": [K0]},
    "k5": {"stage": "aggregate", "sources": ["mayaz-v2diag-code"],
           "kernels": [K0, *(f"{USER}/mayaz-v2diag-{e}" for e in ("e1", "e2", "e3"))]},
}


def continuation(spec: str) -> tuple[str, dict]:
    """'e2:1' -> ('e2c1', e2's job as part 1, attaching e2 and any earlier continuations as kernel sources)."""
    base, part = spec.split(":")
    part = int(part)
    st = STAGES[base]
    prev = [f"{USER}/mayaz-v2diag-{base}"] + [f"{USER}/mayaz-v2diag-{base}c{i}" for i in range(1, part)]
    return f"{base}c{part}", {**st, "part": part, "kernels": [K0, *prev]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--continue", dest="cont", nargs="*", default=[])
    a = ap.parse_args()
    for spec in a.cont:
        name, st = continuation(spec)
        STAGES[name] = st | ({"budget_s": 0} if spec.startswith("smoke") else {})
        if not spec.startswith("smoke"):
            STAGES["k5"]["kernels"].append(f"{USER}/mayaz-v2diag-{name}")
    ds = ROOT / "data/kaggle/v2diag_code"
    if ds.exists():
        shutil.rmtree(ds)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src/mayaz", ds / "code/src/mayaz", ignore=ignore)
    shutil.copytree(ROOT / "server/app", ds / "code/server/app", ignore=ignore)
    (ds / "code/scripts").mkdir(parents=True)
    for s in ("v2diag_ingest.py", "v2diag_evaluate.py", "v2diag_aggregate.py"):
        shutil.copy(ROOT / "scripts" / s, ds / "code/scripts" / s)
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ v2diag code", "id": f"{USER}/mayaz-v2diag-code", "licenses": [{"name": "other"}],
         "isPrivate": True}))
    runner = (ROOT / "kaggle/v2diag/run_v2diag.py").read_text()
    for name, st in STAGES.items():
        k = ROOT / f"data/kaggle/v2diag_{name}"
        if k.exists():
            shutil.rmtree(k)
        k.mkdir(parents=True)
        job = {key: v for key, v in st.items() if key not in ("sources", "kernels")} | {"pip": PIP}
        (k / "run_v2diag.py").write_text(runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_v2diag.py",
                                                        f"JOB = {json.dumps(job)}"))
        (k / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/mayaz-v2diag-{name}", "title": f"mayaz-v2diag-{name}", "code_file": "run_v2diag.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_internet": True, "dataset_sources": [f"{USER}/{s}" for s in st["sources"]],
            "competition_sources": [], "kernel_sources": st["kernels"], "model_sources": []}, indent=1))
    print("staged", ", ".join(STAGES))


if __name__ == "__main__":
    main()
