"""Stage a V2 gate kernel on Kaggle (CPU only): Gate 1 + JevBench (Gate 2) for one or more 17M candidates.

Usage: python scripts/kaggle_stage_v2gate.py --name m0 --cand m0=mayaz-jevbench-input/release [--cand ...]
           [--kernel-source <user>/mayaz-v2-train-g1] [--dataset-source mayaz-jevbench-input] [--limit N]
           [--no-jevbench] [--code]
--cand CID=GLOB: a glob under /kaggle/input whose mayaz-17m/ folder is the candidate's release (the M0 release, or
cands/<cid> in a training kernel's output). --code also (re)builds the private code dataset mayaz-v2-code
(src, server/app, the evaluation scripts, data/gate1/suites, data/proxy_dev halves).
Then:  kaggle datasets create|version -p data/kaggle/v2_code -r zip    (with --code)
       kaggle kernels push -p data/kaggle/v2gate_<name>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("MAYAZ_KAGGLE_USER", "oceanhave")  # Kaggle account that owns datasets/kernels
CODE_DS = "mayaz-v2-code"
PIP = ["onnxruntime==1.23.2", "tokenizers==0.23.3", "fastapi==0.141.1", "uvicorn==0.52.4"]
JEVBENCH_SHA = "7625ecb1b075cfe4d09d34141d353325825eea1d"
SCRIPTS = ("v2diag_evaluate.py", "jevbench_run.py", "jevbench_report.py", "train.py", "export_onnx.py",
           "fit_temperatures.py", "run_v2_candidates.py", "ratchet.py", "proxy_eval.py", "build_proxy_dev.py",
           "build_yesno_dev.py", "build_proxy_dev_32.py", "scan_train_overlap.py", "replay_server.py",
           "build_needle_block.py", "build_paws_pairs.py", "build_nodrop.py", "laya_predict.py",
           "mayaz_predict_items.py", "v2_vs_laya_report.py", "soup_v2.py", "soup_release.py",
           "length_probe.py", "allocator_parity.py", "microbench_onnx.py", "build_memcurve.py", "build_mix32.py",
           "build_v2_17m.py")


def build_code(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src/mayaz", out / "code/src/mayaz", ignore=ignore)
    shutil.copytree(ROOT / "server/app", out / "code/server/app", ignore=ignore)
    (out / "code/scripts").mkdir(parents=True)
    for s in SCRIPTS:
        if (ROOT / "scripts" / s).exists():
            shutil.copy(ROOT / "scripts" / s, out / "code/scripts" / s)
    shutil.copytree(ROOT / "tests", out / "code/tests", ignore=ignore)
    shutil.copy(ROOT / "pyproject.toml", out / "code/pyproject.toml")
    shutil.copytree(ROOT / "data/gate1/suites", out / "code/gate1/suites")
    (out / "code/memcurve").mkdir()  # measured memory curves (server/app/memcap.py; build_memcurve.py)
    for f in sorted((ROOT / "research").glob("v2-*/memcurve_*.json")):
        shutil.copy(f, out / "code/memcurve" / f.name)
    (out / "code/proxy").mkdir()
    for h in ("A", "B"):  # Fable Q1: every gated run is scored on the proxy dev set (selection: half A)
        shutil.copy(ROOT / f"data/proxy_dev/proxy_dev_{h}.jsonl", out / f"code/proxy/proxy_dev_{h}.jsonl")
    if (ROOT / "data/yesno_dev/yesno_dev_A.jsonl").exists():  # the yes/no dev set (scripts/build_yesno_dev.py)
        (out / "code/yesno").mkdir()
        for h in ("A", "B"):
            shutil.copy(ROOT / f"data/yesno_dev/yesno_dev_{h}.jsonl", out / f"code/yesno/yesno_dev_{h}.jsonl")
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "MayaZ v2 code", "id": f"{USER}/{CODE_DS}", "licenses": [{"name": "other"}], "isPrivate": True}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cand", action="append", required=True)
    ap.add_argument("--kernel-source", action="append", default=[])
    ap.add_argument("--dataset-source", action="append", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-jevbench", action="store_true")
    ap.add_argument("--code", action="store_true")
    a = ap.parse_args()
    if a.code:
        build_code(ROOT / "data/kaggle/v2_code")
    job = {"candidates": dict(c.split("=", 1) for c in a.cand), "pip": PIP, "limit": a.limit, "workers": 4,
           "jevbench": not a.no_jevbench, "jevbench_sha": JEVBENCH_SHA}
    k = ROOT / f"data/kaggle/v2gate_{a.name}"
    if k.exists():
        shutil.rmtree(k)
    k.mkdir(parents=True)
    runner = (ROOT / "kaggle/v2gate/run_v2gate.py").read_text()
    (k / "run_v2gate.py").write_text(runner.replace("JOB = {}  # replaced by scripts/kaggle_stage_v2gate.py",
                                                    f"JOB = {job!r}"))
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/mayaz-v2gate-{a.name}", "title": f"mayaz-v2gate-{a.name}", "code_file": "run_v2gate.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_internet": True, "dataset_sources": [f"{USER}/{CODE_DS}", *(f"{USER}/{d}" for d in a.dataset_source)],
        "competition_sources": [], "kernel_sources": a.kernel_source, "model_sources": []}, indent=1))
    print("staged", k)


if __name__ == "__main__":
    main()
