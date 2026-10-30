"""Engineer-side router for the persistent TPU worker (doc/V2_32M_ROADMAP.md §1.4). Light; no compute.

Usage:
  python scripts/tpu_router.py protected                    # build data/kaggle/tpu/protected_ids.sha1.txt
  python scripts/tpu_router.py publish CONTROL.json [--extra FILE ...] [--profile dryrun]
  python scripts/tpu_router.py queue a|b [--profile dryrun]  # stage + push mayaz-tpu-worker-{a,b}
  python scripts/tpu_router.py status [--profile dryrun]
  python scripts/tpu_router.py fetch PROJECT [--profile dryrun]
`publish` versions the private control dataset with CONTROL.json, the current kaggle/tpu_worker/worker.py (the next
session and every successor run it), the protected-id index and any extra files (e.g. a stub or extractor script).
Profile `dryrun` uses separate datasets and CPU kernels (`mayaz-tpu-dryrun-{a,b}`), never the TPU.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "oceanhave"
WORKER = ROOT / "kaggle/tpu_worker/worker.py"
STAGE = ROOT / "data/kaggle/tpu"
PROFILES = {
    "tpu": {"control": "mayaz-tpu-control", "status": "mayaz-tpu-status",
            "slugs": ["mayaz-tpu-worker-a", "mayaz-tpu-worker-b"], "machine_shape": "TpuV5E8",
            "requeuer": "mayaz-tpu-requeuer"},
    "dryrun": {"control": "mayaz-tpu-control-dryrun", "status": "mayaz-tpu-status-dryrun",
               "slugs": ["mayaz-tpu-dryrun-a", "mayaz-tpu-dryrun-b"], "machine_shape": None,
               "requeuer": "mayaz-tpu-dryrun-requeuer"},
}
# every protected item file present locally; ids are hashed as "<id>" exactly as items carry them
PROTECTED_GLOBS = ("data/gate1/suites/*.jsonl", "data/mayaz_v2/calib_dev.jsonl", "data/mayaz_v2/calib_holdout.jsonl",
                   "data/mayaz_v1/calib_holdout.jsonl", "data/mayaz_v2_17m/calib_*.jsonl", "data/proxy_dev/*.jsonl",
                   "data/mayaz_v1/test.jsonl", "data/mayaz_v2/test.jsonl",
                   "data/yesno_dev/*.jsonl", "data/mayaz_v2_32m/holdout_32*.jsonl",
                   "data/mayaz_v2_32m/proxy_dev_32*.jsonl")


def _worker_module():
    spec = importlib.util.spec_from_file_location("tpu_worker", WORKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_protected() -> Path:
    ids, files = set(), []
    for pat in PROTECTED_GLOBS:
        for f in sorted(glob.glob(str(ROOT / pat))):
            files.append(f)
            for line in open(f):
                ids.add(hashlib.sha1(json.loads(line)["id"].encode()).hexdigest())
    STAGE.mkdir(parents=True, exist_ok=True)
    out = STAGE / "protected_ids.sha1.txt"
    out.write_text("\n".join(sorted(ids)) + "\n")
    print(f"protected ids: {len(ids)} from {len(files)} files -> {out}")
    return out


def publish(control: Path, extra: list[str], prof: dict, io) -> None:
    W = _worker_module()
    W.parse_control(json.loads(control.read_text()))  # refuse to publish a control the worker would reject
    d = STAGE / f"control_{prof['control']}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    shutil.copy(control, d / "control.json")
    shutil.copy(WORKER, d / "worker.py")
    shutil.copy(WORKER.with_name("requeuer.py"), d / "requeuer.py")
    shutil.copy(build_protected(), d / "protected_ids.sha1.txt")
    for f in extra:
        shutil.copy(f, d / Path(f).name)
    io.publish(str(d), prof["control"], f"control {json.loads(control.read_text()).get('note', '')}".strip())
    print(f"published {prof['control']} (was v{io.version(prof['control'])})")


def queue(which: str, prof: dict, io) -> None:
    W = _worker_module()
    slug = prof["slugs"]["ab".index(which)]
    job = {"owner": OWNER, "slug": slug, "slugs": prof["slugs"], "control": prof["control"],
           "status": prof["status"], "machine_shape": prof["machine_shape"], "kaggle_version": "2.2.4",
           "require_tpu": bool(prof["machine_shape"]), "expected_chips": 8, "requeuer_slug": prof["requeuer"]}
    d = STAGE / f"kernel_{slug}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "worker.py").write_text(W.set_job(WORKER.read_text(), job))
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": "worker.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if prof["machine_shape"]:
        meta.update({"enable_tpu": True, "machine_shape": prof["machine_shape"]})
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    v = io.push(str(d))
    print(f"queued {slug} version {v}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["protected", "publish", "queue", "status", "fetch"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--profile", choices=list(PROFILES), default="tpu")
    a = ap.parse_args()
    prof = PROFILES[a.profile]
    if a.cmd == "protected":
        build_protected()
        return
    io = _worker_module().KaggleIO(OWNER)
    if a.cmd == "publish":
        publish(Path(a.arg), a.extra, prof, io)
    elif a.cmd == "queue":
        queue(a.arg, prof, io)
    elif a.cmd == "status":
        d = STAGE / "status_in"
        io.download(prof["status"], str(d))
        print((d / "status.json").read_text())
    else:
        d = STAGE / f"results_{a.arg}"
        io.download(f"mayaz-tpu-results-{a.arg}", str(d))
        print(f"fetched -> {d}")


if __name__ == "__main__":
    main()
