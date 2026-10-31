"""Merge the proxy-dev sweep shards (scripts/kaggle_stage_proxy.py --shard N) into one scores folder.

Usage: python scripts/merge_proxy_shards.py [--shards data/kaggle/proxy_shards.json] [--download runs/proxy_shards]
           [--proxy data/proxy_dev] [--out runs/proxy_scores_r2] [--prefix proxy_dev_32] [--no-download]
Downloads each shard kernel's output (kaggle kernels output) into DOWNLOAD/<kernel slug>/ unless already there, then
copies every proxy_scores/<name>.json into OUT. Refuses (exit 1, nothing written) when a model is missing, scored by two
shards, or scored on items that differ from the local proxy set (a shard that read a stale dataset version), or when
a score file lacks the selection score (mayaz.proxy). Writes OUT/merge.json: shard -> models, per-shard job seconds.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = [sys.executable, "-m", "kaggle"]


def download(kid: str, dest: Path) -> None:
    if (dest / "proxy_scores").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([*KAGGLE, "kernels", "output", kid, "-p", str(dest)], check=True, capture_output=True)


def check(shards: dict[str, list[str]], dl: Path, item_ids: set[str]) -> tuple[dict[str, Path], list[str]]:
    found: dict[str, Path] = {}
    errors = []
    for kid, names in shards.items():
        d = dl / kid.split("/")[1] / "proxy_scores"
        for name in names:
            p = d / f"{name}.json"
            if not p.exists():
                errors.append(f"{kid}: {name} not scored")
                continue
            s = json.loads(p.read_text())
            if set(s["correct"]) != item_ids:
                errors.append(f"{kid}: {name} scored on different items (stale proxy dataset version?)")
            elif "score_by_half" not in s:
                errors.append(f"{kid}: {name} has no selection score (old proxy_eval)")
            if name in found:
                errors.append(f"{name} scored by two shards")
            found[name] = p
    return found, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="data/kaggle/proxy_shards.json")
    ap.add_argument("--download", default="runs/proxy_shards")
    ap.add_argument("--proxy", default="data/proxy_dev")
    ap.add_argument("--out", default="runs/proxy_scores_r2")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--prefix", default="proxy_dev", help="item files PROXY/<prefix>_{A,B}.jsonl (proxy_dev_32)")
    a = ap.parse_args()
    shards = json.loads(Path(a.shards).read_text())
    dl = Path(a.download)
    if not a.no_download:
        for kid in shards:
            download(kid, dl / kid.split("/")[1])
    items = {json.loads(x)["id"] for h in ("A", "B") for x in open(Path(a.proxy) / f"{a.prefix}_{h}.jsonl")
             if x.strip()}
    found, errors = check(shards, dl, items)
    if errors:
        raise SystemExit("merge refused:\n  " + "\n  ".join(errors))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in found.values():
        shutil.copy(p, out / p.name)
    secs = {}
    for kid in shards:
        log = dl / kid.split("/")[1] / "job.log"
        last = [x for x in log.read_text().splitlines() if "workers exited" in x] if log.exists() else []
        secs[kid] = float(last[-1].split("]")[1].strip(" [s")) if last else None
    (out / "merge.json").write_text(json.dumps({"shards": shards, "job_seconds": secs, "models": len(found)}, indent=1))
    print(json.dumps({"models": len(found), "job_seconds": secs}, indent=1))


if __name__ == "__main__":
    main()
