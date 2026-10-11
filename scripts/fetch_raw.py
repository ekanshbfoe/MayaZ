"""Download raw parquet files for every source into data/raw/<source>/<split>.parquet (idempotent).

Usage: python scripts/fetch_raw.py [source ...]
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from mayaz.data.sources import SOURCES

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
API = "https://datasets-server.huggingface.co/parquet?dataset="
MAX_SHARDS = {"cfpb": 1}  # one 124 MB shard of the 1.4 GB CFPB dump is plenty


def parquet_urls(hf_id: str, config: str, split: str) -> list[str]:
    with urllib.request.urlopen(API + urllib.parse.quote(hf_id, safe="")) as r:
        files = json.load(r)["parquet_files"]
    return [f["url"] for f in files if f["config"] == config and f["split"] == split]


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def fetch(name: str) -> None:
    spec = SOURCES[name]
    out = RAW / name
    out.mkdir(parents=True, exist_ok=True)
    for ours, theirs in spec.splits.items():
        dest = out / f"{ours}.parquet"
        if dest.exists():
            print(f"skip {dest.relative_to(ROOT)}")
            continue
        if name == "typed_decisions":
            urls = [f"https://huggingface.co/datasets/{spec.hf_id}/resolve/main/all/{theirs}-00000-of-00001.parquet"]
        else:
            urls = parquet_urls(spec.hf_id, spec.config, theirs)[: MAX_SHARDS.get(name, 1)]
        if not urls:
            raise SystemExit(f"{name}: no parquet for {spec.config}/{theirs}")
        download(urls[0], dest)
        print(f"got  {dest.relative_to(ROOT)} ({dest.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    for n in sys.argv[1:] or list(SOURCES):
        fetch(n)
