"""Download an Ettin encoder checkpoint into data/raw/<name>/ (idempotent).

Usage: python scripts/fetch_backbone.py [jhu-clsp/ettin-encoder-32m]
"""
from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    repo = sys.argv[1] if len(sys.argv) > 1 else "jhu-clsp/ettin-encoder-32m"
    out = ROOT / "data" / "raw" / repo.split("/")[-1]
    snapshot_download(repo, local_dir=out, allow_patterns=["config.json", "*.bin", "*.safetensors", "tokenizer.json"])
    print(out)
