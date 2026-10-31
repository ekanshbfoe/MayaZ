"""Fable G32-1 G10 (C10 extended): the 32M dev and holdout files equal the sha256 their manifests record.

The files are untracked (data/ is gitignored); where present (the engineer's machine, a Kaggle kernel with the
datasets attached) a changed byte fails here before any score is read from it. Absent files are skipped, not passed
silently: the skip names them.
"""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
R32 = ROOT / "research/v2-32m"


def _locks() -> list[tuple[str, str]]:
    proxy = json.loads((R32 / "proxy_dev_32.json").read_text())
    hold = json.loads((R32 / "holdout_32.json").read_text())
    return [("data/mayaz_v2_32m/proxy_dev_32_A.jsonl", proxy["half_A"]["sha256"]),
            ("data/mayaz_v2_32m/proxy_dev_32_B.jsonl", proxy["half_B"]["sha256"]),
            ("data/mayaz_v2_32m/holdout_32.jsonl", hold["sha256"])]


@pytest.mark.parametrize("path,digest", _locks())
def test_32m_dev_file_matches_its_manifest(path, digest):
    p = ROOT / path
    if not p.exists():
        pytest.skip(f"{path} not present here")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, f"{path} differs from its manifest"
