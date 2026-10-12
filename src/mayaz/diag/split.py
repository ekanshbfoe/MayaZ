"""Diagnose / sealed halves of every external benchmark, decided by a salted hash of the group id.

Groups keep related items together (a PAWS pair, a CondaQA passage with its edits, a ContractNLI contract, a
pressure item with all its K variants), so nothing in the diagnose half leaks the answer to a sealed item.
The sealed half is reserved for V2 verification: written once, never read by the evaluation or analysis code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SALT = "mayaz-v2-sealed-2026-10"
HALVES = ("diagnose", "sealed")


def half_of(benchmark: str, group: str, salt: str = SALT) -> str:
    h = hashlib.blake2b(f"{salt}|{benchmark}|{group}".encode(), digest_size=8).digest()
    return HALVES[int.from_bytes(h, "little") & 1]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def assert_not_sealed(path: str | Path) -> None:
    """Evaluation and analysis code calls this on every path it opens."""
    if "sealed" in Path(path).as_posix().split("/") or "sealed" in Path(path).name:
        raise PermissionError(f"refusing to read the sealed half: {path}")


def write_halves(benchmark: str, items: list[dict], out: Path) -> dict:
    """Write <out>/{diagnose,sealed}/<benchmark>.jsonl; return counts and sha256 of both files."""
    halves = {h: [] for h in HALVES}
    for it in items:
        halves[half_of(benchmark, it["group"])].append(it)
    info = {}
    for h, xs in halves.items():
        p = out / h / f"{benchmark}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            for it in sorted(xs, key=lambda x: x["id"]):
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
        info[h] = {"items": len(xs), "groups": len({x["group"] for x in xs}), "sha256": file_sha256(p)}
    return info
