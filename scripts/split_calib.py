"""Split a dataset's calib.jsonl into calib_dev.jsonl and calib_holdout.jsonl (by group, deterministic).

Usage: python scripts/split_calib.py data/mayaz_v1
calib_dev: checkpoint selection, teacher temperature fits, soups. calib_holdout: reporting only.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from mayaz.data.split import split_calib


def main(data: Path) -> None:
    lines = [line for line in (data / "calib.jsonl").read_text().splitlines() if line.strip()]
    halves: dict[str, list[str]] = {"calib_dev": [], "calib_holdout": []}
    for line in lines:
        halves[split_calib(json.loads(line)["group"])].append(line)
    for name, rows in halves.items():
        (data / f"{name}.jsonl").write_text("".join(r + "\n" for r in rows))
        src = Counter(json.loads(r)["source"] for r in rows)
        print(name, len(rows), dict(sorted(src.items())))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
