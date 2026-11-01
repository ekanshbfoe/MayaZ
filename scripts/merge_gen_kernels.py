"""Merge two concurrent generation kernels' outputs into one run folder for the --by-recipe judge.

Usage: python scripts/merge_gen_kernels.py runs/v2gen_g32-3a runs/v2gen_g32-3b runs/v2gen_g32-3
Per-candidate folders (gate1/, jevbench/, proxy/, yesno/, gen/cands/) are copied; a path both kernels hold must be
byte-identical. Top-level and gen/ bookkeeping that differs (cands*.json, timeline.json, gpu_util.csv, worker files)
keeps the first kernel's copy at its name and the second's with a _b suffix; gpu_util.csv holds both kernels' rows
(the judge dates first GPU use from it). gen/generation.json is the concatenation, with no candidate id repeated.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def merge(a: Path, b: Path, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    for src in (a, b):
        for p in sorted(src.rglob("*")):
            rel = p.relative_to(src)
            if p.is_dir() or rel.as_posix() == "gen/generation.json":
                continue
            q = out / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            if q.exists() and q.read_bytes() != p.read_bytes():
                if rel.parent.as_posix() not in (".", "gen"):
                    raise SystemExit(f"conflict: {rel}")
                q = q.with_name(q.stem + "_b" + q.suffix)
            if not q.exists():
                shutil.copy2(p, q)
    gens = [json.loads((s / "gen/generation.json").read_text()) for s in (a, b)]
    ids = [c["cid"] for g in gens for c in g]
    if len(ids) != len(set(ids)):
        raise SystemExit("a candidate id is repeated across the kernels")
    util = [s / "gpu_util.csv" for s in (a, b) if (s / "gpu_util.csv").exists()]
    if len(util) == 2:  # the judge dates first GPU use from gpu_util.csv: it must hold both kernels' samples
        head, *rows = util[0].read_text().splitlines(keepends=True)
        rows += util[1].read_text().splitlines(keepends=True)[1:]
        (out / "gpu_util.csv").write_text("".join([head, *sorted(rows)]))  # nvidia-smi stamps sort as text
    (out / "gen").mkdir(exist_ok=True)
    (out / "gen/generation.json").write_text(json.dumps(gens[0] + gens[1], indent=1))
    return ids


if __name__ == "__main__":
    print("merged", merge(*map(Path, sys.argv[1:4])))
