"""32M Generation 3 mix: the audited 100k mix minus whole blocks (Fable Gen 2 audit, FABLE_AUDIT_GEN2_32M.md).

Usage: python scripts/build_mix70k.py [--mix FILE] [--base FILE] [--drop intent32 --drop yesno32] [--out DIR]
No new rows and no re-sampling: every kept line is copied byte-for-byte from train_r10_mix100k.jsonl (sha 7d2a321d), in
its order, so the protected-set scan of that file covers this one. The mix's first lines must equal the r9 file
(57,388 items, the 17M teacher soft targets) byte-for-byte, and no r9 block can be dropped. Default drop: intent32
and yesno32 (OOD confidence on junk, CondaQA dont_know shift, no gain on their own targets) -> 70,388 items.
Writes OUT/train_r11_mix70k.jsonl, OUT/report_train_r11_mix70k.json (aggregates only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NAME = "train_r11_mix70k"
DROP = ("intent32", "yesno32")


def derive(mix: Path, base: Path, drop: set[str]) -> tuple[list[str], dict]:
    lines, r9 = open(mix, encoding="utf-8").readlines(), open(base, encoding="utf-8").readlines()
    if lines[:len(r9)] != r9:
        raise SystemExit(f"the mix's first {len(r9)} lines are not byte-identical to {base.name}")
    block = [json.loads(x)["meta"].get("block", "?") for x in lines]
    r9_blocks, all_blocks = set(block[:len(r9)]), set(block)
    if drop & r9_blocks:
        raise SystemExit(f"refusing to drop r9 block(s) {sorted(drop & r9_blocks)}")
    if drop - all_blocks:
        raise SystemExit(f"block(s) {sorted(drop - all_blocks)} not in the mix")
    kept = [x for x, b in zip(lines, block, strict=True) if b not in drop]
    teacher = sum(json.loads(x)["meta"].get("label_source") == "teacher" for x in r9)
    return kept, {"base_items": len(r9), "base_teacher_targets": teacher,
                  "dropped": dict(Counter(b for b in block if b in drop)),
                  "by_block": dict(Counter(b for b in block if b not in drop))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", default=str(ROOT / "runs/cpujob_32_mix32_r9b/mix32/train_r10_mix100k.jsonl"))
    ap.add_argument("--base", default=str(ROOT / "data/mayaz_v2_17m/train_r9_nodrop.jsonl"))
    ap.add_argument("--drop", action="append", default=None)
    ap.add_argument("--out", default=str(ROOT / "data/mayaz_v2_32m"))
    a = ap.parse_args()
    mix, base = Path(a.mix), Path(a.base)
    kept, info = derive(mix, base, set(a.drop or DROP))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{OUT_NAME}.jsonl"
    path.write_text("".join(kept), encoding="utf-8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    rep = {"file": path.name, "sha256": sha(path), "items": len(kept),
           "derived_from": {"file": mix.name, "sha256": sha(mix)},
           "base": {"file": base.name, "sha256": sha(base), "items": info["base_items"],
                    "teacher_targets": info["base_teacher_targets"], "byte_identical": True},
           "dropped": info["dropped"], "by_block": info["by_block"], "releasable": False,
           "releasable_reason": "kept false conservatively (V2 stays private); with the default drop the file holds no "
                                 "mandate-only source (ANLI / MNLI / MTOP were in yesno32 / intent32)",
           "scan": "subset of train_r10_mix100k lines; its scan (doc/runs/scan_train_r10_mix100k.json) applies"}
    (out / f"report_{OUT_NAME}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("items", "dropped", "by_block", "sha256")}, indent=1))


if __name__ == "__main__":
    main()
