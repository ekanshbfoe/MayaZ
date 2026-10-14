"""Per-slice noise floor from repeated Step-0 seeds of one recipe (research/v2-17m/program.md).

Usage: python scripts/noise_floor.py --preds P_SEED0.jsonl P_SEED1.jsonl P_SEED2.jsonl [--gate1 data/gate1]
           [--out research/v2-17m/noise_floor.json]
floor(slice) = max(0.01, max - min of the slice's primary error over the seeds). JevBench seed spread is reported
alongside when --jev run folders are given.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mayaz.eval import gate1 as G


def _jsonl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--jev", nargs="*", default=[])
    ap.add_argument("--gate1", default="data/gate1")
    ap.add_argument("--calib-dev", nargs="*", type=float, default=[], help="calib-dev accuracy of each seed")
    ap.add_argument("--out", default="research/v2-17m/noise_floor.json")
    a = ap.parse_args()
    items = [it for p in sorted((Path(a.gate1) / "suites").glob("*.jsonl")) for it in _jsonl(p)]
    errs = {}
    for p in a.preds:
        s = G.summarize(items, {r["id"]: r for r in _jsonl(p)})
        for k, v in s.items():
            errs.setdefault(k, []).append(v["error"])
    floor = {k: max(0.01, max(v) - min(v)) for k, v in errs.items()}
    out = {**floor, "_seeds": len(a.preds), "_errors": errs}
    if a.calib_dev:
        out["_calib_dev"] = max(a.calib_dev) - min(a.calib_dev)
        out["_calib_dev_acc"] = a.calib_dev
    if a.jev:
        accs = [sum(r["correct"] for r in _jsonl(Path(j) / "results.jsonl")) / 231 for j in a.jev]
        out["_jevbench_acc"] = accs
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
