"""V2.5: build data/mayaz_v2 from v1 items plus the open-weight teacher's pass A/B outputs.

Usage:
  python scripts/build_v2.py --pass-a runs/relabel/Qwen3-32B-AWQ_A.jsonl --pass-b runs/relabel/Qwen3-32B-AWQ_B.jsonl
Steps: fit one teacher temperature per primitive on the calibration rows (random unselected train rows), arbitrate
every relabelled row (R1-R6, see mayaz.data.arbitrate), retarget v1's items (same option subsets), drop pruned
rows. test.jsonl and the calib halves are copied byte-identical; calib_holdout is for reporting only.
Outputs: data/mayaz_v2/{train,calib_dev,calib_holdout,test}.jsonl, arbitration.jsonl, report.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mayaz.data.arbitrate import apply_temperature, arbitrate, fit_temperature, retarget_items
from mayaz.data.items import row_target
from mayaz.data.schema import validate_item
from mayaz.data.sources import Row

ROOT = Path(__file__).resolve().parents[1]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p) if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="data/mayaz_v1")
    ap.add_argument("--work", default="data/mayaz_v2_work")
    ap.add_argument("--rows", default="data/interim/rows/train")
    ap.add_argument("--teacher", default="data/interim/teacher/full/teacher_full.jsonl")
    ap.add_argument("--pass-a", required=True)
    ap.add_argument("--pass-b", default=None)
    ap.add_argument("--out", default="data/mayaz_v2")
    a = ap.parse_args()
    v1, work, out = ROOT / a.v1, ROOT / a.work, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    kev = {t["row_id"]: t["probs"] for t in _jsonl(ROOT / a.teacher)}
    pass_a = {r["row_id"]: r for r in _jsonl(ROOT / a.pass_a)}
    pass_b = {r["row_id"]: r["judgements"] for r in _jsonl(ROOT / a.pass_b)} if a.pass_b else {}
    issues = {r["row_id"]: r["issue"] for r in _jsonl(work / "label_issues.jsonl")}
    calib_rows = {line.strip() for line in open(work / "passA_calibration_rows.txt") if line.strip()}
    rows: dict[str, Row] = {}
    for p in sorted((ROOT / a.rows).glob("*.jsonl")):
        for line in p.open():
            r = Row(**json.loads(line))
            if r.row_id in pass_a:
                rows[r.row_id] = r

    # one temperature per primitive, fitted on the calibration rows only
    pairs = defaultdict(list)
    for rid in calib_rows & set(pass_a):
        pairs[rows[rid].type].append((pass_a[rid]["probs"], rows[rid].gold))
    temps = {t: fit_temperature(ps) for t, ps in pairs.items()}
    acc = {t: float(np.mean([max(p, key=p.get) == g for p, g in ps])) for t, ps in pairs.items()}

    selected = {json.loads(line)["row_id"] for line in open(work / "relabel_selection.jsonl")}
    results, rules = {}, Counter()
    with open(out / "arbitration.jsonl", "w") as f:
        for rid in sorted(selected & set(pass_a)):
            r = rows[rid]
            pf = apply_temperature(pass_a[rid]["probs"], temps.get(r.type, 1.0))
            row = {"row_id": rid, "source": r.source, "type": r.type, "gold": r.gold, "options": r.options}
            res = arbitrate(row, pf, kev.get(rid), pass_b.get(rid, []), issues.get(rid, False),
                            v1=row_target(r, kev.get(rid))[0])
            results[rid] = res
            rules[(r.source, res["rule"])] += 1
            f.write(json.dumps({"row_id": rid, "source": r.source, "rule": res["rule"], "weight": res["weight"],
                                "p_f": pf, "gold": r.gold}) + "\n")

    items = _jsonl(v1 / "train.jsonl")
    new = retarget_items(items, results)
    bad = [(x["id"], e) for x in new for e in validate_item(x)]
    if bad:
        raise SystemExit(f"invalid v2 items: {bad[:5]}")
    with open(out / "train.jsonl", "w") as f:
        for x in new:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    for name in ("calib_dev", "calib_holdout", "test"):
        shutil.copyfile(v1 / f"{name}.jsonl", out / f"{name}.jsonl")

    def gold_p(xs: list[dict]) -> float:
        return float(np.mean([x["target"][x["gold"]] for x in xs]))

    changed = [x for x in new if "rule" in x["meta"]]
    before = {x["id"]: x for x in items}
    by_src = defaultdict(Counter)
    for (s, rule), n in rules.items():
        by_src[s][rule] = n
    report = {"temperatures": temps, "teacher_calibration_accuracy": acc,
              "calibration_rows": {t: len(ps) for t, ps in pairs.items()},
              "relabelled_rows": len(results), "rules": {s: dict(c) for s, c in sorted(by_src.items())},
              "items_v1": len(items), "items_v2": len(new), "items_pruned": len(items) - len(new),
              "retargeted_items": len(changed), "mean_gold_target_retargeted_v1": gold_p(
                  [before[x["id"]] for x in changed]) if changed else None,
              "mean_gold_target_retargeted_v2": gold_p(changed) if changed else None,
              "pass_a_coverage_p10": float(np.quantile([r["coverage"] for r in pass_a.values()], 0.1)),
              "teacher_vs_gold_on_selected": float(np.mean([max(pass_a[r]["probs"], key=pass_a[r]["probs"].get)
                                                            == rows[r].gold for r in selected & set(pass_a)]))}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
