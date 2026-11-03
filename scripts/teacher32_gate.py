"""Gen 4 teacher gate (research/v2-32m/teachers/intent_gate.json) on the pilot fold outputs of each teacher kernel.

Usage: python scripts/teacher32_gate.py --run qwen=runs/teacher32/qwen_fold/qwen_fold --run mistral=... \
           [--items data/mayaz_v2_32m/intent_soft/fold.jsonl] [--out doc/runs/teachers_32m_intent_pilot.json]
Per teacher: content-free calibration, shift aggregation, the usable / pure-eligible checks (mayaz.teachers.letters),
plus report-only readings (accuracy by option-count bucket, raw flip and position spread). Then the ensemble of the
usable teachers, re-gated, and the pre-registered decision. Aggregates only.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.eval.metrics import bucket_of
from mayaz.teachers import letters as L

ROOT = Path(__file__).resolve().parents[1]


def load_run(d: Path, items: dict[str, dict]) -> tuple[dict[str, dict], dict]:
    reads: dict[str, dict[int, list[float]]] = defaultdict(dict)
    for x in open(d / "raw.jsonl"):
        r = json.loads(x)
        reads[r["id"]][r["s"]] = r["lp"]
    cf: dict[tuple[str, int], list[list[float]]] = defaultdict(list)
    for x in open(d / "cf.jsonl"):
        r = json.loads(x)
        cf[(r["question"], r["k"])].append(r["lp"])
    missing = [i for i, it in items.items() if set(reads.get(i, {})) != set(L.shifts(len(it["options"])))]
    if missing:
        raise SystemExit(f"{d}: {len(missing)} items without every shift, e.g. {missing[:3]}")
    return reads, cf


def rows_for(items: dict[str, dict], reads: dict, cf: dict, calibrate: bool = True) -> list[dict]:
    out = []
    for i, it in items.items():
        k, keys = len(it["options"]), [o["key"] for o in it["options"]]
        prior = L.content_free_prior(cf[(it["question"], k)]) if calibrate else np.zeros(k)
        z, per = L.aggregate(reads[i], prior, k)
        g = keys.index(it["gold"])
        out.append({"id": i, "source": it["source"], "keys": keys, "gold": g, "k": k, "z": z.tolist(),
                    "shift_argmax": [int(np.argmax(v)) for v in per.values()],
                    "shift_gold_hit": [(L.order(k, s).index(g), bool(int(np.argmax(v)) == g)) for s, v in per.items()]})
    return out


def report_only(rows: list[dict], raw_rows: list[dict]) -> dict:
    by_b = defaultdict(list)
    for r in rows:
        by_b[bucket_of(r["k"])].append(int(np.argmax(r["z"])) == r["gold"])
    pos = defaultdict(list)
    for r in raw_rows:
        for j, h in r["shift_gold_hit"]:
            pos[j].append(h)
    pa = [np.mean(v) for v in pos.values() if len(v) >= L.GATE["position_min_reads"]]
    return {"acc_by_bucket": {b: round(float(np.mean(v)), 4) for b, v in sorted(by_b.items())},
            "n_by_bucket": {b: len(v) for b, v in sorted(by_b.items())},
            "raw_flip": float(np.mean([len(set(r["shift_argmax"])) > 1 for r in raw_rows])),
            "raw_position_spread": float(max(pa) - min(pa)) if len(pa) > 1 else 0.0,
            "raw_acc": float(np.mean([int(np.argmax(r["z"])) == r["gold"] for r in raw_rows]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR holding raw.jsonl / cf.jsonl")
    ap.add_argument("--items", default=str(ROOT / "data/mayaz_v2_32m/intent_soft/fold.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "doc/runs/teachers_32m_intent_pilot.json"))
    a = ap.parse_args()
    items = {it["id"]: it for it in map(json.loads, open(a.items))}
    res, good, all_rows = {"items": len(items), "teachers": {}}, {}, {}
    for name, d in (x.split("=", 1) for x in a.run):
        reads, cf = load_run(Path(d), items)
        rows, raw_rows = rows_for(items, reads, cf), rows_for(items, reads, cf, calibrate=False)
        g = L.gate(rows, L.cf_stats(cf))
        g.update(report_only(rows, raw_rows))
        g["position_acc"] = {str(j): round(v, 4) for j, v in sorted(g["position_acc"].items())}
        g["stats"] = json.loads((Path(d) / "stats.json").read_text()) if (Path(d) / "stats.json").exists() else None
        res["teachers"][name] = g
        all_rows[name] = rows
        if g["usable"]:
            good[name] = rows
    names = list(all_rows)
    if len(names) == 2:
        pa, pb = ({r["id"]: int(np.argmax(r["z"])) for r in all_rows[n]} for n in names)
        gold = {r["id"]: r["gold"] for r in all_rows[names[0]]}
        dis = [i for i in gold if pa[i] != pb[i]]
        res["agreement"] = {"argmax_agree": 1 - len(dis) / len(gold), "disagreements": len(dis),
                            **{f"{n}_right_on_disagreements": float(np.mean([p[i] == gold[i] for i in dis]))
                               if dis else None for n, p in zip(names, (pa, pb), strict=True)}}
    if good:
        members = list(good)
        ens = []
        for j, r in enumerate(good[members[0]]):
            z = np.mean([L.log_softmax(np.array(good[m][j]["z"])) for m in members], 0)
            ens.append({**r, "z": z.tolist(), "shift_argmax": [int(np.argmax(z))]})  # flip/position: members' checks
        cf_worst = {"raw_tv": max(res["teachers"][m]["raw_tv"] for m in members),
                    "loo_residual": max(res["teachers"][m]["loo_residual"] for m in members)}
        ge = L.gate(ens, cf_worst)
        ge["position_spread"] = max(res["teachers"][m]["position_spread"] for m in members)
        ge["flip"] = max(res["teachers"][m]["flip"] for m in members)
        ge.pop("position_acc")
        ge["members"] = members
        ge["pure_eligible"] = ge["pure_eligible"] and all(res["teachers"][m]["pure_eligible"] for m in members)
        res["ensemble"] = ge
        res["decision"] = ("arms A and B" if ge["usable"] and ge["pure_eligible"] else
                           "arm B only (legacy targets; A == B)" if ge["usable"] else "stop: ensemble not usable")
    else:
        res["decision"] = "stop: no usable teacher"
    Path(a.out).write_text(json.dumps(res, indent=1))
    for n, g in res["teachers"].items():
        print(n, {k: g[k] for k in ("acc", "flip", "position_spread", "attractor_share", "ece_crossfit", "raw_tv",
                                    "loo_residual", "sharp_share", "fails", "pure_fails", "usable", "pure_eligible")})
    print("decision:", res["decision"])


if __name__ == "__main__":
    main()
