"""Gen 4 training files: r9 (byte-identical) + the intent block with teacher targets, one file per arm (g32-4).

Usage: python scripts/build_intent_soft_mix.py --gate doc/runs/teachers_32m_intent_pilot_v2.json
           --run qwen=runs/teacher32/qwen_block/qwen_block [--run mistral=...] [--arms A,B]
The block readings of the gate's ensemble members are aggregated exactly as gated (gate v2: raw readings; v1: with the
content-free prior of the block session), averaged in log space and turned into targets (letters.target: the blend
uses the legacy tau 2.0, the "> .8 against gold" rule the ensemble tau the gate fitted on the fold, never the block):
arm A pure-where-agreeing, arm B the legacy r9 blend
(letters.target), arm C (g32-5 intentC, Fable Gen 4 audit §6) teacher-only softmax(z / tau_soft) with gold on top by the
margin, tau_soft fitted on the block so that the block mean p(gold) equals r9's own teacher-choice mean (--p-gold
overrides); tau_soft is a softness knob, not a calibration.
Each item records label_source teacher32, how (pure / legacy / soft / gold) and the members.
Writes OUT/train_r12_intent{A,B}.jsonl and OUT/report_train_r12_intent{A,B}.json, with the target entropy of the
block next to the r9 KD items of the same type and bucket (report only: the confidence-style check).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mayaz.eval.metrics import bucket_of
from mayaz.teachers import letters as L

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("teacher32_gate", ROOT / "scripts/teacher32_gate.py")
TG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TG)


def entropy(t: dict) -> float:
    p = np.array(list(t.values()), np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(t))) if len(t) > 1 else 0.0  # normalised to [0, 1]


def tv(a: dict, b: dict) -> float:
    return 0.5 * sum(abs(a[k] - b[k]) for k in a)


def retarget(block: list[dict], zs: dict[str, np.ndarray], tau: float, arm: str, members: list[str],
             tau_soft: float | None = None) -> tuple[list[dict], Counter]:
    out, how = [], Counter()
    for it in block:
        t, h = L.target(it, zs[it["id"]], tau, arm, tau_soft=tau_soft)
        how[h] += 1
        t32 = {"arm": arm, "how": h, "members": members, "tau": tau} | ({"tau_soft": tau_soft} if tau_soft else {})
        out.append({**it, "target": t, "meta": {**it["meta"], "label_source": "teacher32" if h != "gold" else
                                                it["meta"]["label_source"], "teacher32": t32}})
    return out, how


def soft_report(block: list[dict], new: list[dict], tau_soft: float, p_gold: float, compare: str,
                r9_pg: dict[str, list[float]]) -> dict:
    pg = np.array([it["target"][it["gold"]] for it in new])
    prev = {}
    if Path(compare).exists():
        ids = {it["id"] for it in block}
        for x in open(compare, encoding="utf-8"):
            if '"intent_soft"' in x:
                it = json.loads(x)
                if it["id"] in ids:
                    prev[it["id"]] = it["target"]
    tv_hard, tv_prev = defaultdict(list), defaultdict(list)
    for old, it in zip(block, new, strict=True):
        b = bucket_of(len(it["options"]))
        tv_hard[b].append(tv(it["target"], old["target"]))
        if it["id"] in prev:
            tv_prev[b].append(tv(it["target"], prev[it["id"]]))
    return {"tau_soft": round(tau_soft, 4), "p_gold_fit_to": round(p_gold, 4),
            "block_p_gold_mean": round(float(pg.mean()), 4),
            "block_p_gold_quantiles": {q: round(float(np.quantile(pg, q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
            "p_gold_by_bucket": {b: {"block": round(float(np.mean([it["target"][it["gold"]] for it in new
                                                                    if bucket_of(len(it["options"])) == b])), 4),
                                     "r9_teacher_choice": round(float(np.mean(v)), 4)}
                                 for b, v in sorted(r9_pg.items())},
            "block_max_prob_mean": round(float(np.mean([max(it["target"].values()) for it in new])), 4),
            "tv_to_item_targets_by_bucket": {b: round(float(np.mean(v)), 4) for b, v in sorted(tv_hard.items())},
            "tv_to_compare_by_bucket": {b: round(float(np.mean(v)), 4) for b, v in sorted(tv_prev.items())},
            "compare_file": Path(compare).name, "compare_matched": sum(len(v) for v in tv_prev.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default=str(ROOT / "doc/runs/teachers_32m_intent_pilot_v2.json"))
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--block", default=str(ROOT / "data/mayaz_v2_32m/intent_soft/block.jsonl"))
    ap.add_argument("--base", default=str(ROOT / "data/mayaz_v2_17m/train_r9_nodrop.jsonl"))
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--p-gold", type=float, help="arm C: block mean p(gold) to fit (default: r9 teacher-choice mean)")
    ap.add_argument("--compare", default=str(ROOT / "data/mayaz_v2_32m/train_r12_intentB.jsonl"),
                    help="arm C report: TV of the block targets to this file's block (Gen 4)")
    ap.add_argument("--out", default=str(ROOT / "data/mayaz_v2_32m"))
    a = ap.parse_args()
    gate = json.loads(Path(a.gate).read_text())
    ens = gate.get("ensemble")
    if not ens or not ens["usable"]:
        raise SystemExit(f"gate decision: {gate['decision']}")
    arms = a.arms.split(",")
    if "A" in arms and not ens["pure_eligible"]:  # arm C needs only a usable ensemble (no pure claim)
        raise SystemExit("arm A needs a pure-eligible ensemble (gate decision: arm B only)")
    runs = dict(x.split("=", 1) for x in a.run)
    if sorted(runs) != sorted(ens["members"]):
        raise SystemExit(f"--run {sorted(runs)} must be exactly the ensemble members {ens['members']}")
    block = [json.loads(x) for x in open(a.block)]
    items = {it["id"]: it for it in block}
    calibrate = gate.get("calibrate", True)  # gate v2: raw readings, exactly as gated
    per = {m: {r["id"]: np.array(r["z"]) for r in TG.rows_for(items, *TG.load_run(Path(d), items), calibrate=calibrate)}
           for m, d in runs.items()}
    zs = {i: np.mean([L.log_softmax(per[m][i]) for m in ens["members"]], 0) for i in items}
    base_lines = open(a.base, encoding="utf-8").readlines()
    base_h, base_pg = defaultdict(list), defaultdict(list)
    for x in base_lines:
        it = json.loads(x)
        if it["meta"].get("label_source") == "teacher" and it["type"] == "choice":
            base_h[bucket_of(len(it["options"]))].append(entropy(it["target"]))
            base_pg[bucket_of(len(it["options"]))].append(it["target"][it["gold"]])
    r9_pg = float(np.mean([v for x in base_pg.values() for v in x]))
    out = Path(a.out)
    for arm in arms:
        tau_soft = L.fit_tau_soft(block, zs, ens["tau"], a.p_gold or r9_pg) if arm == "C" else None
        new, how = retarget(block, zs, ens["tau"], arm, ens["members"], tau_soft)
        name = f"train_r12_intent{arm}"
        path = out / f"{name}.jsonl"
        path.write_text("".join(base_lines) + "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in new))
        bh = defaultdict(list)
        for it in new:
            bh[bucket_of(len(it["options"]))].append(entropy(it["target"]))
        rep = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "items": len(base_lines) + len(new),
               "base": {"file": Path(a.base).name, "items": len(base_lines), "byte_identical": True,
                        "sha256": hashlib.sha256(Path(a.base).read_bytes()).hexdigest(),
                        "teacher_targets": sum(json.loads(x)["meta"].get("label_source") == "teacher"
                                               for x in base_lines)},
               "by_block": dict(Counter([json.loads(x)["meta"].get("block", "base") for x in base_lines]
                                        + [it["meta"]["block"] for it in new])),
               "block": {"file": Path(a.block).name, "items": len(new), "arm": arm, "how": dict(how),
                         "members": ens["members"], "tau_from_fold": ens["tau"], "calibrate": calibrate,
                         "gate": {"file": Path(a.gate).name, "version": gate.get("gate_version", 1),
                                  "items_file": gate.get("items_file", "fold.jsonl")}},
               "entropy_report_only": {b: {"block_mean": round(float(np.mean(v)), 4),
                                           "r9_teacher_choice_mean": round(float(np.mean(base_h[b])), 4)
                                           if base_h[b] else None, "n": len(v)} for b, v in sorted(bh.items())},
               "r9_teacher_choice_p_gold_mean": round(r9_pg, 4),
               **({"soft": soft_report(block, new, tau_soft, a.p_gold or r9_pg, a.compare, base_pg)}
                  if arm == "C" else {}),
               "releasable": False, "releasable_reason": "V2 stays private; teacher outputs (Apache-2.0 models)",
               "scan": "block lines are audited intent32 lines (doc/runs/scan_train_r10_mix100k.json applies)"}
        (out / f"report_{name}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps({k: rep[k] for k in ("file", "items", "sha256")} | {"how": dict(how)}))


if __name__ == "__main__":
    main()
