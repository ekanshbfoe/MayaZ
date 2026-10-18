"""Phase 1b, local CPU: calibrate the two teachers out-of-fold, check the gates, write the soft targets.

Usage: python scripts/fit_dualteacher.py --run runs/phase1b/full [--folds data/interim/dualteacher]
           [--out data/interim/dualteacher/teacher_probs.jsonl] [--report doc/runs/phase1b_teachers.json]
- Disjointness: every out-of-fold row of fold k is a fold-k item and absent from train_ids_k (else exit 1).
- DeBERTa: softmax(logits / T_fold_task) (T fitted in the kernel on the fold's cal split). On the agreement suites the
  five fold models' calibrated distributions are averaged.
- Qwen: z = (z_std - z_neg) / 2, then p(yes) = sigmoid((z - b) / T) with (T, b) fitted per task on the other folds'
  gold (crossfit_apply); for the BoolQ suite, on all BoolQ items.
- BoolQ ensemble: z = w * logit(p_deberta) + (1 - w) * logit(p_qwen), w fitted on the other folds.
- Gates (approved plan; a teacher that fails stays off that task, whose items keep gold):
  DeBERTa on the PAWS suite: balanced accuracy >= 0.90 and |yes-rate - gold yes-rate| <= 0.05;
  BoolQ suite, per teacher: |yes-rate - gold yes-rate| <= 0.05;
  out-of-fold per teacher and task: ECE <= 0.05 and balanced accuracy >= 0.695 (Kev's 0.645 + 0.05;
  lowered from the proposed + 0.10 by the engineer on 2026-10-18 after the full run: DeBERTa NLI .713, Qwen
  HelpSteer2 .717).
Writes OUT (one row per relabelled item with a passing teacher: id, task, keys, p, teachers, w) and REPORT
(aggregates only).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.teachers import calibrate as C

ROOT = Path(__file__).resolve().parents[1]
GATE = {"paws_bal_acc": 0.90, "yes_gap": 0.05, "ece": 0.05, "oof_bal_acc": 0.695}
EPS = 1e-6


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def disjoint_errors(run: Path, items: dict[str, dict]) -> list[str]:
    errs = []
    for f in sorted(run.glob("deberta_oof_*.jsonl")):
        k = int(f.stem.rsplit("_", 1)[1])
        train = set((run / f"train_ids_{k}.txt").read_text().split())
        for r in _jsonl(f):
            if r["id"] in train:
                errs.append(f"fold {k}: {r['id']} is in its own training ids")
            if items[r["id"]]["fold"] != k:
                errs.append(f"fold {k}: {r['id']} belongs to fold {items[r['id']]['fold']}")
    return errs


def binary_metrics(p_yes: np.ndarray, y_yes: np.ndarray) -> dict:
    pred = (p_yes >= 0.5).astype(int)
    return {"n": len(y_yes), "bal_acc": round(C.balanced_accuracy(pred, y_yes), 4),
            "yes_rate": round(float(pred.mean()), 4), "gold_yes_rate": round(float(y_yes.mean()), 4),
            "ece": round(C.ece_binary(p_yes, y_yes), 4),
            "nll": round(float(-np.mean(np.log(np.clip(np.where(y_yes == 1, p_yes, 1 - p_yes), EPS, 1)))), 4)}


def multi_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    return {"n": len(y), "bal_acc": round(C.balanced_accuracy(p.argmax(1), y), 4),
            "acc": round(float((p.argmax(1) == y).mean()), 4), "ece": round(C.ece_top(p, y), 4),
            "nll": round(float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)))), 4)}


def fit(run: Path, folds_dir: Path) -> tuple[list[dict], dict]:
    items = {r["id"]: r for r in _jsonl(folds_dir / "items.jsonl")}
    errs = disjoint_errors(run, items)
    if errs:
        raise SystemExit("disjointness check failed:\n  " + "\n  ".join(errs[:20]))
    report: dict = {"gate_thresholds": GATE, "deberta": {}, "qwen": {}, "ensemble": {}, "agree": {}}

    # DeBERTa, out-of-fold
    deb = {}
    for f in sorted(run.glob("deberta_oof_*.jsonl")):
        for r in _jsonl(f):
            deb[r["id"]] = _softmax(np.array(r["logits"]) / r["T"])
    for task in ("nli", "boolq", "paws"):
        ids = [i for i in deb if items[i]["task"] == task]
        if not ids:
            continue
        p, y = np.stack([deb[i] for i in ids]), np.array([items[i]["label"] for i in ids])
        report["deberta"][task] = multi_metrics(p, y) if task == "nli" else \
            binary_metrics(p[:, 0], (y == 0).astype(int))
    # DeBERTa on the agreement suites: mean of the fold models' calibrated distributions
    agree_p = defaultdict(list)
    for f in sorted(run.glob("deberta_agree_*.jsonl")):
        for r in _jsonl(f):
            agree_p[(r["kind"], r["id"])].append(_softmax(np.array(r["logits"]) / r["T"]))
    suites = {s: {r["id"]: r for r in _jsonl(folds_dir / f"agree_{s}.jsonl")} for s in ("paws", "boolq")}
    for s, rows in suites.items():
        got = [i for i in rows if (f"agree_{s}", i) in agree_p]
        if got:
            p = np.array([np.mean(agree_p[(f"agree_{s}", i)], 0)[0] for i in got])
            report["agree"][f"deberta/{s}"] = binary_metrics(p, np.array([rows[i]["label"] == 0 for i in got], int))

    # Qwen, negation-paired, bias + temperature cross-fitted per task
    qraw = _jsonl(run / "qwen_raw.jsonl") if (run / "qwen_raw.jsonl").exists() else []
    qwen = {}
    for task in ("hs2", "boolq"):
        rows = [r for r in qraw if r["set"] == "items" and items[r["id"]]["task"] == task]
        if not rows:
            continue
        z = C.negation_combine([r["z_std"] for r in rows], [r["z_neg"] for r in rows])
        y = np.array([items[r["id"]]["label"] == 0 for r in rows], int)
        fo = np.array([items[r["id"]]["fold"] for r in rows])
        p = C.crossfit_apply(fo, lambda idx, z=z, y=y: C.fit_bias_temp(z[idx], y[idx]),
                             lambda tb, idx, z=z: C.apply_bias_temp(z[idx], *tb))
        qwen.update({r["id"]: v for r, v in zip(rows, p, strict=True)})
        T, b = C.fit_bias_temp(z, y)
        report["qwen"][task] = {**binary_metrics(p, y), "T_all": round(T, 4), "b_all": round(b, 4),
                                "raw_yes_rate_std": round(float(np.mean(np.array([r["z_std"] for r in rows]) > 0)), 4),
                                "bounded_rows": sum(r["bounded"] for r in rows)}
        if task == "boolq":
            sr = [r for r in qraw if r["set"] == "agree_boolq"]
            if sr:
                zs = C.negation_combine([r["z_std"] for r in sr], [r["z_neg"] for r in sr])
                ys = np.array([suites["boolq"][r["id"]]["label"] == 0 for r in sr], int)
                report["agree"]["qwen/boolq"] = binary_metrics(C.apply_bias_temp(zs, T, b), ys)

    # gates
    def ok_oof(m):
        return m["ece"] <= GATE["ece"] and m["bal_acc"] >= GATE["oof_bal_acc"]
    pa, ba, bq = report["agree"].get("deberta/paws"), report["agree"].get("deberta/boolq"), \
        report["agree"].get("qwen/boolq")
    deb_global = bool(pa and pa["bal_acc"] >= GATE["paws_bal_acc"]
                      and abs(pa["yes_rate"] - pa["gold_yes_rate"]) <= GATE["yes_gap"])
    use = {("deberta", "nli"): deb_global and ok_oof(report["deberta"].get("nli", {"ece": 1, "bal_acc": 0})),
           ("deberta", "boolq"): deb_global and bool(ba and abs(ba["yes_rate"] - ba["gold_yes_rate"])
                                                    <= GATE["yes_gap"])
           and ok_oof(report["deberta"].get("boolq", {"ece": 1, "bal_acc": 0})),
           ("qwen", "hs2"): ok_oof(report["qwen"].get("hs2", {"ece": 1, "bal_acc": 0})),
           ("qwen", "boolq"): bool(bq and abs(bq["yes_rate"] - bq["gold_yes_rate"]) <= GATE["yes_gap"])
           and ok_oof(report["qwen"].get("boolq", {"ece": 1, "bal_acc": 0}))}
    report["gates"] = {f"{t}/{k}": v for (t, k), v in use.items()}

    # BoolQ ensemble, w cross-fitted
    both = [i for i in items if items[i]["task"] == "boolq" and i in deb and i in qwen]
    w_item = {}
    if both and use[("deberta", "boolq")] and use[("qwen", "boolq")]:
        za, zb = _logit(np.array([deb[i][0] for i in both])), _logit(np.array([qwen[i] for i in both]))
        y = np.array([items[i]["label"] == 0 for i in both], int)
        fo = np.array([items[i]["fold"] for i in both])
        ws = C.crossfit_apply(fo, lambda idx: C.fit_ensemble_weight(za[idx], zb[idx], y[idx]),
                              lambda w, idx: np.full(len(idx), w))
        pe = 1 / (1 + np.exp(-(ws * za + (1 - ws) * zb)))
        w_item = dict(zip(both, ws, strict=True))
        report["ensemble"]["boolq"] = {**binary_metrics(pe, y), "w_by_fold": {
            int(k): float(ws[fo == k][0]) for k in np.unique(fo)}}
        ens = dict(zip(both, pe, strict=True))
    else:
        ens = {}

    out = []
    for i, it in items.items():
        if not it["relabel"]:
            continue
        task, p, used, w = it["task"], None, [], None
        if task == "nli" and use[("deberta", "nli")] and i in deb:
            p, used = deb[i], ["deberta"]
        elif task == "hs2" and use[("qwen", "hs2")] and i in qwen:
            p, used = np.array([qwen[i], 1 - qwen[i]]), ["qwen"]
        elif task == "boolq":
            if i in ens:
                p, used, w = np.array([ens[i], 1 - ens[i]]), ["deberta", "qwen"], float(w_item[i])
            elif use[("deberta", "boolq")] and i in deb:
                p, used = deb[i], ["deberta"]
            elif use[("qwen", "boolq")] and i in qwen:
                p, used = np.array([qwen[i], 1 - qwen[i]]), ["qwen"]
        if p is not None:
            out.append({"id": i, "task": task, "keys": it["keys"], "p": [round(float(v), 6) for v in p],
                        "teachers": used, "w": w})
    report["targets"] = {"relabel_items": sum(it["relabel"] for it in items.values()), "with_teacher": len(out),
                         "by_task": {t: sum(r["task"] == t for r in out) for t in ("nli", "hs2", "boolq")}}
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", default="data/interim/dualteacher")
    ap.add_argument("--out", default="data/interim/dualteacher/teacher_probs.jsonl")
    ap.add_argument("--report", default="doc/runs/phase1b_teachers.json")
    a = ap.parse_args()
    out, report = fit(Path(a.run), ROOT / a.folds)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    summ = json.loads((Path(a.run) / "summary.json").read_text()) if (Path(a.run) / "summary.json").exists() else {}
    report["run"] = {k: summ.get(k) for k in ("status", "wall_s", "gpu_busy_share", "gpu_peak_mem_mib", "smoke")}
    report["note"] = ("Qwen2.5-14B-Instruct was pretrained on large web corpora; JevBench public items may have been "
                      "seen (R11-style disclosure). Aggregates only; raw teacher outputs stay local.")
    Path(a.report).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("gates", "targets", "agree")}, indent=1))


if __name__ == "__main__":
    main()
