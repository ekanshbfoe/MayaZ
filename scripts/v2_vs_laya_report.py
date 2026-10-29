"""V2-vs-Laya evaluation report (engineer request 2026-10-29): aggregate metrics over every set for every model, with
paired statistics. Runs on the Kaggle aggregate kernel (kaggle/v2laya, job "report"), so per-item predictions on
the private eval-only sets and the gazelle93 pressure set never leave Kaggle; only the aggregates are downloaded.

Usage: python scripts/v2_vs_laya_report.py --model NAME=PREDS_DIR [...] --ref laya
           --set KEY:LABEL=FILE_OR_DIR[,...] [...] --gate1 DIR --proxy DIR --calib-dev FILE --out OUT
           [--extra NAME=FILE.json ...] [--override NAME=PREDS_DIR ...]
PREDS_DIR (comma-separated for several) holds any number of *.jsonl shards of {"id", "probs", "choice"[, "error"]}
rows (laya_predict.py, mayaz_predict_items.py); a duplicate id fails the report, and so does an item of any set
missing for any model. Rows carry "set" (the predictors' NAME or NAME/<file>): a --set KEY reads the rows of
that set, --gate1 / --proxy / --calib-dev the rows of "gate1" / "proxy" / "calib_dev", so equal ids in different
sets never mix.
Per set and model: accuracy (95% Wilson), balanced accuracy on yes/no items, accuracy by type and option bucket,
ECE (top label, 10 bins) / Brier (sum over options) / NLL as shipped and after refitting per type x bucket
temperatures on calib-dev for that model (mayaz.eval.calibration.fit_temperatures on log-probabilities, the
same fitter MayaZ's releases use), errors (unanswered items). Against --ref: accuracy delta with a 95% group
bootstrap CI (1,000 resamples over item groups) and the exact McNemar p. Gate 1 slices: the locked
mayaz.eval.gate1.summarize and paired_bootstrap. Proxy dev: mayaz.proxy selection and all-family scores.
LABEL marks each set "neutral", "mayaz_built" or "home_turf". Writes OUT/v2_vs_laya.json (aggregates only).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.diag.split import assert_not_sealed
from mayaz.eval import gate1 as G
from mayaz.eval.calibration import fit_temperatures
from mayaz.runtime import bucket, softmax, temperature_for

LABELS = ("neutral", "mayaz_built", "home_turf")
EPS = 1e-12


def load_jsonl(paths) -> list[dict]:
    out = []
    for p in map(Path, paths):
        for f in sorted(p.glob("*.jsonl")) if p.is_dir() else [p]:
            assert_not_sealed(f)
            with open(f) as fh:
                out += [json.loads(x) for x in fh if x.strip()]
    return out


def load_preds(d: str) -> dict[tuple[str, str], dict]:
    """d: one directory or several, comma-separated (shards from several kernels). Keyed by (set, id)."""
    preds: dict[tuple[str, str], dict] = {}
    for r in load_jsonl(d.split(",")):
        k = (r.get("set") or "", r["id"])
        if k in preds:
            raise ValueError(f"{d}: duplicate prediction for {k}")
        preds[k] = r
    return preds


def subset(preds: dict[tuple[str, str], dict], key: str) -> dict[str, dict]:
    """The predictions of one evaluation set: rows whose set is `key` or `key/<file>`."""
    out: dict[str, dict] = {}
    for (s, i), r in preds.items():
        if s == key or s.startswith(key + "/"):
            if i in out:
                raise ValueError(f"set {key}: id {i} predicted twice")
            out[i] = r
    return out


def complete(items: list[dict], preds: dict[str, dict], name: str, model: str) -> None:
    missing = [it["id"] for it in items if it["id"] not in preds]
    if missing:
        raise ValueError(f"{model} has no prediction for {len(missing)} items of {name} (e.g. {missing[0]})")


def correct(it: dict, r: dict) -> int:
    return int(r.get("choice") is not None and "error" not in r and r["choice"] == it["gold"])


def balanced_accuracy(items: list[dict], c: list[int]) -> float | None:
    by: dict[str, list[int]] = defaultdict(list)
    for it, x in zip(items, c, strict=True):
        by[it["gold"]].append(x)
    return float(np.mean([np.mean(v) for v in by.values()])) if len(by) >= 2 else None


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def mcnemar_exact(a: list[int], b: list[int]) -> dict:
    """Two-sided exact McNemar test on paired 0/1 outcomes (b10 = A right only, b01 = B right only)."""
    b10 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b01 = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n, k = b10 + b01, min(b10, b01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": b10, "b_only": b01, "p": p}


def group_bootstrap_delta(items: list[dict], ca: list[int], cb: list[int], n: int = 1000, seed: int = 0) -> list:
    """95% CI of mean(cb) - mean(ca) over resamples of item groups."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[str(it.get("group", it["id"]))].append(i)
    idx = list(groups.values())
    da = np.array([sum(ca[i] for i in g) for g in idx], float)
    db = np.array([sum(cb[i] for i in g) for g in idx], float)
    m = np.array([len(g) for g in idx], float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(idx), size=(n, len(idx)))
    d = (db[draws].sum(1) - da[draws].sum(1)) / m[draws].sum(1)
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def _logits(it: dict, r: dict) -> np.ndarray:
    return np.log(np.maximum([r["probs"][o["key"]] for o in it["options"]], EPS))


def calibration(items: list[dict], preds: dict, temps: dict | None = None) -> dict:
    conf, corr, brier, nll = [], [], [], []
    for it in items:
        r = preds[it["id"]]
        z = _logits(it, r)
        p = softmax(z, temperature_for(temps, it["type"], len(z))) if temps else np.exp(z) / np.exp(z).sum()
        g = [o["key"] for o in it["options"]].index(it["gold"])
        y = np.zeros(len(p))
        y[g] = 1
        conf.append(float(p.max()))
        corr.append(int(p.argmax() == g and "error" not in r))
        brier.append(float(((p - y) ** 2).sum()))
        nll.append(float(-math.log(max(p[g], EPS))))
    return {"ece": G.ece(conf, corr), "brier": float(np.mean(brier)), "nll": float(np.mean(nll))}


def refit(dev: list[dict], preds: dict) -> dict:
    gold = [[o["key"] for o in it["options"]].index(it["gold"]) for it in dev]
    return fit_temperatures([it["type"] for it in dev], [_logits(it, preds[it["id"]]) for it in dev], gold)


def set_metrics(items: list[dict], preds: dict, temps: dict) -> dict:
    c = [correct(it, preds[it["id"]]) for it in items]
    by_type, by_bucket = defaultdict(list), defaultdict(list)
    for it, x in zip(items, c, strict=True):
        by_type[it["type"]].append(x)
        by_bucket[bucket(len(it["options"]))].append(x)
    noul = [(it, x) for it, x in zip(items, c, strict=True) if it["type"] == "noul"]
    return {"n": len(items), "accuracy": float(np.mean(c)), "acc_ci95": wilson(sum(c), len(c)),
            "balanced_accuracy_noul": balanced_accuracy([a for a, _ in noul], [b for _, b in noul]) if noul else None,
            "by_type": {t: {"n": len(v), "accuracy": float(np.mean(v))} for t, v in sorted(by_type.items())},
            "by_bucket": {b: {"n": len(v), "accuracy": float(np.mean(v))} for b, v in sorted(by_bucket.items())},
            "errors": sum(1 for it in items if "error" in preds[it["id"]]),
            "calibration_shipped": calibration(items, preds), "calibration_refit": calibration(items, preds, temps)}


def paired(items: list[dict], pa: dict, pb: dict) -> dict:
    ca = [correct(it, pa[it["id"]]) for it in items]
    cb = [correct(it, pb[it["id"]]) for it in items]
    return {"delta_acc": float(np.mean(cb) - np.mean(ca)), "ci95": group_bootstrap_delta(items, ca, cb),
            "mcnemar": mcnemar_exact(ca, cb)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=PREDS_DIR")
    ap.add_argument("--ref", default="laya")
    ap.add_argument("--set", action="append", default=[], help="KEY:LABEL=FILE_OR_DIR[,...] (KEY = prediction set)")
    ap.add_argument("--gate1", default=None)
    ap.add_argument("--proxy", default=None)
    ap.add_argument("--calib-dev", required=True)
    ap.add_argument("--extra", action="append", default=[], help="NAME=FILE.json, copied into the report")
    ap.add_argument("--override", action="append", default=[], help="NAME=PREDS_DIR rows replacing NAME's rows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from mayaz.proxy import proxy_score, selection_score

    models = dict(m.split("=", 1) for m in a.model)
    allp = {m: load_preds(d) for m, d in models.items()}
    overridden = {}
    for o in a.override:  # Fable VL-5: re-run rows replace the earlier rows of the same (set, id), never add items
        m, d = o.split("=", 1)
        rows = load_preds(d)
        missing = [k for k in rows if k not in allp[m]]
        if missing:
            raise ValueError(f"override for {m} has {len(missing)} rows the model never had (e.g. {missing[0]})")
        allp[m].update(rows)
        overridden[m] = {s: sum(1 for k in rows if k[0] == s) for s in sorted({k[0] for k in rows})}
    dev = load_jsonl([a.calib_dev])
    temps = {}
    for m in models:
        pd = subset(allp[m], "calib_dev")
        complete(dev, pd, "calib_dev", m)
        temps[m] = refit(dev, pd)
    report = {"label": "Self-run evaluation, unofficial; JevBench numbers: Self-run on JevBench public items, "
                       "unofficial; gazelle93 pressure set: aggregates only, credit gazelle93",
              "ref": a.ref, "models": list(models), "overridden_rows": overridden,
              "temperatures_refit_on_calib_dev": temps, "sets": {}}
    sets = {}
    for s in a.set:
        head, paths = s.split("=", 1)
        name, label = head.split(":")
        if label not in LABELS:
            raise ValueError(f"{name}: label {label!r} not in {LABELS}")
        sets[name] = (label, load_jsonl(paths.split(",")))
    for name, (label, items) in sets.items():
        preds = {m: subset(allp[m], name) for m in models}
        for m in models:
            complete(items, preds[m], name, m)
        report["sets"][name] = {
            "label": label, "n": len(items),
            "models": {m: set_metrics(items, preds[m], temps[m]) for m in models},
            "vs_ref": {m: paired(items, preds[a.ref], preds[m]) for m in models if m != a.ref}}
    if a.gate1:
        items = load_jsonl([a.gate1])
        preds = {m: subset(allp[m], "gate1") for m in models}
        for m in models:
            complete(items, preds[m], "gate1", m)
        report["gate1"] = {"label": "mayaz_built",
                           "summary": {m: G.summarize(items, preds[m]) for m in models},
                           "vs_ref": {m: G.paired_bootstrap(items, preds[a.ref], preds[m])
                                      for m in models if m != a.ref}}
    if a.proxy:
        items = load_jsonl([a.proxy])
        preds = {m: subset(allp[m], "proxy") for m in models}
        for m in models:
            complete(items, preds[m], "proxy", m)
        corr = {m: {it["id"]: correct(it, preds[m][it["id"]]) for it in items} for m in models}
        report["proxy"] = {"label": "home_turf",
                           "models": {m: {"selection": selection_score(items, corr[m]),
                                          "all_families": proxy_score(items, corr[m])} for m in models}}
    report["extra"] = {k: json.loads(Path(v).read_text()) for k, v in (e.split("=", 1) for e in a.extra)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2_vs_laya.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({n: {m: round(v["accuracy"], 4) for m, v in s["models"].items()}
                      for n, s in report["sets"].items()}, indent=1))


if __name__ == "__main__":
    main()
