"""Family K3: paired comparison of two held-out runs (scripts/evaluate_heldout.py outputs) on identical items.

Usage: python scripts/compare_heldout.py --a runs/heldout_v1/heldout --b runs/heldout_68m/heldout \
           [--names v1-32m 68m] [--out doc/runs/68m_heldout_metrics.json]
Per set: accuracy of both, the paired gain b - a with a 95% bootstrap CI (10k resamples of item ids), KL / Brier.
Pools: internal test, typed_decisions, and the micro-average over non-subjective eval sets.
Decision rule (fixed in the plan before the run): distil only if the gain's lower bound is > 0 on BOTH the internal
test and typed_decisions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mayaz.eval.heldout import as_item

SUBJECTIVE = {"amazon_reviews", "go_emotions", "dair_emotion", "sst5"}
DECIDE = ("test", "typed_decisions")


def gold_of(data: Path, name: str) -> dict[str, str]:
    p = data / f"{name}.jsonl" if name == "test" else data / "eval" / f"{name}.jsonl"
    return {(r := as_item(json.loads(line)))["id"]: r["gold"] for line in open(p)}


def correct(pred_file: Path, gold: dict[str, str]) -> dict[str, int]:
    out = {}
    for line in open(pred_file):
        r = json.loads(line)
        out[r["id"]] = int(r["keys"][int(np.argmax(r["pred"]))] == gold[r["id"]])
    return out


def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return {"n": len(a), "acc_a": float(a.mean()), "acc_b": float(b.mean()), "gain": float(b.mean() - a.mean()),
            "gain_lo": float(np.percentile(d, 2.5)), "gain_hi": float(np.percentile(d, 97.5))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=["v1-32m", "68m"])
    ap.add_argument("--data", default="data/mayaz_v1")
    ap.add_argument("--out", default="doc/runs/68m_heldout_metrics.json")
    a = ap.parse_args()
    A, B, data = Path(a.a), Path(a.b), Path(a.data)
    ma, mb = (json.loads((d / "heldout_metrics.json").read_text()) for d in (A, B))
    sets = sorted(p.stem for p in (A / "predictions").glob("*.jsonl"))
    res, pool = {"names": a.names, "sets": {}}, {"a": [], "b": []}
    for s in sets:
        g = gold_of(data, s)
        ca, cb = correct(A / "predictions" / f"{s}.jsonl", g), correct(B / "predictions" / f"{s}.jsonl", g)
        ids = sorted(ca.keys() & cb.keys())
        if len(ids) != len(ca) or len(ids) != len(cb):
            raise SystemExit(f"{s}: item ids differ ({len(ca)} vs {len(cb)}, {len(ids)} shared)")
        va, vb = np.array([ca[i] for i in ids]), np.array([cb[i] for i in ids])
        row = paired(va, vb)
        for tag, m in (("a", ma), ("b", mb)):
            o = m[s]["metrics"]["overall"]
            row[f"kl_{tag}"], row[f"brier_{tag}"] = o.get("kl"), o.get("brier")
        res["sets"][s] = row
        if s not in SUBJECTIVE and s not in DECIDE:
            pool["a"].append(va)
            pool["b"].append(vb)
    res["eval_micro_non_subjective"] = paired(np.concatenate(pool["a"]), np.concatenate(pool["b"]))
    res["proceed_with_distillation"] = all(res["sets"][s]["gain_lo"] > 0 for s in DECIDE)
    res["typed_decisions_clears_0.77"] = res["sets"]["typed_decisions"]["acc_b"] >= 0.77
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    na, nb = a.names
    print(f"{'set':20s} {na:>8s} {nb:>8s}   gain [95% CI]")
    for s, r in [*res["sets"].items(), ("non-subj eval", res["eval_micro_non_subjective"])]:
        ci = f"[{r['gain_lo']:+.4f}, {r['gain_hi']:+.4f}]"
        print(f"{s:20s} {r['acc_a']:8.4f} {r['acc_b']:8.4f}   {r['gain']:+.4f} {ci}")
    print("proceed_with_distillation:", res["proceed_with_distillation"],
          "| typed_decisions >= 0.77:", res["typed_decisions_clears_0.77"])


if __name__ == "__main__":
    main()
