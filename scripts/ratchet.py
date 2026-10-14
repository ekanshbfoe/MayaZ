"""V2 regression ratchet (doc/rules/v2.md §4-5): candidate M_N against the previous best M_{N-1}. Aggregates only.

Usage: python scripts/ratchet.py --id ID --target SLICE[,SLICE] \
           --a-gate1 PREDS_A.jsonl --b-gate1 PREDS_B.jsonl [--gate1 data/gate1] \
           [--a-jev RUN_A --b-jev RUN_B] [--a-bench BENCH_A.json --b-bench BENCH_B.json] \
           [--noise-floor research/v2-17m/noise_floor.json] [--out doc/runs/ratchet_ID.json]
PREDS files hold one {"id", "probs", "choice"} per Gate 1 item (scripts/v2diag_evaluate.py output, or the torch path).
RUN_A / RUN_B are JevBench run folders (scripts/jevbench_run.py: results.jsonl, memory.json; setting C).
BENCH files are scripts/bench_server.py outputs (--cpu 10% --mem 512M, the same item set for both models).
Criteria (all must PASS; missing inputs give PENDING, which is not a PASS):
  G1_target   every target slice: delta < -floor and the 95% CI upper bound < 0 (paired group bootstrap)
  G1_others   no other slice worse by more than its floor (delta > floor with the CI lower bound > 0 fails)
  order       order slice stays at 0 flips
  G2_jevbench JevBench public accuracy change: paired bootstrap 95% CI lower bound > -6.5 pt (no-regression test
              sized to the 231-item CI of about +-6.5 pt; engineer decision 2026-10-14, was -2 pt)
  rss         VmHWM < 400 MB in the bench and in the JevBench run
  latency     overall p50 and p95 not above M_{N-1} by more than max(10%, 50 ms) (10% CPU timing noise)
Exit status 0 = PASS, 1 = FAIL, 2 = PENDING. JevBench numbers carry "Self-run on JevBench public items, unofficial"
and the note that JevBench public is used for selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from mayaz.eval import gate1 as G

JEV = "Self-run on JevBench public items, unofficial; used for V2 model selection (disclosed)"
DEFAULT_FLOOR = 0.01
RSS_MB = 400.0
JEV_MIN_LO = -0.065


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def load_preds(p: str) -> dict[str, dict]:
    return {r["id"]: r for r in _jsonl(Path(p))}


def gate1_items(root: Path) -> list[dict]:
    return [it for p in sorted((root / "suites").glob("*.jsonl")) for it in _jsonl(p)]


def judge_gate1(boot: dict, targets: list[str], floor: dict) -> dict:
    out = {}
    tgt = {s: boot[s] for s in targets if s in boot}
    missing = [s for s in targets if s not in boot]
    ok_t = not missing and all(r["delta"] < -floor.get(s, DEFAULT_FLOOR) and r["ci95"][1] < 0
                               for s, r in tgt.items())
    out["G1_target"] = {"status": "PASS" if ok_t else "FAIL", "slices": tgt, "missing": missing}
    worse = {s: r for s, r in boot.items() if s not in targets and s != "order"
             and r["delta"] > floor.get(s, DEFAULT_FLOOR) and r["ci95"][0] > 0}
    out["G1_others"] = {"status": "FAIL" if worse else "PASS", "worse": worse}
    o = boot.get("order")
    out["order"] = {"status": "PENDING" if o is None else "PASS" if o["error_b"] == 0 else "FAIL",
                    "flip_rate_b": None if o is None else o["error_b"]}
    return out


def jev_correct(run: Path) -> dict[str, bool]:
    return {r["task_id"]: bool(r.get("correct")) for r in _jsonl(run / "results.jsonl")}


def judge_jev(a: Path | list[Path], b: Path, n: int = 2000, seed: int = 0) -> dict:
    """a: the baseline run, or several seed runs of the baseline recipe (per item, their mean correctness)."""
    runs = a if isinstance(a, list) else [a]
    cas, cb = [jev_correct(r) for r in runs], jev_correct(b)
    ids = sorted(set(cb).intersection(*cas))
    if any(len(ids) != len(c) for c in [*cas, cb]):
        return {"status": "FAIL", "reason": f"item sets differ: {[len(c) for c in cas]} vs {len(cb)}, "
                                            f"shared {len(ids)}"}
    pa = np.mean([[c[i] for i in ids] for c in cas], axis=0)
    x = np.array([cb[i] for i in ids], float) - pa
    rng = np.random.default_rng(seed)
    boots = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    hwm = max(*(_hwm(r / "memory.json") for r in runs), _hwm(b / "memory.json"))
    return {"status": "PASS" if lo > JEV_MIN_LO else "FAIL", "label": JEV, "n": len(ids), "seeds_a": len(cas),
            "acc_a": float(pa.mean()), "acc_b": float(np.mean([cb[i] for i in ids])),
            "delta": float(x.mean()), "ci95": [float(lo), float(hi)],
            "rule": f"CI lower bound > {JEV_MIN_LO * 100:+.1f} pt",
            "vmhwm_max_mb_run": hwm}


def _hwm(p: Path) -> float:
    if not p.exists():
        return float("nan")
    d = json.loads(p.read_text())
    return max((s.get("VmHWM", 0.0) for s in d.get("samples", [])), default=float("nan"))


def judge_bench(a: dict, b: dict, jev_hwm_b: float | None) -> dict:
    hwm_b = max(b["mem_after_all"]["VmHWM"], jev_hwm_b or 0.0)
    rss = {"status": "PASS" if hwm_b < RSS_MB else "FAIL", "vmhwm_b_mb": hwm_b, "limit_mb": RSS_MB}
    lat = {}
    ok = True
    for q in ("p50_ms", "p95_ms"):
        va, vb = a["latency_all"][q], b["latency_all"][q]
        allow = max(0.10 * va, 50)
        lat[q] = {"a": va, "b": vb, "allowed_increase_ms": allow}
        ok &= vb <= va + allow
    return {"rss": rss, "latency": {"status": "PASS" if ok else "FAIL", **lat}}


def verdict(criteria: dict) -> str:
    st = [c["status"] for c in criteria.values()]
    return "FAIL" if "FAIL" in st else "PENDING" if "PENDING" in st else "PASS"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--target", required=True, help="comma-separated Gate 1 slice(s) the candidate targets")
    ap.add_argument("--gate1", default="data/gate1")
    ap.add_argument("--a-gate1", required=True, help="baseline predictions; comma-separated seed runs of the "
                                                     "baseline recipe = compare against their mean")
    ap.add_argument("--b-gate1", required=True)
    ap.add_argument("--a-jev", help="baseline JevBench run(s), comma-separated like --a-gate1")
    ap.add_argument("--b-jev")
    ap.add_argument("--a-bench")
    ap.add_argument("--b-bench")
    ap.add_argument("--noise-floor")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out")
    a = ap.parse_args()
    floor = json.loads(Path(a.noise_floor).read_text()) if a.noise_floor else {}
    items = gate1_items(Path(a.gate1))
    pas, pb = [load_preds(p) for p in a.a_gate1.split(",")], load_preds(a.b_gate1)
    floor_source = a.noise_floor or "default 1 pt"
    if len(pas) >= 2:  # measured on the baseline recipe's own seeds (engineer decision 2026-10-15)
        floor = {s: max(DEFAULT_FLOOR, f) for s, f in G.seed_floor(items, pas).items()}
        floor_source = f"seed spread of {len(pas)} baseline runs: max(0.01, sd x sqrt(1 + 1/S))"
    boot = G.seed_bootstrap(items, pas, pb, n=a.n_boot)
    crit = judge_gate1(boot, a.target.split(","), floor)
    jev_hwm = None
    if a.a_jev and a.b_jev:
        a_jev = [Path(p) for p in a.a_jev.split(",")]
        crit["G2_jevbench"] = judge_jev(a_jev if len(a_jev) > 1 else a_jev[0], Path(a.b_jev))
        jev_hwm = crit["G2_jevbench"].get("vmhwm_max_mb_run")
    else:
        crit["G2_jevbench"] = {"status": "PENDING"}
    if a.a_bench and a.b_bench:
        crit.update(judge_bench(json.loads(Path(a.a_bench).read_text()), json.loads(Path(a.b_bench).read_text()),
                                jev_hwm))
    else:
        crit["rss"] = crit["latency"] = {"status": "PENDING"}
    res = {"id": a.id, "verdict": verdict(crit), "targets": a.target.split(","), "noise_floor": floor or "default 1 pt",
           "baseline": {"seeds": len(pas), "floor_source": floor_source},
           "criteria": crit, "gate1_summary_b": G.summarize(items, pb)}
    out = Path(a.out or f"doc/runs/ratchet_{a.id}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"id": a.id, "verdict": res["verdict"],
                      **{k: v["status"] for k, v in crit.items()}}))
    sys.exit({"PASS": 0, "FAIL": 1, "PENDING": 2}[res["verdict"]])


if __name__ == "__main__":
    main()
