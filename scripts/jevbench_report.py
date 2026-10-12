"""Testing phase 1: analyse the self-run JevBench public results of the three MayaZ tiers (unofficial).

Usage: python scripts/jevbench_report.py [--jevbench DIR] [--runs runs/jevbench] [--data data/mayaz_v1] [--out doc/runs]
Reads <runs>/<tier>-{C,G,A}/{results.jsonl,memory.json} (scripts/jevbench_run.py; C = CPU, the headline accuracy;
G = GPU; A = Render-free cgroup), the public task files,
Laya's published per-item public results and the board's reference rows (both from the pinned JevBench checkout).
Writes doc/runs/jevbench_public_<tier>.json (aggregates only, no item text) and prints the tables used in
doc/EVAL_JEVBENCH_PUBLIC.md. Every output carries LABEL. The chance-corrected scores are OUR recomputation of the
published formulas on public items only; the judge tier and the sealed items are not public, so the official
JevBench score cannot be reproduced.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from app.systemone import Question  # noqa: E402

from mayaz.gen.filter import _grams  # noqa: E402
from mayaz.model.render import TextEncoder, render_item  # noqa: E402
from mayaz.text import option_text, state_text  # noqa: E402
from mayaz.train.evaluate import wilson  # noqa: E402

LABEL = "Self-run on JevBench public items, unofficial"
TIERS = ("mayaz-17m", "mayaz-32m", "mayaz-68m")
FILES = ("original", "easy", "hard")
V13_WEIGHTS = {"easy": 0.14, "original": 0.28, "hard": 0.30}  # v1.3 tier weights; judge (0.28) is not public
REF_KEYS = {"jev-1.13.0": "Jev 1.13.0", "jevone": "JevOne", "kev-4b": "kev 4B", "laya": "Laya 421M",
            "von-395m": "Von 395M"}


def load_tasks(jb: Path) -> dict[str, dict]:
    out = {}
    for f in FILES:
        for line in open(jb / "datasets" / "public" / f"{f}.jsonl"):
            t = json.loads(line)
            out[t["id"]] = {**t, "file": f, "type": t["question"]["type"], "k": len(t["labels"])}
    return out


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> float | None:
    if not conf:
        return None
    c, y = np.array(conf), np.array(correct, float)
    b = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(c[b == i].mean() - y[b == i].mean()) for i in range(bins) if (b == i).any()))


def acc_ci(correct: list[bool]) -> dict:
    n, k = len(correct), int(sum(correct))
    lo, hi = wilson(k, n)
    return {"n": n, "accuracy": k / n if n else None, "lo": lo, "hi": hi}


def gold_label(t: dict) -> str:
    return str(t["expected"])  # score golds are stored as ints, probabilities are keyed "0", "1", ...


def record_probs(r: dict, t: dict) -> dict[str, float]:
    p = r["probs"]
    if t["type"] == "noul":
        return {"yes": p["yes"], "no": p["no"]}
    return {k: float(p[k]) for k in t["labels"]}


def chance(t: dict) -> float:
    return 1.0 / t["k"]


def cc(acc: float, c: float) -> float:
    return 100.0 * (acc - c) / (1.0 - c)


def analyse(results: list[dict], tasks: dict[str, dict]) -> dict:
    rows = []
    for r in results:
        t = tasks[r["task_id"]]
        p = record_probs(r, t) if r.get("ok") else None
        g = gold_label(t)
        top = max(p, key=p.get) if p else None
        rows.append({"id": t["id"], "file": t["file"], "family": t["family"], "type": t["type"], "k": t["k"],
                     "gold": g, "p": p, "pred": r.get("predicted"), "correct": bool(r.get("correct")),
                     "conf": p[top] if p else None, "p_gold": p[g] if p else None, "valid": bool(r.get("valid")),
                     "strict": bool(r.get("strict_valid")), "renorm": bool(r.get("renormalized")),
                     "lat": r.get("latency_s"), "server_ms": (r.get("runtime") or {}).get("server_ms"),
                     "group": t.get("group"), "tokens": (r.get("usage") or {}).get("input_tokens")})
    out = {"label": LABEL, "n": len(rows), "schema_validity": np.mean([x["valid"] for x in rows]),
           "strict_validity": np.mean([x["strict"] for x in rows]), "renormalized": sum(x["renorm"] for x in rows)}
    out["overall"] = acc_ci([x["correct"] for x in rows])
    out["by_file"] = {f: acc_ci([x["correct"] for x in rows if x["file"] == f]) for f in FILES}
    out["by_type"] = {t: acc_ci([x["correct"] for x in rows if x["type"] == t]) for t in ("choice", "noul", "score")}
    fam = defaultdict(list)
    for x in rows:
        fam[f"{x['file']}/{x['family']}"].append(x["correct"])
    out["by_family"] = {k: acc_ci(v) for k, v in sorted(fam.items())}
    out["macro_family_accuracy"] = float(np.mean([v["accuracy"] for v in out["by_family"].values()]))

    # v1.3 chance-corrected Intelligence per public tier (our recomputation), weights renormalised over 3 tiers
    v13 = {}
    for f in FILES:
        xs = [x for x in rows if x["file"] == f]
        a, c = np.mean([x["correct"] for x in xs]), np.mean([1 / x["k"] for x in xs])
        v13[f] = max(0.0, min(100.0, cc(a, c)))
    w = sum(V13_WEIGHTS.values())
    out["cc_v13"] = {"by_tier": v13, "weighted_public": sum(V13_WEIGHTS[f] * v13[f] for f in FILES) / w}

    # v1.5 per type (our recomputation): noul with the 0.2 / 0.8 abstention band, choice, score via nMAE
    nl = [x for x in rows if x["type"] == "noul"]
    band_ok = [((x["p"]["yes"] >= 0.8 and x["gold"] == "yes") or (x["p"]["yes"] <= 0.2 and x["gold"] == "no"))
               for x in nl]
    ch = [x for x in rows if x["type"] == "choice"]
    sc = [x for x in rows if x["type"] == "score"]

    def nmae(x: dict) -> float:
        g, n = int(x["gold"]), x["k"]
        return abs(int(max(x["p"], key=x["p"].get)) - g) / (n - 1)

    def nmae_chance(x: dict) -> float:
        g, n = int(x["gold"]), x["k"]
        return float(np.mean([abs(u - g) for u in range(n)])) / (n - 1)

    v15 = {"noul_band_accuracy": float(np.mean(band_ok)), "noul": cc(float(np.mean(band_ok)), 0.5),
           "choice": cc(float(np.mean([x["correct"] for x in ch])), float(np.mean([1 / x["k"] for x in ch]))),
           "score": 100 * (1 - np.mean([nmae(x) for x in sc]) / np.mean([nmae_chance(x) for x in sc]))}
    v15["equal_types"] = float(np.mean([v15["noul"], v15["choice"], v15["score"]]))
    out["cc_v15"] = v15

    # calibration across option sizes
    cal = {}
    for k in sorted({x["k"] for x in rows}):
        xs = [x for x in rows if x["k"] == k and x["p"]]
        cal[str(k)] = {"n": len(xs), "accuracy": float(np.mean([x["correct"] for x in xs])),
                       "mean_conf": float(np.mean([x["conf"] for x in xs])),
                       "ece": ece([x["conf"] for x in xs], [x["correct"] for x in xs]),
                       "brier": float(np.mean([sum((v - (lab == x["gold"])) ** 2 for lab, v in x["p"].items())
                                               for x in xs])), "indicative_only": len(xs) < 20}
    out["calibration_by_k"] = cal
    allx = [x for x in rows if x["p"]]
    out["calibration"] = {"ece": ece([x["conf"] for x in allx], [x["correct"] for x in allx]),
                          "brier": float(np.mean([sum((v - (lab == x["gold"])) ** 2 for lab, v in x["p"].items())
                                                  for x in allx])),
                          "mean_conf": float(np.mean([x["conf"] for x in allx])),
                          "exact_zero_gold": sum(x["p_gold"] == 0.0 for x in allx),
                          "p_gold_below_1e-3": sum(x["p_gold"] < 1e-3 for x in allx)}
    for f in FILES:
        xs = [x for x in allx if x["file"] == f]
        out["calibration"][f"ece_{f}"] = ece([x["conf"] for x in xs], [x["correct"] for x in xs])
    if sc:
        out["score"] = {"n": len(sc), "mae_argmax": float(np.mean([abs(int(max(x["p"], key=x["p"].get)) -
                                                                         int(x["gold"])) for x in sc])),
                        "mae_expected": float(np.mean([abs(sum(int(k) * v for k, v in x["p"].items()) -
                                                           int(x["gold"])) for x in sc]))}

    # noul audit (encoder-collapse check)
    py = np.array([x["p"]["yes"] for x in nl])
    gy = np.array([x["gold"] == "yes" for x in nl])
    pred_yes = py >= 0.5
    acc_yes, acc_no = float((pred_yes[gy]).mean()), float((~pred_yes[~gy]).mean())
    bal = (acc_yes + acc_no) / 2
    side = max(pred_yes.mean(), 1 - pred_yes.mean())
    out["noul"] = {"n": len(nl), "gold_yes": int(gy.sum()), "gold_no": int((~gy).sum()),
                   "accuracy": float((pred_yes == gy).mean()), "acc_on_yes_gold": acc_yes, "acc_on_no_gold": acc_no,
                   "balanced_accuracy": bal, "pred_yes_rate": float(pred_yes.mean()),
                   "in_abstention_band_0.2_0.8": float(((py > 0.2) & (py < 0.8)).mean()),
                   "mean_abs_p_minus_half": float(np.abs(py - 0.5).mean()), "std_p_yes": float(py.std()),
                   "histogram_p_yes": np.histogram(py, bins=10, range=(0, 1))[0].tolist(),
                   "ece": ece([max(p, 1 - p) for p in py], list(pred_yes == gy)),
                   "brier": float(np.mean((py - gy) ** 2) * 2),
                   "by_file": {f: acc_ci([x["correct"] for x in nl if x["file"] == f]) for f in FILES},
                   "flags": {"constant_side_gt_90pct": bool(side > 0.9), "near_chance_balanced_lt_0.6": bool(bal < 0.6),
                             "degenerate_std_lt_0.05": bool(py.std() < 0.05)}}
    out["noul"]["collapsed"] = any(out["noul"]["flags"].values())

    # paraphrase agreement on `original` (all items of a group give the same answer)
    groups = defaultdict(list)
    for x in rows:
        if x["file"] == "original" and x["group"]:
            groups[x["group"]].append(x["pred"])
    out["paraphrase_agreement"] = float(np.mean([len(set(v)) == 1 for v in groups.values()])) if groups else None

    # latency (harness wall clock and server time), per option count
    def pct(v: list[float]) -> dict:
        v = [x for x in v if x is not None]
        return {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "max": float(max(v))}

    out["latency_s"] = pct([x["lat"] for x in rows])
    out["server_ms"] = pct([x["server_ms"] for x in rows])
    ks = sorted({x["k"] for x in rows})
    out["latency_by_k_s"] = {str(k): pct([x["lat"] for x in rows if x["k"] == k]) for k in ks}
    out["input_tokens"] = pct([x["tokens"] for x in rows])
    worst = sorted((x for x in rows if not x["correct"] and x["p"]), key=lambda x: -x["conf"])[:20]
    out["worst_misses"] = [{k: x[k] for k in ("id", "type", "k", "gold", "pred")} | {"conf": round(x["conf"], 3)}
                           for x in worst]
    out["ep"] = sorted({(r.get("runtime") or {}).get("ep") for r in results} - {None})
    out["_rows"] = rows
    return out


def truncation(tasks: dict[str, dict]) -> dict:
    """How much of each state our renderer keeps (it keeps the head of the state, up to the position budget)."""
    tok, kept = TextEncoder(), []
    for t in tasks.values():
        q = Question(type=t["type"], instructions=t["question"]["instructions"], criteria=t["question"].get("criteria"))
        item = {"type": t["type"], "state": t["state"], "question": q.instructions,
                "options": [{"key": k, "text": option_text(t["type"], k, d)} for k, d in q.options()]}
        full = len(tok.ids(state_text(t["state"])))
        r = render_item(item, tok)
        kept.append({"id": t["id"], "file": t["file"], "state_tokens": full, "kept": r.state_len})
    cut = [x for x in kept if x["kept"] < x["state_tokens"]]
    return {"n_truncated": len(cut), "by_file": dict(Counter(x["file"] for x in cut)),
            "state_tokens": {"p50": float(np.median([x["state_tokens"] for x in kept])),
                             "max": max(x["state_tokens"] for x in kept)},
            "ids": {x["id"] for x in cut}, "kept_fraction_when_cut": float(np.mean([x["kept"] / x["state_tokens"]
                                                                                     for x in cut])) if cut else None}


def contamination(tasks: dict[str, dict], data: Path) -> dict:
    """Word-5-gram overlap of each public item (state + instructions) with every MayaZ training/eval text."""
    items = {i: _grams(state_text(t["state"]) + " " + t["question"]["instructions"]) for i, t in tasks.items()}
    index = defaultdict(set)
    for i, g in items.items():
        for x in g:
            index[x].add(i)
    best_j, best_c = defaultdict(float), defaultdict(float)
    paths = [*data.glob("*.jsonl"), *(data / "eval").glob("*.jsonl")]
    if not paths:
        raise SystemExit(f"no MayaZ data under {data}")
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            g = _grams(state_text(r["state"]) + " " + r.get("question", ""))
            hits = Counter(i for x in g for i in index.get(x, ()))
            for i, c in hits.items():
                best_j[i] = max(best_j[i], c / len(g | items[i]))
                best_c[i] = max(best_c[i], c / len(items[i]))
    flagged = sorted(i for i in tasks if best_j[i] >= 0.3 or best_c[i] >= 0.5)
    return {"corpus_files": len(paths), "flagged": flagged, "n_flagged": len(flagged),
            "max_jaccard": max(best_j.values(), default=0.0), "max_containment": max(best_c.values(), default=0.0),
            "rule": "flag if word-5-gram Jaccard >= 0.3 or >= 50% of the item's 5-grams appear in one MayaZ text"}


def laya_reference(jb: Path, tasks: dict[str, dict]) -> dict:
    """Laya's published per-item public results (correct / wrong only): totals and the noul split on the same ids."""
    pt = json.loads((jb / "results/v1.2/additions/laya-per-task.json").read_text())["public_tasks"]
    ok = {i: v[0] == "c" for i, v in pt.items()}
    nl = [i for i, t in tasks.items() if t["type"] == "noul"]
    gy = {i: str(tasks[i]["expected"]) == "yes" for i in nl}
    pred_yes = {i: gy[i] == ok[i] for i in nl}  # binary: a correct answer equals gold, a wrong one the other side
    ay = np.mean([pred_yes[i] for i in nl if gy[i]])
    an = np.mean([not pred_yes[i] for i in nl if not gy[i]])
    return {"overall": float(np.mean(list(ok.values()))),
            "by_type": {t: float(np.mean([ok[i] for i, x in tasks.items() if x["type"] == t]))
                        for t in ("choice", "noul", "score")},
            "by_file": {f: float(np.mean([ok[i] for i, x in tasks.items() if x["file"] == f])) for f in FILES},
            "noul": {"acc_on_yes_gold": float(ay), "acc_on_no_gold": float(an),
                     "balanced_accuracy": float((ay + an) / 2),
                     "pred_yes_rate": float(np.mean(list(pred_yes.values())))}, "_ok": ok}


def board(jb: Path) -> dict:
    d = json.loads((jb / "results/v1.4.2.2/jevbench-v1.4.2.2-results.json").read_text())
    out = {}
    for r in d["systems"]:
        if r["key"] in REF_KEYS:
            out[REF_KEYS[r["key"]]] = {"public_accuracy": r["public_accuracy"], "sealed_accuracy": r["sealed_accuracy"],
                                       "tiers": r["tiers"], "ece_hard": (r.get("calibration") or {}).get("ece_hard"),
                                       "p50_s_raw": (r.get("speed") or {}).get("p50_s_raw")}
    return out


def mcnemar_p(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided McNemar test on paired correctness."""
    from math import comb
    n01 = sum(x and not y for x, y in zip(a, b, strict=True))
    n10 = sum(y and not x for x, y in zip(a, b, strict=True))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jevbench", default="/home/red/jevbench-src")
    ap.add_argument("--runs", default="runs/jevbench")
    ap.add_argument("--data", default="data/mayaz_v1")
    ap.add_argument("--out", default="doc/runs")
    a = ap.parse_args()
    jb, runs = Path(a.jevbench), ROOT / a.runs
    sha = subprocess.run(["git", "-C", str(jb), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tasks = load_tasks(jb)
    print(f"[{LABEL}] {len(tasks)} public items, harness {sha}")
    res, rows_by_tier = {}, {}
    for tier in TIERS:
        per = {}
        for s in ("C", "G", "A"):
            d = runs / f"{tier}-{s}"
            if not (d / "results.jsonl").exists():
                continue
            an = analyse([json.loads(x) for x in open(d / "results.jsonl")], tasks)
            mem = json.loads((d / "memory.json").read_text())
            hwm = [x["VmHWM"] for x in mem["samples"]]
            rss = [x["VmRSS"] for x in mem["samples"]]
            an["memory"] = {"startup_s": mem["startup_s"], "run_wall_s": mem["run_wall_s"],
                            "peak_hwm_mb": max(hwm), "rss_first_mb": rss[0], "rss_last_mb": rss[-1],
                            "rss_max_mb": max(rss)}
            per[s] = an
        if not per:
            continue
        main_key = "C" if "C" in per else next(iter(per))
        main_run = per[main_key]
        agree = {}
        for s in per:
            if s != main_key:
                pairs = list(zip(main_run["_rows"], per[s]["_rows"], strict=True))
                agree[s] = {"same_prediction": float(np.mean([x["pred"] == y["pred"] for x, y in pairs])),
                            "max_abs_dp": float(max(abs(x["p"][k] - y["p"][k]) for x, y in pairs if x["p"] and y["p"]
                                                    for k in x["p"]))}
        rows_by_tier[tier] = main_run["_rows"]
        res[tier] = {"label": LABEL, "harness_sha": sha,
                     **{k: v for k, v in main_run.items() if k not in ("_rows", "latency_s", "server_ms",
                                                                        "latency_by_k_s", "memory")},
                     "settings": {s: {k: per[s][k] for k in ("latency_s", "server_ms", "latency_by_k_s", "memory")}
                                  for s in per},
                     "main_setting": main_key, "agreement_with_main": agree,
                     "execution_provider": {s: per[s]["ep"] for s in per}}
    trunc = truncation(tasks)
    cont = contamination(tasks, ROOT / a.data)
    laya = laya_reference(jb, tasks)
    paired = {}
    for tier, rows in rows_by_tier.items():
        ok = {x["id"]: x["correct"] for x in rows}
        ids = sorted(ok)
        nl = [i for i in ids if tasks[i]["type"] == "noul"]
        paired[tier] = {"vs_laya_all": {"mayaz": float(np.mean([ok[i] for i in ids])),
                                        "laya": float(np.mean([laya["_ok"][i] for i in ids])),
                                        "mcnemar_p": mcnemar_p([ok[i] for i in ids], [laya["_ok"][i] for i in ids])},
                        "vs_laya_noul": {"mayaz": float(np.mean([ok[i] for i in nl])),
                                         "laya": float(np.mean([laya["_ok"][i] for i in nl])),
                                         "mcnemar_p": mcnemar_p([ok[i] for i in nl], [laya["_ok"][i] for i in nl])}}
        clean = [i for i in ids if i not in set(cont["flagged"])]
        res[tier]["accuracy_excluding_flagged_overlap"] = float(np.mean([ok[i] for i in clean])) if clean else None
        res[tier]["truncated_items_accuracy"] = acc_ci([ok[i] for i in ids if i in trunc["ids"]])
        res[tier]["untruncated_items_accuracy"] = acc_ci([ok[i] for i in ids if i not in trunc["ids"]])
    shared = {"label": LABEL, "harness_sha": sha, "truncation": {k: v for k, v in trunc.items() if k != "ids"},
              "contamination": cont, "laya_public_per_item": {k: v for k, v in laya.items() if k != "_ok"},
              "paired_vs_laya": paired, "board_v1.4.2.2": board(jb)}
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for tier, r in res.items():
        (out / f"jevbench_public_{tier.split('-')[1]}.json").write_text(json.dumps(r, indent=1, default=float))
    (out / "jevbench_public_shared.json").write_text(json.dumps(shared, indent=1, default=float))
    for tier, r in res.items():
        o = r["overall"]
        print(f"[{LABEL}] {tier}: acc {o['accuracy']:.3f} [{o['lo']:.3f}, {o['hi']:.3f}]"
              f" | cc_v13 {r['cc_v13']['weighted_public']:.1f} | cc_v15 {r['cc_v15']['equal_types']:.1f}"
              f" | noul bal {r['noul']['balanced_accuracy']:.3f} collapsed={r['noul']['collapsed']}"
              f" | ECE {r['calibration']['ece']:.3f}")
    print(f"[{LABEL}] truncated states: {trunc['n_truncated']} {trunc['by_file']}; "
          f"overlap flagged: {cont['n_flagged']}")


if __name__ == "__main__":
    main()
