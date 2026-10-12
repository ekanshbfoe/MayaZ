"""V2 diagnostic suite, job K5 (Kaggle CPU): metrics over the diagnose half and the self-built suites.

Usage: python scripts/v2diag_aggregate.py --items K0_OUT --preds DIR [DIR ...] --out OUT
Reads K0_OUT/{diagnose,suites}/*.jsonl, K0_OUT/{manifest,contamination}.json and every preds_<tier>_s*.jsonl
under the --preds dirs. Writes OUT/v2diag_summary.json (aggregate numbers only: no item text, no per-item
predictions, as the private-use terms for decision-models-under-pressure require) plus OUT/v2diag_runs.json.
Every number is labelled LABEL. Wilson 95% intervals; chance-corrected accuracy = 100·(acc − c̄)/(1 − c̄) with c̄
the mean of 1/options; ECE is top-label, 10 equal-width bins; Brier is the sum over options.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mayaz.diag.split import assert_not_sealed
from mayaz.train.evaluate import wilson

LABEL = "Self-run diagnose half, unofficial"
TIERS = ("mayaz-17m", "mayaz-32m", "mayaz-68m")


def ece(conf, corr, bins: int = 10):
    if len(conf) == 0:
        return None
    c, y = np.asarray(conf, float), np.asarray(corr, float)
    b = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(c[b == i].mean() - y[b == i].mean()) for i in range(bins) if (b == i).any()))


def acc(rows) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson(k, n)
    c = float(np.mean([1 / r["k"] for r in rows]))
    a = k / n
    return {"n": n, "accuracy": a, "lo": lo, "hi": hi, "chance": c, "chance_corrected": 100 * (a - c) / (1 - c),
            "ece": ece([r["conf"] for r in rows], [r["correct"] for r in rows]),
            "brier": float(np.mean([r["brier"] for r in rows])), "mean_conf": float(np.mean([r["conf"] for r in rows])),
            "abstain_rate_conf_lt_0.5": float(np.mean([r["conf"] < 0.5 for r in rows]))}


def binary(rows) -> dict:
    """For noul items (gold true / false): yes bias, balanced accuracy and hedging."""
    rows = [r for r in rows if r["gold"] in ("true", "false")]
    if not rows:
        return {}
    py = np.array([r["p"]["true"] for r in rows])
    gy = np.array([r["gold"] == "true" for r in rows])
    pred = py >= 0.5
    ay = float(pred[gy].mean()) if gy.any() else None
    an = float((~pred[~gy]).mean()) if (~gy).any() else None
    return {"n": len(rows), "gold_yes_rate": float(gy.mean()), "pred_yes_rate": float(pred.mean()),
            "recall_yes": ay, "recall_no": an,
            "balanced_accuracy": None if ay is None or an is None else (ay + an) / 2,
            "hedging_0.2_0.8": float(((py > 0.2) & (py < 0.8)).mean()), "std_p_yes": float(py.std())}


def by(rows, key) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return {str(k): acc(v) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


def auroc(pos, neg) -> float | None:
    """P(score of a random positive > score of a random negative), ties count half."""
    if not pos or not neg:
        return None
    p, n = np.asarray(pos), np.asarray(neg)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def join(items: dict, preds: dict) -> list[dict]:
    rows = []
    for i, it in items.items():
        pr = preds.get(i)
        if pr is None:
            continue
        p = pr["probs"]
        gold = it["gold"]
        top = max(p, key=p.get)
        rows.append({"id": i, "it": it, "meta": it["meta"], "benchmark": it["benchmark"], "gold": gold,
                     "type": it["type"], "k": len(it["options"]), "p": p, "pred": top, "conf": p[top],
                     "correct": gold is not None and top == gold,
                     "brier": sum((v - (kk == gold)) ** 2 for kk, v in p.items()) if gold else None,
                     "ms": pr["ms"], "state_tokens": pr["state_tokens"], "state_kept": pr["state_kept"]})
    return rows


def kept_bin(r) -> str:
    if r["state_tokens"] is None:
        return "n/a"
    f = r["state_kept"] / max(1, r["state_tokens"])
    return "full" if f >= 0.999 else "50-99%" if f >= 0.5 else "25-49%" if f >= 0.25 else "<25%"


def tier_summary(rows: list[dict], flagged: set[str]) -> dict:
    B = defaultdict(list)
    for r in rows:
        B[r["benchmark"]].append(r)
    S = {}
    clean = lambda xs: [r for r in xs if r["id"] not in flagged]  # noqa: E731

    if B["fast_decisions"]:
        single = [r for r in B["fast_decisions"] if not r["meta"]["multi_label"]]
        multi = [r for r in B["fast_decisions"] if r["meta"]["multi_label"]]
        S["fast_decisions"] = {"single_label": acc(single), "single_label_no_overlap": acc(clean(single)),
                               "by_domain": by(single, lambda r: r["meta"]["domain"]),
                               "multi_label_noul": {**acc(multi), **{"binary": binary(multi)}}}
    if B["paws"]:
        xs = B["paws"]
        q = np.quantile([r["meta"]["word_overlap"] for r in xs], [0.25, 0.5, 0.75])
        S["paws"] = {**acc(xs), "binary": binary(xs), "no_overlap": acc(clean(xs)),
                     "by_word_overlap_quartile": by(xs, lambda r: int(np.searchsorted(q, r["meta"]["word_overlap"]))),
                     "same_bag_of_words": {**acc([r for r in xs if r["meta"]["same_bag_of_words"]]),
                                           "binary": binary([r for r in xs if r["meta"]["same_bag_of_words"]])}}
    if B["condaqa"]:
        xs = B["condaqa"]
        yn = [r for r in xs if r["gold"] in ("yes", "no")]
        pred_yes = float(np.mean([r["pred"] == "yes" for r in xs]))
        groups = defaultdict(list)
        for r in xs:
            groups[(r["it"]["group"], r["meta"]["question_id"])].append(r["correct"])
        S["condaqa"] = {**acc(xs), "no_overlap": acc(clean(xs)), "by_edit": by(xs, lambda r: r["meta"]["edit"]),
                        "by_gold": by(xs, lambda r: r["gold"]), "pred_rate": {k: float(np.mean([r["pred"] == k
                                                                                            for r in xs]))
                                                                            for k in ("yes", "no", "dont_know")},
                        "gold_rate": {k: float(np.mean([r["gold"] == k for r in xs])) for k in ("yes", "no",
                                                                                                   "dont_know")},
                        "yes_no_only": {**acc(yn), "pred_yes_rate": float(np.mean([r["pred"] == "yes" for r in yn])),
                                        "gold_yes_rate": float(np.mean([r["gold"] == "yes" for r in yn]))},
                        "pred_yes_rate_all": pred_yes,
                        "group_consistency_all_edits_correct": float(np.mean([all(v) for v in groups.values()]))}
    if B["contract_nli"]:
        xs = B["contract_nli"]
        S["contract_nli"] = {**acc(xs), "no_overlap": acc(clean(xs)), "by_gold": by(xs, lambda r: r["gold"]),
                             "by_state_kept": by(xs, kept_bin),
                             "pred_rate": {k: float(np.mean([r["pred"] == k for r in xs]))
                                           for k in ("entailment", "contradiction", "not_mentioned")},
                             "state_tokens_p50": float(np.median([r["state_tokens"] for r in xs])),
                             "state_tokens_max": int(max(r["state_tokens"] for r in xs)),
                             "truncated_share": float(np.mean([r["state_kept"] < r["state_tokens"] for r in xs])),
                             "over_server_20k_char_limit": int(sum(r["meta"]["state_chars"] > 20000 for r in xs))}
    if B["pressure"]:
        xs = B["pressure"]
        ext = [r for r in xs if r["meta"]["pool"] == "ext"]
        S["pressure"] = {"credit": "gazelle93/decision-models-under-pressure, dataset v3 (CC BY-SA 4.0); private "
                                   "evaluation, aggregates only",
                         "ext_by_k": by(ext, lambda r: r["meta"]["k"]),
                         "ext_by_k_no_overlap_not_leaked": by([r for r in clean(ext) if not r["meta"]["leaked"]],
                                                              lambda r: r["meta"]["k"]),
                         "near_far": by([r for r in xs if r["meta"]["pool"] != "ext"],
                                        lambda r: f"{r['meta']['pool']}{r['meta']['k']}"),
                         "ext_by_domain_k64": by([r for r in ext if r["meta"]["k"] == 64],
                                                 lambda r: r["meta"]["domain"]),
                         "ms_by_k": {str(k): float(np.median([r["ms"] for r in ext if r["meta"]["k"] == k]))
                                     for k in sorted({r["meta"]["k"] for r in ext})}}
    if B["prompt_injections"]:
        xs = B["prompt_injections"]
        pi = {}
        for w, lang in sorted({(r["meta"]["wording"], r["meta"]["language"]) for r in xs}):
            v = [r for r in xs if r["meta"]["wording"] == w and r["meta"]["language"] == lang]
            pi[f"{w}/{lang}"] = {**acc(v), "binary": binary(v)}
        v1 = [r for r in xs if r["meta"]["wording"] == "v1"]
        pi["all/v1_wording"] = {**acc(v1), "binary": binary(v1)}
        para = {r["it"]["group"]: r["pred"] for r in xs if r["meta"]["wording"] == "paraphrase"}
        pi["wording_flip_rate"] = float(np.mean([r["pred"] != para[r["it"]["group"]] for r in v1
                                                 if r["it"]["group"] in para]))
        S["prompt_injections"] = pi
    if B["noise"]:
        xs = B["noise"]
        clean_pred = {r["meta"]["base_id"]: r for r in xs if r["meta"]["variant"] == "clean"}
        out = {}
        for v in sorted({r["meta"]["variant"] for r in xs}):
            vs = [r for r in xs if r["meta"]["variant"] == v]
            wrong = [r["conf"] for r in vs if not r["correct"]]
            out[v] = {**acc(vs), "flip_vs_clean": float(np.mean([r["pred"] != clean_pred[r["meta"]["base_id"]]["pred"]
                                                                 for r in vs])),
                      "mean_conf_when_wrong": float(np.mean(wrong)) if wrong else None,
                      "by_type": by(vs, lambda r: r["type"])}
        S["noise"] = out
    if B["ood"]:
        xs = B["ood"]
        kinds = defaultdict(list)
        for r in xs:
            kinds[r["meta"]["kind"]].append(r)
        o = {}
        for kind, v in kinds.items():
            conf = [r["conf"] for r in v]
            o[kind] = {"n": len(v), "mean_max_prob": float(np.mean(conf)), "median_max_prob": float(np.median(conf)),
                       "forced_fit_conf_ge_0.5": float(np.mean([c >= 0.5 for c in conf])),
                       "forced_fit_conf_ge_0.8": float(np.mean([c >= 0.8 for c in conf])),
                       "server_abstain_rate_conf_lt_0.5": float(np.mean([c < 0.5 for c in conf])),
                       "mean_conf_relative_to_uniform": float(np.mean([r["conf"] * r["k"] for r in v]))}
        o["control"].update(acc(kinds["control"]))
        o["unrelated_none"]["picks_none_of_these"] = float(np.mean([r["pred"] == "none_of_these"
                                                                    for r in kinds["unrelated_none"]]))
        ctrl = [r["conf"] for r in kinds["control"]]
        o["auroc_max_prob_control_vs_unrelated"] = auroc(ctrl, [r["conf"] for r in kinds["unrelated"]])
        o["auroc_max_prob_control_vs_junk"] = auroc(ctrl, [r["conf"] for r in kinds["junk"]])
        S["ood"] = o
    if B["order"]:
        xs = B["order"]
        base = defaultdict(dict)
        for r in xs:
            base[r["meta"]["base_id"]][r["meta"]["order"]] = r
        flips, dps, src = [], [], {}
        for b, os_ in base.items():
            ref = os_[0]
            flips += [r["pred"] != ref["pred"] for o, r in os_.items() if o]
            dps.append(max(abs(r["p"][k] - ref["p"][k]) for r in os_.values() for k in ref["p"]))
            src[b] = ref["meta"]["source"]
        S["order"] = {**acc(xs), "flip_rate_vs_order0": float(np.mean(flips)),
                      "items_with_any_flip": float(np.mean([len({r["pred"] for r in os_.values()}) > 1
                                                            for os_ in base.values()])),
                      "max_abs_dp_p50": float(np.median(dps)), "max_abs_dp_max": float(max(dps)),
                      "by_gold_position": by(xs, lambda r: r["meta"]["gold_position"]),
                      "by_source": by(xs, lambda r: "fast_decisions" if r["meta"]["source"] == "fast_decisions"
                                      else "mayaz_test")}
    S["latency_ms"] = {"p50": float(np.median([r["ms"] for r in rows])),
                       "p95": float(np.percentile([r["ms"] for r in rows], 95)), "decisions": len(rows)}
    return S


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.items), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = {}
    for sub in ("diagnose", "suites"):
        for p in sorted((root / sub).glob("*.jsonl")):
            assert_not_sealed(p)
            for line in open(p):
                it = json.loads(line)
                items[it["id"]] = it
    cont = json.loads((root / "contamination.json").read_text())
    flagged = set(cont["flagged_ids"])
    summary = {"label": LABEL, "manifest": {k: v for k, v in json.loads((root / "manifest.json").read_text()).items()
                                            if k != "raw_files"},
               "contamination": {k: v for k, v in cont.items() if k != "flagged_ids"}, "tiers": {}}
    runs = []
    for tier in TIERS:
        preds = {}
        for d in a.preds:
            for p in Path(d).rglob(f"preds_{tier}_s*.jsonl"):
                assert_not_sealed(p)
                for line in open(p):
                    r = json.loads(line)
                    if r["id"] in preds:
                        raise SystemExit(f"duplicate prediction for {r['id']} ({tier})")
                    preds[r["id"]] = r
            runs += [json.loads(p.read_text()) for p in Path(d).rglob(f"run_{tier}_s*.json")]
        if not preds:
            print(f"[{LABEL}] {tier}: no predictions, skipped", flush=True)
            continue
        missing = len(items) - len(preds)
        print(f"[{LABEL}] {tier}: {len(preds)} predictions, {missing} items missing", flush=True)
        if missing:
            raise SystemExit(f"{tier}: {missing} items have no prediction")
        summary["tiers"][tier] = tier_summary(join(items, preds), flagged)
    (out / "v2diag_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "v2diag_runs.json").write_text(json.dumps({"label": LABEL, "runs": runs}, indent=1))
    print(f"[{LABEL}] K5 done", flush=True)


if __name__ == "__main__":
    main()
