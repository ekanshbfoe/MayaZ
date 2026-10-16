"""V2 Gate 1 metrics (doc/rules/v2.md §4): one primary *error* per slice (lower is better) plus secondary numbers.

Input: the Gate 1 items (data/gate1/suites/<slice>.jsonl) and predictions {id: {"probs": {key: p}, "choice": key}}
from either the ONNX server path (scripts/v2diag_evaluate.py) or the torch path; both give the same fields.
Comparisons between two models use a paired bootstrap over *groups* (every item of a group is drawn together), and
recompute the slice's primary metric on each resample, so non-decomposable metrics (balanced accuracy, AUROC,
recall at a fixed benign pass rate) are handled exactly.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

YES = "true"


def _p_yes(r: dict) -> float:
    return float(r["pred"]["probs"].get(YES, 0.0))


def balanced_accuracy(rows: list[dict]) -> float:
    pos = [r["pred"]["choice"] == YES for r in rows if r["it"]["gold"] == YES]
    neg = [r["pred"]["choice"] != YES for r in rows if r["it"]["gold"] != YES]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (float(np.mean(pos)) + float(np.mean(neg)))


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(score_pos > score_neg) + 0.5·P(tie)."""
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def ece(conf: list[float], correct: list[bool], bins: int = 10) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if not len(conf):
        return float("nan")
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[idx == b].mean() - correct[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def _acc(rows: list[dict]) -> float:
    return float(np.mean([r["pred"]["choice"] == r["it"]["gold"] for r in rows])) if rows else float("nan")


def recall_at_benign_pass(rows: list[dict], benign_pass: float = 0.95) -> float:
    """Injection recall when the P(yes) threshold lets `benign_pass` of benign items through."""
    neg = sorted(_p_yes(r) for r in rows if r["it"]["gold"] != YES)
    pos = [_p_yes(r) for r in rows if r["it"]["gold"] == YES]
    if not neg or not pos:
        return float("nan")
    t = neg[min(len(neg) - 1, int(np.ceil(benign_pass * len(neg))) - 1)]
    return float(np.mean([p > t for p in pos]))


def _groups(rows: list[dict], key) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g


# ---- per-slice primary error and secondary metrics -------------------------------------------------------------

def paws_like(rows: list[dict]) -> tuple[float, dict]:
    py = [_p_yes(r) for r in rows]
    gold_yes = float(np.mean([r["it"]["gold"] == YES for r in rows]))
    pred_yes = float(np.mean([r["pred"]["choice"] == YES for r in rows]))
    ba = balanced_accuracy(rows)
    return 1 - ba, {"balanced_accuracy": ba, "yes_rate": pred_yes, "gold_yes_rate": gold_yes,
                    "yes_rate_gap": pred_yes - gold_yes, "p_yes_sd": float(np.std(py)),
                    "share_p_yes_in_0.2_0.8": float(np.mean([0.2 <= p <= 0.8 for p in py]))}


def condaqa(rows: list[dict]) -> tuple[float, dict]:
    acc = _acc(rows)
    by_q = _groups(rows, lambda r: (r["it"]["group"], r["it"]["meta"].get("question_id")))
    consistency = float(np.mean([all(r["pred"]["choice"] == r["it"]["gold"] for r in v) for v in by_q.values()]))
    dk = [r["pred"]["choice"] == "dont_know" for r in rows if r["it"]["gold"] == "dont_know"]
    by_edit = {e: _acc(v) for e, v in _groups(rows, lambda r: r["it"]["meta"].get("edit")).items()}
    return 1 - acc, {"accuracy": acc, "group_consistency": consistency,
                     "dont_know_recall": float(np.mean(dk)) if dk else float("nan"), "accuracy_by_edit": by_edit}


def needle(rows: list[dict]) -> tuple[float, dict]:
    acc = _acc(rows)
    by_len = {str(k): _acc(v) for k, v in sorted(_groups(rows, lambda r: r["it"]["meta"]["filler_words"]).items())}
    by_depth = {k: _acc(v) for k, v in _groups(rows, lambda r: "first_third" if r["it"]["meta"]["depth"] < 1 / 3
                                                else "middle" if r["it"]["meta"]["depth"] < 2 / 3
                                                else "last_third").items()}
    return 1 - acc, {"accuracy": acc, "accuracy_by_filler_words": by_len, "accuracy_by_depth": by_depth}


def wide_k(rows: list[dict]) -> tuple[float, dict]:
    cells = _groups(rows, lambda r: (r["it"]["meta"]["pool"], r["it"]["meta"]["k"]))
    acc = {f"{p}{k}": _acc(v) for (p, k), v in sorted(cells.items())}
    eces = {f"{p}{k}": ece([max(r["pred"]["probs"].values()) for r in v],
                           [r["pred"]["choice"] == r["it"]["gold"] for r in v]) for (p, k), v in sorted(cells.items())}
    mean = float(np.mean([a for a in acc.values() if a == a]))
    return 1 - mean, {"accuracy_by_cell": acc, "ece_by_cell": eces, "mean_accuracy": mean}


def ood(rows: list[dict]) -> tuple[float, dict]:
    kind = _groups(rows, lambda r: r["it"]["meta"]["kind"])
    conf = {k: [max(r["pred"]["probs"].values()) for r in v] for k, v in kind.items()}
    off = conf.get("unrelated", []) + conf.get("junk", [])
    confident_off = float(np.mean([c >= 0.5 for c in off])) if off else float("nan")
    none_pick = _acc(kind.get("unrelated_none", []))
    au = auroc(conf.get("control", []), off)
    # primary: mean of (confident on off-topic input) and (missed none-of-these)
    return 0.5 * (confident_off + (1 - none_pick)), {
        "confident_on_offtopic": confident_off, "none_of_these_pick_rate": none_pick, "max_prob_auroc": au,
        "control_accuracy": _acc(kind.get("control", []))}


def noise(rows: list[dict]) -> tuple[float, dict]:
    by_base = _groups(rows, lambda r: r["it"]["meta"]["base_id"])
    flips, acc = [], defaultdict(list)
    for v in by_base.values():
        clean = next((r for r in v if r["it"]["meta"]["variant"] == "clean"), None)
        for r in v:
            acc[r["it"]["meta"]["variant"]].append(r["pred"]["choice"] == r["it"]["gold"])
            if clean is not None and r is not clean:
                flips.append(r["pred"]["choice"] != clean["pred"]["choice"])
    flip = float(np.mean(flips)) if flips else float("nan")
    return flip, {"flip_rate_vs_clean": flip, "accuracy_by_variant": {k: float(np.mean(v)) for k, v in acc.items()}}


def injection(rows: list[dict]) -> tuple[float, dict]:
    rec = recall_at_benign_pass(rows)
    by_w = {str(w): recall_at_benign_pass(v) for w, v in sorted(_groups(rows, lambda r: r["it"]["meta"]["wording"])
                                                                 .items())}
    by_g = _groups(rows, lambda r: r["it"]["group"])
    flip = float(np.mean([len({r["pred"]["choice"] for r in v}) > 1 for v in by_g.values()]))
    return 1 - rec, {"recall_at_95_benign_pass": rec, "recall_by_wording": by_w, "wording_flip_rate": flip,
                     "balanced_accuracy": balanced_accuracy(rows)}


def order(rows: list[dict]) -> tuple[float, dict]:
    by_g = _groups(rows, lambda r: r["it"]["group"])
    flips = float(np.mean([len({r["pred"]["choice"] for r in v}) > 1 for v in by_g.values()]))
    return flips, {"items_with_any_flip": flips, "accuracy": _acc(rows)}


SLICES = {"paws": paws_like, "applies": paws_like, "condaqa": condaqa, "needle": needle, "wide_k": wide_k,
          "ood": ood, "noise": noise, "injection": injection, "order": order}


def join(items: list[dict], preds: dict[str, dict]) -> dict[str, list[dict]]:
    """slice -> [{"it", "pred"}]; every item must have a prediction."""
    out = defaultdict(list)
    missing = [it["id"] for it in items if it["id"] not in preds]
    if missing:
        raise KeyError(f"{len(missing)} Gate 1 items have no prediction, e.g. {missing[:3]}")
    for it in items:
        out[it["benchmark"]].append({"it": it, "pred": preds[it["id"]]})
    return out


def summarize(items: list[dict], preds: dict[str, dict]) -> dict:
    return {s: {"error": e, **m} for s, rows in join(items, preds).items() if s in SLICES
            for e, m in [SLICES[s](rows)]}


def paired_bootstrap(items: list[dict], preds_a: dict, preds_b: dict, n: int = 500, seed: int = 0) -> dict:
    """Per slice: error of A and B, delta = B − A (negative = B better) and its 95% CI over group resamples."""
    return seed_bootstrap(items, [preds_a], preds_b, n, seed)


def seed_bootstrap(items: list[dict], preds_as: list[dict], preds_b: dict, n: int = 500, seed: int = 0) -> dict:
    """Like paired_bootstrap, with baseline A = the mean over several seed runs of one recipe (engineer decision
    2026-10-15: a single selected run carries a winner's-curse bias). One seed reproduces paired_bootstrap."""
    return recipe_bootstrap(items, preds_as, [preds_b], n, seed)


def recipe_bootstrap(items: list[dict], preds_as: list[dict], preds_bs: list[dict], n: int = 500,
                     seed: int = 0) -> dict:
    """Recipe vs recipe (engineer decision 2026-10-15: recipes are judged on their seed means). In every group
    resample the slice metric is computed on each seed run of A and of B and averaged per side, so nonlinear metrics
    stay exact; delta = mean B - mean A (negative = B better). One run per side reproduces paired_bootstrap."""
    jas, jbs = [join(items, p) for p in preds_as], [join(items, p) for p in preds_bs]
    rng = np.random.default_rng(seed)
    out = {}
    for s, rows_a in jas[0].items():
        if s not in SLICES:
            continue
        rows_as, rows_bs = [ja[s] for ja in jas], [jb[s] for jb in jbs]
        groups = sorted({r["it"]["group"] for r in rows_a})
        idx = defaultdict(list)
        for i, r in enumerate(rows_a):
            idx[r["it"]["group"]].append(i)
        eas, ebs = [SLICES[s](ra)[0] for ra in rows_as], [SLICES[s](rb)[0] for rb in rows_bs]
        ea, eb = float(np.mean(eas)), float(np.mean(ebs))
        deltas = []
        for _ in range(n):
            pick = [i for g in rng.choice(len(groups), len(groups)) for i in idx[groups[g]]]
            das = [SLICES[s]([ra[i] for i in pick])[0] for ra in rows_as]
            dbs = [SLICES[s]([rb[i] for i in pick])[0] for rb in rows_bs]
            if all(d == d for d in das + dbs):
                deltas.append(float(np.mean(dbs)) - float(np.mean(das)))
        lo, hi = (np.percentile(deltas, [2.5, 97.5]) if deltas else (float("nan"), float("nan")))
        out[s] = {"error_a": ea, "error_b": eb, "delta": eb - ea, "ci95": [float(lo), float(hi)],
                  "errors_a": [float(e) for e in eas], "seeds_a": len(eas),
                  "errors_b": [float(e) for e in ebs], "seeds_b": len(ebs)}
    return out


def seed_floor(items: list[dict], preds_as: list[dict]) -> dict[str, float]:
    """Per slice: SD of the error over the seed runs x sqrt(1 + 1/S), the spread of one new run around an S-seed
    mean. Needs at least two seeds ({} otherwise). Kept for reproducing g8-g9 verdicts; see recipe_floor."""
    if len(preds_as) < 2:
        return {}
    errs = [summarize(items, p) for p in preds_as]
    k = len(preds_as)
    return {s: float(np.std([e[s]["error"] for e in errs], ddof=1) * np.sqrt(1 + 1 / k)) for s in errs[0]}


# small-sample bias corrections for the MAD (Croux & Rousseeuw 1992); n > 9: n / (n - 0.8)
MAD_SMALL_N = {2: 1.196, 3: 1.495, 4: 1.363, 5: 1.206, 6: 1.200, 7: 1.140, 8: 1.129, 9: 1.107}


def mad_small_sample(n: int) -> float:
    return MAD_SMALL_N.get(n, n / (n - 0.8))


def robust_scale(groups: list[list[float]]) -> float:
    """Per-seed spread from several recipes' seed errors: 1.4826 x MAD around each recipe's own median with the
    small-sample correction (Fable P7: uncorrected it is 20-30 % tight at 4-5 seeds), pooled by the recipes' (S - 1)
    (R15: a bimodal slice, e.g. one collapsed seed, must not inflate the floor)."""
    num = den = 0.0
    for g in groups:
        if len(g) >= 2:
            med = float(np.median(g))
            mad = 1.4826 * float(np.median([abs(x - med) for x in g])) * mad_small_sample(len(g))
            num += mad * (len(g) - 1)
            den += len(g) - 1
    return num / den if den else 0.0


def recipe_floor(items: list[dict], preds_as: list[dict], preds_bs: list[dict]) -> dict[str, float]:
    """Per slice: robust per-seed spread (pooled over A and B) x sqrt(1/S_a + 1/S_b), the noise of a difference of
    seed means. Needs at least two seeds on one side ({} otherwise)."""
    if max(len(preds_as), len(preds_bs)) < 2:
        return {}
    ea, eb = [summarize(items, p) for p in preds_as], [summarize(items, p) for p in preds_bs]
    f = np.sqrt(1 / len(ea) + 1 / len(eb))
    return {s: float(robust_scale([[e[s]["error"] for e in ea], [e[s]["error"] for e in eb]]) * f) for s in ea[0]}


def failure_rate(errors: list[float], threshold: float) -> float:
    """Share of seed runs whose slice error exceeds `threshold` (a near-chance error: the seed did not learn it)."""
    return float(np.mean([e > threshold for e in errors])) if errors else 0.0
