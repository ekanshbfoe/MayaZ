"""Chat-bias-free letter readout for LLM teachers (32M roadmap §1.2, D5) and the Gen 4 teacher gate and target rules.

numpy only: the Kaggle scorer imports prompt / shifts / order; the local gate and target builder import the rest.
- prompt: a raw completion (no system prompt, no chat turn) ending in "Answer: (", so the next token is the letter;
  the soft reading is the renormalised log-probability of exactly the K option letters.
- shifts: K <= 4 every cyclic shift; K >= 5 the offsets 0, K//4, K//2, 3K//4 (every option sits in several letters).
- aggregate: per shift, subtract the content-free letter log-prior for this (question, K), map letters back to
  options and average the debiased log-probabilities over shifts.
- gate: the pre-registered Gen 4 checks (g32-4 amendment); usable = may feed targets at all, pure_eligible = may
  feed pure targets (bias already small before calibration, and enough non-saturated readings to carry information).
- target: arm A pure-where-agreeing, arm B the legacy kd_target blend of the r9 base; both drop the KD term where the
  teacher sits > .8 against gold (likely label noise; roadmap §1.2 target rule).
"""
from __future__ import annotations

import string
from collections import Counter, defaultdict

import numpy as np

LETTERS = string.ascii_uppercase
K_MAX = len(LETTERS)
LEGACY_ALPHA, LEGACY_TAU = 0.5, 2.0  # the r9 base's KD blend (meta.kd)
AGAINST_GOLD_MAX = 0.8
CONTENT_FREE = ("N/A", "", "[MASK]")
GATE = {"acc_min": 0.85, "acc_source_min": 0.80, "flip_max": 0.10, "position_spread_max": 0.03,
        "attractor_max": 0.10, "attractor_min_errors": 20, "label_ratio_max": 2.0, "label_min_gold": 5, "ece_max": 0.05,
        "loo_residual_max": 0.02, "raw_tv_max": 0.05, "sharp_p": 0.99, "sharp_share_max": 0.60,
        "position_min_reads": 30}
# Gate v2 (engineer 2026-11-04, after the v1 pilot; confirmed on a fresh fold; research/v2-32m/teachers/intent_gate_v2):
# raw readings (the identical-option content-free prior is degenerate: subtracting it raised flip), position read as
# the early- vs late-letter accuracy gap within one option-count bucket (v1 mixed position with K), and an attractor
# is a teacher bias only when the other teacher family does not share it (shared = label ambiguity of the source).
GATE_V2 = {**{k: GATE[k] for k in ("acc_min", "acc_source_min", "flip_max", "attractor_max", "attractor_min_errors",
                                    "label_ratio_max", "label_min_gold", "ece_max", "raw_tv_max", "sharp_p",
                                    "sharp_share_max")},
           "position_gap_max": 0.05, "position_min_reads": 100, "attractor_min_count": 5, "attractor_shared_ratio": 0.5}


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    return z - z.max() - np.log(np.exp(z - z.max()).sum())


def shifts(k: int) -> list[int]:
    return list(range(k)) if k <= 4 else sorted({0, k // 4, k // 2, 3 * k // 4})


def order(k: int, s: int) -> list[int]:
    """Option index shown at letter position j under shift s."""
    return [(j + s) % k for j in range(k)]


def option_text(o: dict) -> str:
    return o.get("text") or o.get("description") or o["key"]


def render(state: str, question: str, texts: list[str]) -> str:
    opts = "\n".join(f"({LETTERS[j]}) {t}" for j, t in enumerate(texts))
    return f"{state}\n\nQuestion: {question}\n\nOptions:\n{opts}\n\nAnswer: ("


def prompt(item: dict, s: int) -> str:
    k = len(item["options"])
    if k > K_MAX:
        raise ValueError(f"{item['id']}: K={k} > {K_MAX} letters")
    return render(item["state"], item["question"], [option_text(item["options"][i]) for i in order(k, s)])


def content_free_prompts(question: str, k: int) -> list[str]:
    return [render(v, question, [v] * k) for v in CONTENT_FREE]


def content_free_prior(reads: list[list[float]]) -> np.ndarray:
    """Mean letter log-prior over the content-free variants (each renormalised over the K letters)."""
    return log_softmax(np.mean([log_softmax(r) for r in reads], 0))


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p, np.float64) - np.asarray(q, np.float64)).sum())


def cf_stats(reads_by_qk: dict[tuple[str, int], list[list[float]]]) -> dict:
    """raw_tv: worst content-free letter prior vs uniform before any calibration; loo_residual: worst residual of
    each variant after calibrating with the other variants (calibration must generalise beyond its own inputs)."""
    raw, loo = [], []
    for (_, k), reads in reads_by_qk.items():
        u = np.full(k, 1 / k)
        raw.append(tv(softmax(content_free_prior(reads)), u))
        for i in range(len(reads)):
            rest = [r for j, r in enumerate(reads) if j != i]
            loo.append(tv(softmax(log_softmax(reads[i]) - content_free_prior(rest)), u))
    return {"raw_tv": float(max(raw)), "loo_residual": float(max(loo)), "n_qk": len(reads_by_qk)}


def aggregate(reads: dict[int, list[float]], prior: np.ndarray, k: int) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """reads {shift: K letter log-probs} -> (option log-probs averaged over shifts, per-shift option log-probs)."""
    per = {}
    for s, r in reads.items():
        deb = log_softmax(log_softmax(r) - prior)
        z = np.empty(k)
        z[order(k, s)] = deb
        per[s] = z
    return log_softmax(np.mean(list(per.values()), 0)), per


def fit_tau(zs: list[np.ndarray], golds: list[int], lo: float = 0.05, hi: float = 20.0) -> float:
    def nll(lt: float) -> float:
        t = np.exp(lt)
        return float(-np.mean([log_softmax(z / t)[g] for z, g in zip(zs, golds, strict=True)]))

    a, b, g = np.log(lo), np.log(hi), (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(80):
        if nll(c) < nll(d):
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    return float(np.exp((a + b) / 2))


def ece(probs: list[np.ndarray], golds: list[int], bins: int = 10) -> float:
    conf = np.array([p.max() for p in probs])
    hit = np.array([int(np.argmax(p)) == g for p, g in zip(probs, golds, strict=True)], float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def crossfit_ece(zs: list[np.ndarray], golds: list[int]) -> tuple[float, float]:
    """ECE with tau fitted on the other half (no optimism), and the tau fitted on all rows (used for targets)."""
    perm = np.random.default_rng(0).permutation(len(zs))  # not by position: fold order can be structured
    half = [np.isin(np.arange(len(zs)), perm[h::2]) for h in (0, 1)]
    probs = [None] * len(zs)
    for h in (0, 1):
        tr, te = np.where(half[1 - h])[0], np.where(half[h])[0]
        t = fit_tau([zs[i] for i in tr], [golds[i] for i in tr])
        for i in te:
            probs[i] = softmax(zs[i] / t)
    return ece(probs, golds), fit_tau(zs, golds)


def gate(rows: list[dict], cf: dict, g: dict = GATE) -> dict:
    """rows: {source, keys, gold (index), z (aggregated, calibrated), shift_argmax [option per shift],
    shift_gold_hit [(gold letter position, hit)]} on the pilot fold. Label bias is read on label names: no single
    wrong label may draw more than attractor_max of the errors, and no label is predicted at more than
    label_ratio_max x its gold count (labels with >= label_min_gold gold items)."""
    zs, golds = [np.asarray(r["z"], np.float64) for r in rows], [r["gold"] for r in rows]
    pred = [int(np.argmax(z)) for z in zs]
    acc = float(np.mean([p == y for p, y in zip(pred, golds, strict=True)]))
    by_src = defaultdict(list)
    for r, p in zip(rows, pred, strict=True):
        by_src[r["source"]].append(p == r["gold"])
    acc_src = {s: float(np.mean(v)) for s, v in by_src.items()}
    flip = float(np.mean([len(set(r["shift_argmax"])) > 1 for r in rows]))
    pos = defaultdict(list)
    for r in rows:
        for j, hit in r["shift_gold_hit"]:
            pos[j].append(hit)
    pos_acc = {j: float(np.mean(v)) for j, v in pos.items() if len(v) >= g["position_min_reads"]}
    spread = max(pos_acc.values()) - min(pos_acc.values()) if len(pos_acc) > 1 else 0.0
    gl = Counter((r["source"], r["keys"][r["gold"]]) for r in rows)
    pl = Counter((r["source"], r["keys"][p]) for r, p in zip(rows, pred, strict=True))
    wrong = Counter((r["source"], r["keys"][p]) for r, p in zip(rows, pred, strict=True) if p != r["gold"])
    n, n_err = len(rows), sum(wrong.values())
    attractor = max(wrong.values()) / n_err if n_err >= g["attractor_min_errors"] else 0.0
    ratio = max((pl[x] / gl[x] for x in gl if gl[x] >= g["label_min_gold"]), default=0.0)
    e, tau = crossfit_ece(zs, golds)
    sharp = float(np.mean([softmax(z / tau).max() > g["sharp_p"] for z in zs]))
    checks = {"acc": acc >= g["acc_min"], "acc_source": min(acc_src.values()) >= g["acc_source_min"],
              "flip": flip <= g["flip_max"], "position_spread": spread <= g["position_spread_max"],
              "attractor": attractor <= g["attractor_max"], "label_ratio": ratio <= g["label_ratio_max"],
              "ece": e <= g["ece_max"], "loo_residual": cf["loo_residual"] <= g["loo_residual_max"]}
    pure = {"raw_tv": cf["raw_tv"] <= g["raw_tv_max"], "sharp_share": sharp <= g["sharp_share_max"]}
    fails = [c for c, ok in checks.items() if not ok]
    pure_fails = [c for c, ok in pure.items() if not ok]
    return {"n": n, "acc": acc, "acc_source": acc_src, "flip": flip, "position_acc": pos_acc,
            "position_spread": spread, "attractor_share": attractor,
            "attractor_label": wrong.most_common(1)[0][0] if wrong else None, "label_ratio_max": ratio,
            "ece_crossfit": e, "tau": tau, "sharp_share": sharp, **cf, "fails": fails, "pure_fails": pure_fails,
            "usable": not fails, "pure_eligible": not fails and not pure_fails}


def target(item: dict, z: np.ndarray, tau: float, arm: str, tau_soft: float | None = None) -> tuple[dict, str]:
    """(new target, how): 'gold' (teacher > .8 against gold: item target unchanged), 'pure' (arm A and the teacher's
    argmax is gold: softmax(z / tau)), else 'legacy' (kd_target, the r9 blend: gold keeps the top by MARGIN).
    Arm C (g32-5 intentC): 'soft' = teacher-only softmax(z / tau_soft), gold kept on top by MARGIN, no blend with the
    item target; tau_soft is a softness knob (fit_tau_soft), the against-gold rule still reads the gate's tau."""
    keys = [o["key"] for o in item["options"]]
    gi = keys.index(item["gold"])
    p = softmax(np.asarray(z, np.float64) / tau)
    if int(np.argmax(p)) != gi and p.max() > AGAINST_GOLD_MAX:
        return item["target"], "gold"
    if arm == "C":
        from mayaz.data.arbitrate import MARGIN, enforce_margin  # lazy, as below

        t = enforce_margin(softmax(np.asarray(z, np.float64) / tau_soft), gi, MARGIN)
        return {k: float(v) for k, v in zip(keys, t, strict=True)}, "soft"
    if arm == "A" and int(np.argmax(p)) == gi:
        return {k: float(v) for k, v in zip(keys, p, strict=True)}, "pure"
    from mayaz.train.distil import kd_target  # lazy: the Kaggle scorer ships this file without the package

    t = kd_target(np.array([item["target"][k] for k in keys]), np.asarray(z, np.float64), gi, LEGACY_ALPHA,
                  LEGACY_TAU)
    return {k: float(v) for k, v in zip(keys, t, strict=True)}, "legacy"


def fit_tau_soft(items: list[dict], zs: dict[str, np.ndarray], tau: float, p_gold: float,
                 lo: float = 0.5, hi: float = 50.0) -> float:
    """tau_soft so that the arm-C targets' mean p(gold) over the items equals p_gold (bisection in log tau)."""
    def mean_pg(ts: float) -> float:
        return float(np.mean([target(it, zs[it["id"]], tau, "C", tau_soft=ts)[0][it["gold"]] for it in items]))

    a, b = np.log(lo), np.log(hi)
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if mean_pg(float(np.exp(m))) > p_gold else (a, m)
    return float(np.exp((a + b) / 2))


def k_bucket(k: int) -> str:
    return "2" if k == 2 else "3-5" if k <= 5 else "6-20" if k <= 20 else "21+"


def wrong_labels(rows: list[dict]) -> Counter:
    pred = [int(np.argmax(r["z"])) for r in rows]
    return Counter((r["source"], r["keys"][p]) for r, p in zip(rows, pred, strict=True) if p != r["gold"])


def position_gap(rows: list[dict], min_reads: int) -> tuple[float, dict]:
    """Per option-count bucket: |accuracy with gold in the early letters (j < K/2) - in the late letters| over all
    (item, shift) readings; buckets where both halves have >= min_reads readings. Returns (worst gap, per bucket)."""
    halves = defaultdict(lambda: ([], []))
    for r in rows:
        for j, hit in r["shift_gold_hit"]:
            halves[k_bucket(r["k"])][int(2 * j >= r["k"])].append(hit)
    gaps = {b: abs(float(np.mean(e)) - float(np.mean(lt))) for b, (e, lt) in halves.items()
            if len(e) >= min_reads and len(lt) >= min_reads}
    return (max(gaps.values()) if gaps else 0.0), gaps


def gate_v2(rows: list[dict], cf: dict, others: list[Counter], g: dict = GATE_V2) -> dict:
    """gate() on raw readings with the v2 position and attractor checks and without the content-free LOO residual.
    rows also carry k; others = the error label counts of the other teacher(s) (for an ensemble: of its members)."""
    v1 = {**GATE, **{k: g[k] for k in GATE if k in g}}
    r = gate(rows, {**cf, "loo_residual": 0.0}, v1)
    gap, gaps = position_gap(rows, g["position_min_reads"])
    wrong = wrong_labels(rows)
    n_err = sum(wrong.values())
    top, c = wrong.most_common(1)[0] if wrong else (None, 0)
    shared = bool(others) and all(o[top] >= g["attractor_shared_ratio"] * c for o in others) if top else False
    biased = n_err >= g["attractor_min_errors"] and c >= g["attractor_min_count"] and c / n_err > g["attractor_max"]
    fails = [f for f in r["fails"] if f not in ("position_spread", "attractor", "loo_residual")]
    fails += ["position_gap"] * (gap > g["position_gap_max"]) + ["attractor"] * (biased and not shared)
    return {**r, "gate_version": 2, "position_gap": gap, "position_gap_by_bucket": gaps, "attractor_count": c,
            "attractor_shared": shared, "attractor_teacher_bias": biased and not shared, "fails": fails,
            "usable": not fails, "pure_eligible": not fails and not r["pure_fails"],
            "report_only_v1": {"position_spread": r["position_spread"], "attractor_share": r["attractor_share"]}}
