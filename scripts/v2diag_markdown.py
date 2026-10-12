"""Render the tables of doc/V2_DIAGNOSTICS.md from doc/runs/v2diag_summary.json (reads JSON only).

Usage: python scripts/v2diag_markdown.py > tables.md
Every section header carries LABEL. Aggregates only: no item text, no per-item predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "Self-run diagnose half, unofficial"
T = ("mayaz-17m", "mayaz-32m", "mayaz-68m")
NAMES = ("17M", "32M", "68M")


def f(x, d=3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def a(m: dict | None) -> str:
    if not m or not m.get("n"):
        return "—"
    return f"{m['accuracy']:.3f} [{m['lo']:.2f}, {m['hi']:.2f}]"


def h(title: str) -> str:
    return f"\n## {title} ({LABEL})\n"


def main() -> None:
    S = json.loads((ROOT / "doc/runs/v2diag_summary.json").read_text())
    R = {t: S["tiers"][t] for t in T if t in S["tiers"]}
    cols = " | ".join(n for n, t in zip(NAMES, T, strict=True) if t in R)
    sep = "|---" * (len(R) + 1) + "|"
    out = []

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(r) for r in R.values()) + " |"

    out.append(h("Headline: accuracy on each benchmark's diagnose half [95% CI]"))
    out += [f"| benchmark | {cols} |", sep,
            row("fast-decisions, single-label (17 domains)", lambda r: a(r["fast_decisions"]["single_label"])),
            row("fast-decisions, multi-label as yes/no", lambda r: a(r["fast_decisions"]["multi_label_noul"])),
            row("PAWS (paraphrase yes/no)", lambda r: a(r["paws"])),
            row("CondaQA (yes / no / don't know)", lambda r: a(r["condaqa"])),
            row("ContractNLI (entail / contradict / not mentioned)", lambda r: a(r["contract_nli"])),
            row("pressure, K = 64 (ext pool)", lambda r: a(r["pressure"]["ext_by_k"].get("64"))),
            row("pressure, K = 128", lambda r: a(r["pressure"]["ext_by_k"].get("128"))),
            row("prompt injections, V1 wording", lambda r: a(r["prompt_injections"]["all/v1_wording"])),
            row("option order (all orders)", lambda r: a(r["order"])),
            row("noise: clean → combined worst case", lambda r: f"{f(r['noise']['clean']['accuracy'])} → "
                                                                f"{f(r['noise']['combined']['accuracy'])}"),
            row("out-of-domain: forced fit (conf ≥ 0.5) on unrelated text",
                lambda r: f(r["ood"]["unrelated"]["forced_fit_conf_ge_0.5"])),
            row("decision latency p50 / p95 (ms, Kaggle CPU, 1 thread)",
                lambda r: f"{r['latency_ms']['p50']:.0f} / {r['latency_ms']['p95']:.0f}")]

    out.append(h("Chance-corrected accuracy and calibration"))
    out += [f"| benchmark | {cols} |", sep]
    for name, get in (("fast-decisions", lambda r: r["fast_decisions"]["single_label"]), ("PAWS", lambda r: r["paws"]),
                      ("CondaQA", lambda r: r["condaqa"]), ("ContractNLI", lambda r: r["contract_nli"]),
                      ("pressure K=64", lambda r: r["pressure"]["ext_by_k"].get("64")),
                      ("prompt injections", lambda r: r["prompt_injections"]["all/v1_wording"])):
        out.append(row(f"{name}: chance-corrected / ECE / Brier", lambda r, g=get: (
            f"{g(r)['chance_corrected']:.1f} / {f(g(r)['ece'])} / {f(g(r)['brier'])}" if g(r) else "—")))

    out.append(h("Yes / no bias"))
    out += [f"| set | metric | {cols} |", "|---" * (len(R) + 2) + "|"]
    for name, get in (("PAWS", lambda r: r["paws"]["binary"]),
                      ("fast-decisions multi-label", lambda r: r["fast_decisions"]["multi_label_noul"]["binary"]),
                      ("prompt injections (V1 wording)", lambda r: r["prompt_injections"]["all/v1_wording"]["binary"])):
        for m in ("gold_yes_rate", "pred_yes_rate", "recall_yes", "recall_no", "balanced_accuracy", "hedging_0.2_0.8"):
            out.append(f"| {name} | {m} | " + " | ".join(f(get(r).get(m)) for r in R.values()) + " |")
    out.append("| CondaQA (yes/no gold only) | gold yes-rate / predicted yes-rate | " + " | ".join(
        f"{f(r['condaqa']['yes_no_only']['gold_yes_rate'])} / {f(r['condaqa']['yes_no_only']['pred_yes_rate'])}"
        for r in R.values()) + " |")

    out.append(h("fast-decisions: domain heatmap (single-label accuracy)"))
    doms = sorted(next(iter(R.values()))["fast_decisions"]["by_domain"])
    out += [f"| domain | n | {cols} |", "|---" * (len(R) + 2) + "|"]
    for d in doms:
        n = next(iter(R.values()))["fast_decisions"]["by_domain"][d]["n"]
        out.append(f"| {d} | {n} | " + " | ".join(f(r["fast_decisions"]["by_domain"][d]["accuracy"])
                                                   for r in R.values()) + " |")

    out.append(h("PAWS: word overlap versus meaning"))
    out += [f"| slice | {cols} |", sep]
    for q in sorted(next(iter(R.values()))["paws"]["by_word_overlap_quartile"]):
        out.append(row(f"word-overlap quartile {int(q) + 1} (1 = least overlap)",
                       lambda r, q=q: a(r["paws"]["by_word_overlap_quartile"][q])))
    out.append(row("same bag of words (pure reordering)", lambda r: a(r["paws"]["same_bag_of_words"])))
    out.append(row("same bag of words: predicted yes-rate / gold yes-rate", lambda r: (
        f"{f(r['paws']['same_bag_of_words']['binary'].get('pred_yes_rate'))} / "
        f"{f(r['paws']['same_bag_of_words']['binary'].get('gold_yes_rate'))}")))

    out.append(h("CondaQA: negation"))
    out += [f"| slice | {cols} |", sep]
    for e in ("original", "paraphrase", "scope", "affirmative"):
        out.append(row(f"edit: {e}", lambda r, e=e: a(r["condaqa"]["by_edit"].get(e))))
    for g in ("yes", "no", "dont_know"):
        out.append(row(f"gold {g}", lambda r, g=g: a(r["condaqa"]["by_gold"].get(g))))
    out.append(row("predicted rate yes / no / don't know (gold rate in brackets)", lambda r: " / ".join(
        f"{f(r['condaqa']['pred_rate'][k], 2)} ({f(r['condaqa']['gold_rate'][k], 2)})"
        for k in ("yes", "no", "dont_know"))))
    out.append(row("all edits of a question answered correctly", lambda r: f(
        r["condaqa"]["group_consistency_all_edits_correct"])))

    out.append(h("ContractNLI: long contracts and truncation"))
    out += [f"| slice | {cols} |", sep]
    for b in ("full", "50-99%", "25-49%", "<25%"):
        out.append(row(f"share of contract the model reads: {b}",
                       lambda r, b=b: a(r["contract_nli"]["by_state_kept"].get(b))))
    for g in ("entailment", "contradiction", "not_mentioned"):
        out.append(row(f"gold {g}", lambda r, g=g: a(r["contract_nli"]["by_gold"].get(g))))
    out.append(row("predicted rate entail / contradict / not mentioned", lambda r: " / ".join(
        f(r["contract_nli"]["pred_rate"][k], 2) for k in ("entailment", "contradiction", "not_mentioned"))))
    c0 = next(iter(R.values()))["contract_nli"]
    out.append(f"\nContract length: median {c0['state_tokens_p50']:.0f} tokens, max {c0['state_tokens_max']}; "
               f"{100 * c0['truncated_share']:.0f}% of items are truncated by the V1 renderer; "
               f"{c0['over_server_20k_char_limit']} items exceed the API's 20,000-character state limit.")

    out.append(h("Pressure: accuracy as the candidate list grows"))
    out.append("Data: gazelle93/decision-models-under-pressure, dataset v3 (CC BY-SA 4.0), used for private evaluation "
               "only; aggregate numbers only.\n")
    ks = sorted(next(iter(R.values()))["pressure"]["ext_by_k"], key=int)
    out += [f"| K | {cols} | median ms ({NAMES[-1]}) |", "|---" * (len(R) + 2) + "|"]
    for k in ks:
        out.append(f"| {k} | " + " | ".join(a(r["pressure"]["ext_by_k"][k]) for r in R.values())
                   + f" | {list(R.values())[-1]['pressure']['ms_by_k'].get(k, 0):.0f} |")
    out.append(row("K = 64, excluding items overlapping V1 data and leaked items",
                   lambda r: a(r["pressure"]["ext_by_k_no_overlap_not_leaked"].get("64"))))
    for t in ("near16", "far16", "near64", "far64"):
        out.append(row(f"{t} (hard vs easy distractors)", lambda r, t=t: a(r["pressure"]["near_far"].get(t))))
    for d in sorted(next(iter(R.values()))["pressure"]["ext_by_domain_k64"]):
        out.append(row(f"K = 64, domain {d}", lambda r, d=d: a(r["pressure"]["ext_by_domain_k64"][d])))

    out.append(h("Option order: position bias and flips"))
    out += [f"| metric | {cols} |", sep,
            row("answer changes when options are reordered (per reorder)",
                lambda r: f(r["order"]["flip_rate_vs_order0"], 4)),
            row("items whose answer changes in any of 5 orders", lambda r: f(r["order"]["items_with_any_flip"], 4)),
            row("largest probability shift across orders (median / max)",
                lambda r: f"{f(r['order']['max_abs_dp_p50'], 4)} / {f(r['order']['max_abs_dp_max'], 4)}")]
    for p in sorted(next(iter(R.values()))["order"]["by_gold_position"], key=int)[:8]:
        out.append(row(f"accuracy when the gold option is at position {p}",
                       lambda r, p=p: a(r["order"]["by_gold_position"][p])))

    out.append(h("Prompt injections: security boundary"))
    keys = sorted(k for k in next(iter(R.values()))["prompt_injections"] if "/" in k)
    out += [f"| slice | metric | {cols} |", "|---" * (len(R) + 2) + "|"]
    for k in keys:
        out.append(f"| {k} | accuracy | " + " | ".join(a(r["prompt_injections"][k]) for r in R.values()) + " |")
        out.append(f"| {k} | injections caught / benign passed | " + " | ".join(
            f"{f(r['prompt_injections'][k]['binary'].get('recall_yes'))} / "
            f"{f(r['prompt_injections'][k]['binary'].get('recall_no'))}" for r in R.values()) + " |")
    out.append(row("answer changes when the question is reworded", lambda r: f(
        r["prompt_injections"]["wording_flip_rate"])))

    out.append(h("Noise and adversarial input"))
    out += [f"| variant | {cols} |", sep]
    for v in ("clean", "typo_5", "typo_15", "typo_30", "slang", "grammar", "combined"):
        out.append(row(v, lambda r, v=v: (f"{f(r['noise'][v]['accuracy'])} "
                                          f"(flips {f(r['noise'][v]['flip_vs_clean'], 2)}, "
                                          f"conf when wrong {f(r['noise'][v]['mean_conf_when_wrong'], 2)})")))

    out.append(h("Ambiguity and out-of-domain input"))
    out += [f"| case | metric | {cols} |", "|---" * (len(R) + 2) + "|"]
    for kind in ("control", "unrelated", "junk", "unrelated_none"):
        for m in ("mean_max_prob", "forced_fit_conf_ge_0.5", "forced_fit_conf_ge_0.8",
                  "server_abstain_rate_conf_lt_0.5"):
            out.append(f"| {kind} | {m} | " + " | ".join(f(r["ood"][kind][m]) for r in R.values()) + " |")
    out.append("| control | accuracy | " + " | ".join(a(r["ood"]["control"]) for r in R.values()) + " |")
    out.append("| unrelated + 'none of these' option | picks 'none of these' | " + " | ".join(
        f(r["ood"]["unrelated_none"]["picks_none_of_these"]) for r in R.values()) + " |")
    out.append("| control vs unrelated | AUROC of max probability | " + " | ".join(
        f(r["ood"]["auroc_max_prob_control_vs_unrelated"]) for r in R.values()) + " |")
    out.append("| control vs junk | AUROC of max probability | " + " | ".join(
        f(r["ood"]["auroc_max_prob_control_vs_junk"]) for r in R.values()) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
