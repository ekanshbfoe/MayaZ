"""Testing phase 1: render the tables of doc/EVAL_JEVBENCH_PUBLIC.md from doc/runs/jevbench_public_*.json.

Usage: python scripts/jevbench_markdown.py > /tmp/tables.md   (reads JSON only; runs nothing heavy)
Every section header carries LABEL. The narrative sections of the report are written by hand around these tables.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "Self-run on JevBench public items, unofficial"
TIERS = {"17M": "17m", "32M": "32m", "68M": "68m"}


def f3(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def f1(x) -> str:
    return "—" if x is None else f"{x:.1f}"


def ci(d: dict) -> str:
    return f"{d['accuracy']:.3f} [{d['lo']:.2f}, {d['hi']:.2f}]" if d.get("n") else "—"


def h(title: str) -> str:
    return f"\n## {title} ({LABEL})\n"


def main() -> None:
    R = {t: json.loads((ROOT / f"doc/runs/jevbench_public_{s}.json").read_text()) for t, s in TIERS.items()}
    S = json.loads((ROOT / "doc/runs/jevbench_public_shared.json").read_text())
    out = []
    cols = " | ".join(f"MayaZ-{t}" for t in R)
    sep = "|---" * (len(R) + 1) + "|"

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(r) for r in R.values()) + " |"

    out.append(h("Headline"))
    out += [f"| metric | {cols} |", sep,
            row("accuracy, 231 items [95% CI]", lambda r: ci(r["overall"])),
            row("macro accuracy over families", lambda r: f3(r["macro_family_accuracy"])),
            row("chance-corrected Intelligence, v1.3 formula (public tiers)",
                lambda r: f1(r["cc_v13"]["weighted_public"])),
            row("chance-corrected, v1.5 equal-types (noul band 0.2/0.8)", lambda r: f1(r["cc_v15"]["equal_types"])),
            row("ECE (top-label, 10 bins)", lambda r: f3(r["calibration"]["ece"])),
            row("Brier (sum over labels)", lambda r: f3(r["calibration"]["brier"])),
            row("schema validity", lambda r: f3(r["schema_validity"])),
            row("paraphrase agreement (original)", lambda r: f3(r["paraphrase_agreement"])),
            row("CPU 1 thread p50 / p95 (s)", lambda r: f"{r['settings']['C']['latency_s']['p50']:.3f} / "
                                                        f"{r['settings']['C']['latency_s']['p95']:.3f}"),
            row("T4 GPU p50 / p95 (s)", lambda r: (f"{r['settings']['G']['latency_s']['p50']:.3f} / "
                                                   f"{r['settings']['G']['latency_s']['p95']:.3f}")
                if "G" in r["settings"] else "—"),
            row("peak RSS CPU run (MB)", lambda r: f1(r["settings"]["C"]["memory"]["peak_hwm_mb"])),
            row("GPU vs CPU: same prediction", lambda r: f3((r["agreement_with_main"].get("G") or {}).get(
                "same_prediction"))),
            row("execution providers", lambda r: "; ".join(f"{k}: {','.join(v)}" for k, v in
                                                           r["execution_provider"].items()))]

    out.append(h("Reference rows: official JevBench board v1.4.2.2, different conditions"))
    out += ["| system | public accuracy (231) | sealed accuracy | easy | standard | judge | hard | ECE hard |",
            "|---|---|---|---|---|---|---|---|"]
    for name, b in S["board_v1.4.2.2"].items():
        t = b["tiers"]
        out.append(f"| {name} | {f3(b['public_accuracy'])} | {f3(b['sealed_accuracy'])} | {f3(t.get('easy'))} | "
                   f"{f3(t.get('standard'))} | {f3(t.get('judge'))} | {f3(t.get('hard'))} | {f3(b['ece_hard'])} |")

    out.append(h("By public file and by type"))
    out += [f"| slice | n | {cols} | Laya (published per item) |", "|---" * (len(R) + 3) + "|"]
    L = S["laya_public_per_item"]
    for f in ("original", "easy", "hard"):
        n = next(iter(R.values()))["by_file"][f]["n"]
        out.append(f"| file: {f} | {n} | " + " | ".join(ci(r["by_file"][f]) for r in R.values())
                   + f" | {f3(L['by_file'][f])} |")
    for t in ("choice", "noul", "score"):
        n = next(iter(R.values()))["by_type"][t]["n"]
        out.append(f"| type: {t} | {n} | " + " | ".join(ci(r["by_type"][t]) for r in R.values())
                   + f" | {f3(L['by_type'][t])} |")
    out.append("| **all** | 231 | " + " | ".join(ci(r["overall"]) for r in R.values()) + f" | {f3(L['overall'])} |")

    out.append(h("Chance-corrected Intelligence, our recomputation"))
    out += [f"| component | {cols} |", sep]
    for f in ("easy", "original", "hard"):
        out.append(row(f"v1.3 tier {f}", lambda r, f=f: f1(r["cc_v13"]["by_tier"][f])))
    out.append(row("v1.3 weighted (easy .14, standard .28, hard .30; judge not public)",
                   lambda r: f1(r["cc_v13"]["weighted_public"])))
    for k in ("choice", "noul", "score"):
        out.append(row(f"v1.5 {k}", lambda r, k=k: f1(r["cc_v15"][k])))
    out.append(row("v1.5 noul accuracy inside the 0.2/0.8 band", lambda r: f3(r["cc_v15"]["noul_band_accuracy"])))
    out.append(row("v1.5 equal-types mean", lambda r: f1(r["cc_v15"]["equal_types"])))

    out.append(h("Calibration across option sizes"))
    ks = sorted({k for r in R.values() for k in r["calibration_by_k"]}, key=int)
    out += ["| options | n | " + " | ".join(f"{t} acc / conf / ECE / Brier" for t in R) + " |",
            "|---" * (len(R) + 2) + "|"]
    for k in ks:
        n = next(iter(R.values()))["calibration_by_k"][k]["n"]
        flag = " (n < 20, indicative)" if n < 20 else ""
        out.append(f"| {k}{flag} | {n} | " + " | ".join(
            "{accuracy:.2f} / {mean_conf:.2f} / {ece:.3f} / {brier:.3f}".format(**r["calibration_by_k"][k])
            for r in R.values()) + " |")
    out.append(row("ECE hard file", lambda r: f3(r["calibration"]["ece_hard"])))
    out.append(row("true label at exactly p = 0 / below 1e-3",
                   lambda r: f"{r['calibration']['exact_zero_gold']} / {r['calibration']['p_gold_below_1e-3']}"))
    out.append(row("score MAE (argmax / expected level)",
                   lambda r: f"{r['score']['mae_argmax']:.3f} / {r['score']['mae_expected']:.3f}"))

    out.append(h("Noul (binary) audit"))
    out += [f"| metric | {cols} | Laya (inferred from published per-item) |", "|---" * (len(R) + 2) + "|"]
    LN = L["noul"]
    for name, key, lk in (("accuracy (74 items; 35 yes / 39 no gold)", "accuracy", None),
                          ("accuracy on yes-gold", "acc_on_yes_gold", "acc_on_yes_gold"),
                          ("accuracy on no-gold", "acc_on_no_gold", "acc_on_no_gold"),
                          ("balanced accuracy", "balanced_accuracy", "balanced_accuracy"),
                          ("predicted yes-rate (gold 0.473)", "pred_yes_rate", "pred_yes_rate"),
                          ("share with 0.2 < P(yes) < 0.8", "in_abstention_band_0.2_0.8", None),
                          ("mean abs(P(yes) − 0.5)", "mean_abs_p_minus_half", None),
                          ("std of P(yes)", "std_p_yes", None), ("ECE", "ece", None), ("Brier", "brier", None)):
        out.append(f"| {name} | " + " | ".join(f3(r["noul"][key]) for r in R.values())
                   + f" | {f3(LN[lk]) if lk else '—'} |")
    out.append("| noul accuracy by file (original / easy / hard) | " + " | ".join(
        " / ".join(f3(r["noul"]["by_file"][f]["accuracy"]) for f in ("original", "easy", "hard")) for r in R.values())
               + " | — |")
    out.append("| P(yes) histogram (10 bins, 0 → 1) | " + " | ".join(
        " ".join(map(str, r["noul"]["histogram_p_yes"])) for r in R.values()) + " | — |")
    out.append("| collapse flags (constant side / near chance / degenerate) | " + " | ".join(
        " / ".join("yes" if v else "no" for v in r["noul"]["flags"].values()) for r in R.values()) + " | — |")
    out.append("| **collapsed?** | " + " | ".join("**yes**" if r["noul"]["collapsed"] else "no" for r in R.values())
               + " | — |")
    P = S["paired_vs_laya"]
    out.append("| paired vs Laya on the 74 noul items (exact McNemar p) | " + " | ".join(
        f"{P[f'mayaz-{s}']['vs_laya_noul']['mayaz']:.3f} vs {P[f'mayaz-{s}']['vs_laya_noul']['laya']:.3f}"
        f" (p {P[f'mayaz-{s}']['vs_laya_noul']['mcnemar_p']:.3f})" for s in TIERS.values()) + " | — |")
    out.append("| paired vs Laya on all 231 (exact McNemar p) | " + " | ".join(
        f"{P[f'mayaz-{s}']['vs_laya_all']['mayaz']:.3f} vs {P[f'mayaz-{s}']['vs_laya_all']['laya']:.3f}"
        f" (p {P[f'mayaz-{s}']['vs_laya_all']['mcnemar_p']:.3f})" for s in TIERS.values()) + " | — |")

    out.append(h("Latency and memory"))
    out += [f"| metric | {cols} |", sep]
    for s, name in (("C", "Kaggle CPU, 1 ONNX thread"), ("G", "Kaggle T4 GPU")):
        out.append(row(f"{name}: harness p50 / p95 / max (s)", lambda r, s=s: (
            "{p50:.3f} / {p95:.3f} / {max:.3f}".format(**r["settings"][s]["latency_s"])
            if s in r["settings"] else "—")))
        out.append(row(f"{name}: server time p50 / p95 (ms)", lambda r, s=s: (
            "{p50:.0f} / {p95:.0f}".format(**r["settings"][s]["server_ms"]) if s in r["settings"] else "—")))
        out.append(row(f"{name}: peak RSS / RSS first → last (MB)", lambda r, s=s: (
            "{peak_hwm_mb:.0f} / {rss_first_mb:.0f} → {rss_last_mb:.0f}".format(**r["settings"][s]["memory"])
            if s in r["settings"] else "—")))
    for k in sorted(next(iter(R.values()))["settings"]["C"]["latency_by_k_s"], key=int):
        out.append(row(f"CPU p50 / p95 (s), {k} options", lambda r, k=k: "{p50:.3f} / {p95:.3f}".format(
            **r["settings"]["C"]["latency_by_k_s"][k])))
    out.append(row("input tokens per decision p50 / max",
                   lambda r: "{p50:.0f} / {max:.0f}".format(**r["input_tokens"])))

    out.append(h("State truncation and contamination"))
    T, C = S["truncation"], S["contamination"]
    out += [f"- States longer than our position budget (the renderer keeps the head of the state): "
            f"**{T['n_truncated']} of 231** items {T['by_file']}; state tokens p50 {T['state_tokens']['p50']:.0f}, "
            f"max {T['state_tokens']['max']}; when cut, {100 * (T['kept_fraction_when_cut'] or 0):.0f}% of the state "
            f"is kept on average.",
            "- Accuracy on truncated vs untruncated items: " + "; ".join(
                f"{t} {ci(r['truncated_items_accuracy'])} vs {ci(r['untruncated_items_accuracy'])}"
                for t, r in R.items()) + ".",
            f"- Overlap with MayaZ training / calibration / test / eval texts ({C['rule']}; {C['corpus_files']} "
            f"files): **{C['n_flagged']} items flagged**; max Jaccard {C['max_jaccard']:.3f}, max containment "
            f"{C['max_containment']:.3f}." + (f" Flagged ids: {', '.join(C['flagged'])}." if C["flagged"] else ""),
            "- Accuracy excluding flagged items: " + "; ".join(
                f"{t} {f3(r['accuracy_excluding_flagged_overlap'])}" for t, r in R.items()) + "."]

    out.append(h("Highest-confidence misses (ids only)"))
    for t, r in R.items():
        out.append(f"- **{t}**: " + "; ".join(f"`{m['id']}` {m['type']} gold {m['gold']} → {m['pred']} "
                                              f"({m['conf']:.2f})" for m in r["worst_misses"][:10]))
    print("\n".join(out))


if __name__ == "__main__":
    main()
