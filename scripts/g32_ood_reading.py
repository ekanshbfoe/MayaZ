"""Report-only ood readings for the intent-block generations (Fable Gen 4 audit G4-1 / §6; g32-5 pre-registration).

Usage: python scripts/g32_ood_reading.py --runs runs/v2gen_g32-5 --recipe g32-5-intentC [--compare runs/v2gen_g32-4
           --compare-recipe g32-4-intentB] [--out doc/runs/ood_reading_g32-5.json]
Reads the Gate 1 ood suite predictions of the 4 baseline seeds (research/v2-32m/best.json) and of each recipe's seeds:
off-topic items = meta.kind junk or unrelated (400); "confident" = max-prob >= .5 (the ood suite's error rule on these).
- block_source_offtopic_confident: off-topic items whose source is banking77 / clinc150 / massive (the block's sources)
- clinc150_junk_confident, typed_decisions_junk_confident (34 items, baseline seed SD .22: reported apart)
- offtopic_mean_max_prob (seed SD about .007: the sensitive reading) and the confident share by source / kind
Per-seed values and the recipe mean; aggregates only.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TIER = "mayaz-32m"
BLOCK_SOURCES = ("banking77", "clinc150", "massive")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def readings(off: list[dict], preds: dict[str, dict]) -> dict:
    mp = {it["id"]: max(preds[it["id"]]["probs"].values()) for it in off}

    def share(sel) -> dict:
        v = [mp[it["id"]] >= 0.5 for it in off if sel(it)]
        return {"share": float(np.mean(v)) if v else None, "n": len(v)}

    by = defaultdict(list)
    for it in off:
        by[f"{it['meta']['source']}/{it['meta']['kind']}"].append(mp[it["id"]] >= 0.5)
    return {"offtopic_confident": share(lambda it: True),
            "offtopic_mean_max_prob": float(np.mean(list(mp.values()))),
            "block_source_offtopic_confident": share(lambda it: it["meta"]["source"] in BLOCK_SOURCES),
            "clinc150_junk_confident": share(lambda it: it["meta"]["source"] == "clinc150"
                                             and it["meta"]["kind"] == "junk"),
            "typed_decisions_junk_confident": share(lambda it: it["meta"]["source"] == "typed_decisions"
                                                    and it["meta"]["kind"] == "junk"),
            "confident_by_source_kind": {k: round(float(np.mean(v)), 4) for k, v in sorted(by.items())}}


def recipe(files: list[Path], off: list[dict]) -> dict:
    per = [readings(off, {r["id"]: r for r in _jsonl(f)}) for f in files]
    keys = ("offtopic_mean_max_prob",)
    shares = ("offtopic_confident", "block_source_offtopic_confident", "clinc150_junk_confident",
              "typed_decisions_junk_confident")
    out = {k: {"mean": float(np.mean([p[k] for p in per])), "seeds": [round(p[k], 4) for p in per]} for k in keys}
    out |= {k: {"mean": float(np.mean([p[k]["share"] for p in per])), "n": per[0][k]["n"],
                "seeds": [round(p[k]["share"], 4) for p in per]} for k in shares}
    out["confident_by_source_kind"] = {k: round(float(np.mean([p["confident_by_source_kind"][k] for p in per])), 4)
                                       for k in per[0]["confident_by_source_kind"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--recipe", required=True, help="cid prefix, e.g. g32-5-intentC (seeds -s0..-s3)")
    ap.add_argument("--compare")
    ap.add_argument("--compare-recipe")
    ap.add_argument("--best", default=str(ROOT / "research/v2-32m/best.json"))
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--out")
    a = ap.parse_args()
    off = [it for it in _jsonl(ROOT / "data/gate1/suites/ood.jsonl") if it["meta"]["kind"] in ("junk", "unrelated")]
    seeds = a.seeds.split(",")
    best = json.loads(Path(a.best).read_text())
    res = {"offtopic_items": len(off), "rule": "confident = max-prob >= .5",
           "baseline": {"id": best["id"], **recipe([ROOT / s["gate1_preds"] for s in best["seeds"]], off)}}

    def files(d: str, rid: str) -> list[Path]:
        return [Path(d) / f"gate1/{rid}-s{s}/preds_{TIER}_s0.jsonl" for s in seeds]

    res[a.recipe] = recipe(files(a.runs, a.recipe), off)
    if a.compare:
        res[a.compare_recipe] = recipe(files(a.compare, a.compare_recipe), off)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    for name in [k for k in res if isinstance(res[k], dict)]:
        r = res[name]
        print(name, {k: round(r[k]["mean"], 4) for k in ("offtopic_confident", "offtopic_mean_max_prob",
                                                          "block_source_offtopic_confident",
                                                          "clinc150_junk_confident",
                                                          "typed_decisions_junk_confident")},
              "n_block_src", r["block_source_offtopic_confident"]["n"])


if __name__ == "__main__":
    main()
