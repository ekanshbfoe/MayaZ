"""Gen B' training files (engineer decision 2026-10-19): Gen B showed the teacher labels help (kd > perm > gold on the
pre-registered yes/no contrast) while the train_r2 mix itself regressed PAWS and CondaQA in every arm (PAWS cut
3,177 -> 2,359, base BoolQ shrunk). Gen B' keeps the Gen A baseline mix train_h3 and adds the relabelled items.

Usage: python scripts/build_genb2_mix.py [--h3 data/mayaz_v2_17m/train_h3.jsonl] [--r2 data/mayaz_v2_17m/train_r2.jsonl]
           [--probs data/interim/dualteacher/teacher_probs.jsonl] [--alpha 0.5] [--margin 0.3]
           [--out data/mayaz_v2_17m]
- every train_h3 block keeps its items (PAWS 3,177, applies, injection, OOD, noise) except V1 base, which gives up
  exactly as many items as are added: whole rows (both option-count views, F10) of choice/score items, rows that
  train_r2 had already left out first (1,993 items), each part in a salted hash order; no yes/no or BoolQ item is
  dropped;
- added: train_r2's WANLI (2,000) and HelpSteer2 (1,800) items, the only items that carry teacher targets and are not
  in h3; MuSiQue stays out;
- the arms are then built by build_genb_mix.build on this item set: gold (WANLI, HelpSteer2 and base BoolQ smoothed
  gold) and kd (gold anchor where a passing teacher exists; h3's BoolQ items that train_r2 did not have get no
  teacher label and keep the gold arm's target).
Writes OUT/train_r4_{gold,kd}.jsonl, OUT/report_train_r4_{gold,kd}.json and OUT/train_r4.manifest.json.
Gen B'' (2026-10-19, after kd' failed only Gate 1 injection): --swap injection --arms kd --tag r5 also replaces h3's
one-wording injection block (1,091) by train_r2's two-wording block (2,180, a superset), base giving up the 1,089
extra items as well.
g14 (2026-10-19, engineer decision overruling the 50k cap): --swap injection --swap-grows --arms kd --tag r6 keeps the
two-wording injection block without base paying for its 1,089 extra items (51,089 items, base 36,952 as in r4).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_genb_mix", ROOT / "scripts/build_genb_mix.py")
genb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(genb)

ADDED_BLOCKS = ("wanli", "helpsteer2")


def drop_rows(h3: list[dict], r2_ids: set[str], n: int, salt: str = "mayaz-genb2-drop-2026-10") -> set[str]:
    """Ids of exactly n V1 base choice/score items in whole rows, those train_r2 also left out first, each part in
    salted hash order."""
    rows: dict[str, list[dict]] = {}
    for it in h3:
        if it["meta"]["block"] == "base":
            rows.setdefault(it["meta"]["row_id"], []).append(it)
    ok = [r for r, its in rows.items() if all(it["type"] != "noul" and it["source"] != "boolq" for it in its)]
    ok.sort(key=lambda r: (any(it["id"] in r2_ids for it in rows[r]),
                           hashlib.blake2b(f"{salt}|{r}".encode(), digest_size=8).digest()))
    out: set[str] = set()
    for r in ok:
        if len(out) + len(rows[r]) <= n:
            out |= {it["id"] for it in rows[r]}
        if len(out) == n:
            return out
    raise ValueError(f"only {len(out)} droppable base items, {n} needed")


def assemble(h3: list[dict], r2: list[dict], swap: tuple[str, ...] = (), swap_grows: bool = False
             ) -> tuple[list[dict], dict]:
    """swap: blocks taken whole from train_r2 instead of train_h3; swap_grows: the mix grows by the swapped blocks'
    extra items instead of base paying for them."""
    assert "base" not in swap
    added = [it for it in r2 if it["meta"]["block"] in ADDED_BLOCKS]
    swapped = [it for it in r2 if it["meta"]["block"] in swap]
    n_out = sum(it["meta"]["block"] in swap for it in h3)
    grow = len(swapped) - n_out if swap_grows else 0
    drop = drop_rows(h3, {it["id"] for it in r2}, len(added) + len(swapped) - n_out - grow)
    items = [it for it in h3 if it["id"] not in drop and it["meta"]["block"] not in swap] + swapped + added
    assert len({it["id"] for it in items}) == len(items) == len(h3) + grow
    h3_groups = {it["group"] for it in h3}
    assert not any(it["group"] in h3_groups for it in added), "an added item shares a group with h3"
    by_block = lambda xs: dict(Counter(it["meta"]["block"] for it in xs))  # noqa: E731
    keep = Counter(it["meta"]["block"] for it in items)
    for b, c in Counter(it["meta"]["block"] for it in h3).items():
        assert b == "base" or b in swap or keep[b] == c, b
    return items, {"swapped_from_r2": by_block(swapped), "dropped": len(drop), "dropped_by_source": dict(Counter(
        it["source"] for it in h3 if it["id"] in drop)), "added_by_block": by_block(added), "by_block": by_block(items)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h3", default="data/mayaz_v2_17m/train_h3.jsonl")
    ap.add_argument("--r2", default="data/mayaz_v2_17m/train_r2.jsonl")
    ap.add_argument("--probs", default="data/interim/dualteacher/teacher_probs.jsonl")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--out", default="data/mayaz_v2_17m")
    ap.add_argument("--swap", nargs="*", default=[])
    ap.add_argument("--swap-grows", action="store_true")
    ap.add_argument("--arms", nargs="+", default=["gold", "kd"])
    ap.add_argument("--tag", default="r4")
    a = ap.parse_args()
    load = lambda p: [json.loads(x) for x in open(ROOT / p) if x.strip()]  # noqa: E731
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()  # noqa: E731
    items, mix = assemble(load(a.h3), load(a.r2), tuple(a.swap), a.swap_grows)
    ids = {it["id"] for it in items}
    probs = {(r := json.loads(x))["id"]: r for x in open(ROOT / a.probs) if x.strip()}
    probs = {i: p for i, p in probs.items() if i in ids}
    man = {"h3": a.h3, "h3_sha256": sha(a.h3), "r2": a.r2, "r2_sha256": sha(a.r2), "probs_sha256": sha(a.probs),
           "alpha": a.alpha, "margin": a.margin, "teacher_items": len(probs), "mix": mix, "arms": {}}
    for mode in a.arms:
        out, st = genb.build(items, probs, mode, a.alpha, a.margin)
        p = ROOT / a.out / f"train_{a.tag}_{mode}.jsonl"
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
        arm = {**st, "file": str(p.relative_to(ROOT)), "sha256": sha(p.relative_to(ROOT)),
               "relabel_profile": genb._profile(out)}
        man["arms"][mode] = arm
        (ROOT / a.out / f"report_train_{a.tag}_{mode}.json").write_text(json.dumps({
            "file": arm["file"], "sha256": arm["sha256"], "built_from": a.h3, "built_from_sha256": man["h3_sha256"],
            "added_from": a.r2, "added_from_sha256": man["r2_sha256"], "teacher_probs_sha256": man["probs_sha256"],
            "alpha": a.alpha, "margin": a.margin, **mix, "changed": st["changed"],
            "changed_by_block": st["changed_by_block"], "relabel_profile": arm["relabel_profile"],
            "note": "train_h3 with every non-base block intact (PAWS 3,177) except the swapped ones, plus train_r2's "
                    "WANLI and HelpSteer2; V1 base gives up as many choice/score rows (scripts/build_genb2_mix.py)"},
            indent=1))
    (ROOT / a.out / f"train_{a.tag}.manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
