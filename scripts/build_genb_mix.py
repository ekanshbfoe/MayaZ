"""Gen B training files (rev. 3 roadmap): the same 50k items as train_r2, only the targets of the relabel set change.

Usage: python scripts/build_genb_mix.py [--train data/mayaz_v2_17m/train_r2.jsonl]
           [--probs data/interim/dualteacher/teacher_probs.jsonl] [--alpha 0.5] [--margin 0.3]
           [--out data/mayaz_v2_17m]
- arm 1, gold (train_r3_gold.jsonl): base BoolQ items (V1 Kev targets) get smoothed gold like WANLI and HelpSteer2;
- arm 3, perm (train_r3_perm.jsonl, Fable S1 control): the kd arm with each teacher distribution moved to another
  item of the same task and gold label - same smoothing per task x gold, no item-level teacher knowledge;
- arm 2, kd (train_r3_kd.jsonl): every relabel item with a passing teacher (fit_dualteacher.py) gets the gold anchor
  target = alpha * onehot(gold) + (1 - alpha) * p_teacher, gold on top by `margin` (distil.kd_target, tau = 1); by
  the folding identity, soft-CE on it = alpha * CE(gold) + (1 - alpha) * CE(teacher). Items without a passing
  teacher keep the gold arm's target.
The noisy views of a changed base BoolQ item copy its new target; BoolQ views whose original is not in the mix get
smoothed gold in both arms. Asserted: identical ids and order, no other field
changes, and no target change outside WANLI, HelpSteer2 and base BoolQ (PAWS, applies, injection, OOD, MuSiQue and
the rest of V1 base keep theirs). Writes OUT/train_r3_{gold,kd,perm}.jsonl and OUT/train_r3.manifest.json (aggregates).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mayaz.data.v2mix import smoothed
from mayaz.train.distil import kd_target

ROOT = Path(__file__).resolve().parents[1]


def relabel_block(it: dict) -> bool:
    b = it["meta"]["block"]
    return b in ("wanli", "helpsteer2") or (b == "base" and it["source"] == "boolq")


def permute_probs(probs: dict[str, dict], gold: dict[str, str], salt: str = "mayaz-genb-perm-2026-10"
                  ) -> dict[str, dict]:
    """Control arm (Fable S1): each item gets the teacher distribution of another item with the same task and gold
    label, shuffled deterministically. Per task x gold the target distribution - hence the smoothing strength - is
    the KD arm's; the item-level teacher knowledge is gone."""
    groups: dict[tuple, list[str]] = {}
    for i in sorted(probs):
        groups.setdefault((probs[i].get("task"), gold[i]), []).append(i)
    out = {}
    for key, ids in groups.items():
        seed = int.from_bytes(hashlib.blake2b(f"{salt}|{key}".encode(), digest_size=8).digest(), "big")
        src = list(np.random.default_rng(seed).permutation(ids))
        for i, j in zip(ids, src, strict=True):
            out[i] = {**probs[j], "id": i, "teachers": ["permuted"], "w": None}
    return out


def build(items: list[dict], probs: dict[str, dict], mode: str, alpha: float = 0.5, margin: float = 0.3
          ) -> tuple[list[dict], dict]:
    assert mode in ("gold", "kd")
    by_id = {it["id"]: it for it in items}
    for i in probs:
        assert i in by_id and relabel_block(by_id[i]), f"teacher target for a gold-only item: {i}"
    new: dict[str, dict] = {}
    for it in items:
        if not relabel_block(it):
            continue
        keys = [o["key"] for o in it["options"]]
        t, meta = None, None
        if mode == "kd" and it["id"] in probs:
            pr = probs[it["id"]]
            assert sorted(pr["keys"]) == sorted(keys), it["id"]
            p = dict(zip(pr["keys"], pr["p"], strict=True))
            g = keys.index(it["gold"])
            onehot = np.eye(len(keys))[g]
            v = kd_target(onehot, np.log(np.clip([p[k] for k in keys], 1e-9, 1)), g, alpha, 1.0, margin)
            t = {k: float(x) for k, x in zip(keys, v, strict=True)}
            meta = {"label_source": "gold_kd_dual", "kd": {"alpha": alpha, "tau": 1.0, "margin": margin,
                                                           "teachers": pr.get("teachers"), "w": pr.get("w")}}
        elif it["meta"]["block"] == "base":  # BoolQ: V1 Kev target -> smoothed gold
            t, meta = smoothed(keys, it["gold"]), {"label_source": "gold_v2"}
        if t is not None:
            new[it["id"]] = {"target": t, "meta": meta}
    out, changed = [], Counter()
    for it in items:
        src = it["id"] if it["id"] in new else None
        cg = it["meta"].get("cgroup", "")
        if src is None and it["meta"]["block"] == "noise" and cg.startswith("noise|") and cg[6:] in new:
            src = cg[6:]
        if (src is None and it["meta"]["block"] == "noise" and it["source"] == "boolq"
                and cg.startswith("noise|") and cg[6:] not in by_id):  # orphan view: Kev target -> smoothed gold
            keys = [o["key"] for o in it["options"]]
            new[it["id"]] = {"target": smoothed(keys, it["gold"]), "meta": {"label_source": "gold_v2"}}
            src = it["id"]
        if src is None:
            out.append(it)
            continue
        m = {k: v for k, v in it["meta"].items() if k != "kd"}
        out.append({**it, "target": new[src]["target"], "meta": {**m, **new[src]["meta"]}})
        changed[it["meta"]["block"]] += 1
    assert [x["id"] for x in out] == [x["id"] for x in items]
    for a, b in zip(items, out, strict=True):
        assert {k: v for k, v in a.items() if k not in ("target", "meta")} == \
            {k: v for k, v in b.items() if k not in ("target", "meta")}, a["id"]
    return out, {"changed": sum(changed.values()), "changed_by_block": dict(changed)}


def _profile(items: list[dict]) -> dict:
    sel = [it for it in items if relabel_block(it) or (it["meta"]["block"] == "noise" and it["source"] == "boolq")]
    gold_p = [it["target"][it["gold"]] for it in sel]
    yes = [it["target"]["true"] for it in sel if it["type"] == "noul"]
    return {"n": len(sel), "mean_gold_mass": round(float(np.mean(gold_p)), 4),
            "min_gold_mass": round(float(np.min(gold_p)), 4), "mean_yes_mass_noul": round(float(np.mean(yes)), 4),
            "label_source": dict(Counter(it["meta"]["label_source"] for it in sel))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/mayaz_v2_17m/train_r2.jsonl")
    ap.add_argument("--probs", default="data/interim/dualteacher/teacher_probs.jsonl")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--out", default="data/mayaz_v2_17m")
    a = ap.parse_args()
    train = ROOT / a.train
    items = [json.loads(x) for x in open(train) if x.strip()]
    probs = {(r := json.loads(x))["id"]: r for x in open(ROOT / a.probs) if x.strip()}
    man = {"train": a.train, "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
           "probs_sha256": hashlib.sha256((ROOT / a.probs).read_bytes()).hexdigest(), "alpha": a.alpha,
           "margin": a.margin, "teacher_items": len(probs), "arms": {}}
    gold = {it["id"]: it["gold"] for it in items}
    perm = permute_probs({i: p for i, p in probs.items() if i in gold}, gold)
    for mode, pr in (("gold", probs), ("kd", probs), ("perm", perm)):
        out, st = build(items, pr, "kd" if mode == "perm" else mode, a.alpha, a.margin)
        p = ROOT / a.out / f"train_r3_{mode}.jsonl"
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
        man["arms"][mode] = {**st, "file": str(p.relative_to(ROOT)),
                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "relabel_profile": _profile(out)}
    (ROOT / a.out / "train_r3.manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
