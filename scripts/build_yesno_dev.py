"""The yes/no dev set (engineer decision 2026-10-19): about 1,500 noul items for the yes/no contrast, whose 350-item
proxy reading has a minimum detectable effect of about 7.5-8 pt (judged_g13/g14). Runs on a Kaggle CPU kernel only
(engineer rule 2026-10-19: no dataset builds on the local machine; kaggle/cpujob).

Usage: python scripts/build_yesno_dev.py --jevbench DIR [--out data/yesno_dev] [--n 1500] [--seed 0]
Families and sources are the proxy's yes/no families, so the reading is the same metric on more items:
  fact      BoolQ validation rows not in V1 eval              (build_proxy_dev.fact)
  adequacy  HelpSteer2 validation, helpfulness >= 3 vs <= 1   (build_proxy_dev.adequacy)
- disjoint from the proxy dev set by item and by group (a HelpSteer2 prompt or BoolQ passage in the proxy never
  enters), so a run's yes/no dev reading is independent of its proxy reading;
- exact state overlap removed against V1 (train, calib, calib-dev, calib-holdout keys only, test, eval), V2 calib-dev,
  train_h3 (what g10-m1 trained on), train_r6_kd (what g14 / Gen C train on), the Gate 1 suites, the proxy dev set and
  JevBench public items; MinHash near-duplicates (Jaccard >= 0.6) against all of them except calib-holdout, whose
  texts are never kept in memory (Fable Q8: the proxy build scanned calib and JevBench only);
- one item per normalised state across both families (Fable Q8), then the families are filled to `--n` in the
  ratio of their eligible pools, each in a salted order;
- halves A/B by group hash, as the proxy, so scripts/proxy_eval.py scores it unchanged (--prefix yesno_dev).
Writes OUT/yesno_dev_{A,B}.jsonl and OUT/manifest.json (aggregates, revisions, sha256, per-set overlap counts).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mayaz.data.dedupe import exact_key, minhash_signature, normalize
from mayaz.data.schema import validate_item
from mayaz.text import state_text

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_proxy_dev", ROOT / "scripts/build_proxy_dev.py")
bpd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bpd)

SALT = "mayaz-v2-yesno-2026-10"
FAMILIES = ("fact", "adequacy")
NEAR_DUP = bpd.NEAR_DUP


def protected_sets(jevbench: Path) -> dict[str, Path | list[Path]]:
    """Every set the yes/no dev set may not overlap, by name (the manifest reports overlaps per name)."""
    v1, v2 = ROOT / "data/mayaz_v1", ROOT / "data/mayaz_v2_17m"
    return {"v1_train": v1 / "train.jsonl", "v1_calib": v1 / "calib.jsonl", "v1_calib_dev": v1 / "calib_dev.jsonl",
            "v1_calib_holdout": v1 / "calib_holdout.jsonl", "v1_test": v1 / "test.jsonl",
            "v1_eval": sorted((v1 / "eval").glob("*.jsonl")), "v2_calib_dev": v2 / "calib_dev.jsonl",
            "train_h3": v2 / "train_h3.jsonl", "train_r6_kd": v2 / "train_r6_kd.jsonl",
            "gate1": sorted((ROOT / "data/gate1/suites").glob("*.jsonl")),
            "proxy_dev": [ROOT / "data/proxy_dev/proxy_dev_A.jsonl", ROOT / "data/proxy_dev/proxy_dev_B.jsonl"],
            "jevbench_public": sorted((jevbench / "datasets/public").glob("*.jsonl"))}


def _states(paths: Path | list[Path]):
    for p in paths if isinstance(paths, list) else [paths]:
        for x in open(p):
            if x.strip():
                r = json.loads(x)
                s = r["state"]
                yield state_text(s) if isinstance(s, (str, list)) else json.dumps(s)


def load_protected(sets: dict) -> tuple[dict[str, set[str]], dict[str, np.ndarray]]:
    """Exact keys per set, and MinHash signatures per set (none for calib-holdout: keys only, Phase 6 opens it)."""
    keys, sigs = {}, {}
    for name, paths in sets.items():
        ks, ss = set(), []
        for st in _states(paths):
            ks.add(exact_key(st, ""))
            if name != "v1_calib_holdout":
                ss.append(minhash_signature(st))
        keys[name] = ks
        if ss:
            sigs[name] = np.stack(ss)
    return keys, sigs


def select(pools: dict[str, list[dict]], n: int, proxy_ids: set[str], proxy_groups: set[str],
           keys: dict[str, set[str]], sigs: dict[str, np.ndarray]) -> tuple[list[dict], dict]:
    """Eligible items per family (salted order already applied), then a fill to n in the ratio of the eligible pools."""
    report, eligible, seen = {}, {}, set()
    for fam in FAMILIES:
        drop = Counter()
        kept = []
        for it in pools[fam]:
            st = state_text(it["state"])
            if it["id"] in proxy_ids or it["group"] in proxy_groups:
                drop["in_proxy_dev"] += 1
                continue
            k = exact_key(st, "")
            hit = next((name for name, ks in keys.items() if k in ks), None)
            if hit:
                drop[f"exact:{hit}"] += 1
                continue
            norm = normalize(st)
            if norm in seen:
                drop["duplicate_state"] += 1
                continue
            if validate_item(it):
                drop["invalid"] += 1
                continue
            sig = minhash_signature(st)
            near = next((name for name, m in sigs.items() if float((m == sig).mean(1).max()) >= NEAR_DUP), None)
            if near:
                drop[f"near:{near}"] += 1
                continue
            seen.add(norm)
            kept.append(it)
        eligible[fam] = kept
        report[fam] = {"pool": len(pools[fam]), "eligible": len(kept), "dropped": dict(sorted(drop.items()))}
    total = sum(len(v) for v in eligible.values())
    take = {f: min(len(eligible[f]), round(n * len(eligible[f]) / total)) if total else 0 for f in FAMILIES}
    out = [it for f in FAMILIES for it in eligible[f][:take[f]]]
    for f in FAMILIES:
        report[f]["kept"] = take[f]
        report[f]["gold"] = dict(Counter(it["gold"] for it in eligible[f][:take[f]]))
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jevbench", required=True, help="JevBench checkout at the pinned sha (datasets/public)")
    ap.add_argument("--out", default=str(ROOT / "data/yesno_dev"))
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pools = {}
    for fam in FAMILIES:
        rng = random.Random(f"{SALT}|{a.seed}|{fam}")
        pool = {"fact": bpd.fact, "adequacy": bpd.adequacy}[fam](rng)
        rng.shuffle(pool)
        pools[fam] = pool
    proxy = [json.loads(x) for h in ("A", "B") for x in open(ROOT / f"data/proxy_dev/proxy_dev_{h}.jsonl")
             if x.strip()]
    sets = protected_sets(Path(a.jevbench))
    keys, sigs = load_protected(sets)
    items, fam_report = select(pools, a.n, {it["id"] for it in proxy}, {it["group"] for it in proxy}, keys, sigs)
    halves = defaultdict(list)
    for it in items:
        it["id"] = it["id"].replace("proxy/", "yesno/", 1)
        it["meta"]["set"] = "yesno_dev"
        h = "AB"[int(hashlib.sha256(f"{SALT}|{it['group']}".encode()).hexdigest(), 16) % 2]
        it["meta"]["half"] = h
        halves[h].append(it)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"label": "MayaZ V2 yes/no dev (aggregates only)", "salt": SALT, "seed": a.seed, "n": len(items),
              "licences": {k: bpd.LICENCES[k] for k in ("boolq", "helpsteer2")},
              "revisions": {h: bpd._rev(h) for h in ("google/boolq", "nvidia/HelpSteer2")},
              "protected_sets": {k: len(v) for k, v in keys.items()}, "near_dup_threshold": NEAR_DUP,
              "families": fam_report}
    for h, xs in sorted(halves.items()):
        p = out / f"yesno_dev_{h}.jsonl"
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs))
        report[f"half_{h}"] = {"n": len(xs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                               "by_family": dict(Counter(x["meta"]["family"] for x in xs)),
                               "by_gold": dict(Counter(x["gold"] for x in xs))}
    (out / "manifest.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("n", "families", "half_A", "half_B") if k in report}, indent=1))


if __name__ == "__main__":
    main()
