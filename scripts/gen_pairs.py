"""V2.6: contrastive minimal pairs, local stages around the Kaggle generate / verify jobs.

  python scripts/gen_pairs.py stage    [--n-seeds 1500]   -> <work>/gen/requests.jsonl (Kaggle generate mode)
  python scripts/gen_pairs.py collect  --drafts RUN/<slug>_G.jsonl
        parse drafts, drop near-duplicates (MinHash 0.85) and anything near test / calib_dev / calib_holdout / eval
        (word-5-gram Jaccard >= 0.3; stops if > 5% of a source leaks; --drop-leaky drops that source instead),
        write <work>/gen/verify_requests.jsonl
        (blind pass A requests, intended label as "gold" only for bookkeeping; the prompt never shows it)
  python scripts/gen_pairs.py finalize --verified RUN/<slug>_A.jsonl --model <verifier id> [--out data/mayaz_v2]
        keep variants whose blind label equals the intended one with p >= 0.6, cap generated items at 25% of each
        (source, label) cell, write <out>/train_gen.jsonl and <work>/gen/report.json
Seeds are training rows only; calib and test rows are never seeds.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from mayaz.data.dedupe import cluster_near_duplicates
from mayaz.gen.filter import cap_per_cell, leakage_flags, verified
from mayaz.gen.pairs import generation_messages, parse_generation, select_seeds, to_item
from mayaz.relabel.requests import build_request

ROOT = Path(__file__).resolve().parents[1]
LEAK_STOP = 0.05


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p) if line.strip()]


def _write(p: Path, xs: list[dict]) -> None:
    with open(p, "w") as f:
        for x in xs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def stage(a, work: Path, gen: Path) -> None:
    recs = _jsonl(work / "label_issues.jsonl")
    rules = {}
    if a.pass_b and Path(a.pass_b).exists():
        for r in _jsonl(Path(a.pass_b)):
            js = [j["decision_rule"] for j in r["judgements"] if j.get("decision_rule")]
            if js:
                rules[r["row_id"]] = js[0]
    probes = {p["meta"]["row_id"]: p for p in _jsonl(work / "oof_probe.jsonl")}
    seeds = [s for s in select_seeds(recs, a.n_seeds)  # confusable must be one of the probe's rendered options
             if s["confusable"] in {o["key"] for o in probes[s["row_id"]]["options"]}]
    reqs, meta = [], []
    for i, s in enumerate(seeds):
        n = s["n_variants"]
        n_flip, n_keep = (4, 3) if n == 10 else (2, 2)
        msgs, letters = generation_messages(probes[s["row_id"]], s["confusable"], rules.get(s["row_id"], ""),
                                            n_flip, n_keep, n - n_flip - n_keep, persona=i)
        rid = f"{s['row_id']}|{i}"
        reqs.append({"row_id": rid, "messages": msgs})
        meta.append({"row_id": rid, "seed_row": s["row_id"], "letters": letters, "confusable": s["confusable"]})
    _write(gen / "requests.jsonl", reqs)
    _write(gen / "seeds.jsonl", meta)
    print(f"{len(reqs)} generation requests; by source {dict(Counter(s['source'] for s in seeds))}")


def collect(a, work: Path, gen: Path) -> None:
    seeds = {m["row_id"]: m for m in _jsonl(gen / "seeds.jsonl")}
    probes = {p["meta"]["row_id"]: p for p in _jsonl(work / "oof_probe.jsonl")}
    variants = []
    for d in _jsonl(Path(a.drafts)):
        m = seeds[d["row_id"]]
        for j, v in enumerate(parse_generation(d["text"], m["letters"])):
            variants.append({**v, "seed_row": m["seed_row"], "vid": f"{d['row_id']}|{j}"})
    n_parsed = len(variants)
    cl = cluster_near_duplicates([v["text"] for v in variants], 0.85)
    seen, uniq = set(), []
    for v, c in zip(variants, cl, strict=True):
        if c not in seen:
            seen.add(c)
            uniq.append(v)
    protected = []
    for name in ("test", "calib_dev", "calib_holdout"):
        protected += [x["state"] for x in _jsonl(ROOT / a.v1 / f"{name}.jsonl")]
    for p in sorted((ROOT / a.v1 / "eval").glob("*.jsonl")):
        protected += [x["state"] for x in _jsonl(p)]
    flags = leakage_flags([v["text"] for v in uniq], protected)
    leak = Counter()
    total = Counter()
    for v, f in zip(uniq, flags, strict=True):
        src = probes[v["seed_row"]]["source"]
        total[src] += 1
        leak[src] += f
    rates = {s: leak[s] / total[s] for s in total}
    bad = {s for s, r in rates.items() if r > LEAK_STOP}
    if bad and not a.drop_leaky:
        raise SystemExit(f"leakage above {LEAK_STOP:.0%} for {rates}; fix the generation prompt")
    kept = [v for v, f in zip(uniq, flags, strict=True) if not f and probes[v["seed_row"]]["source"] not in bad]
    kev = {t["row_id"]: t["probs"] for t in _jsonl(ROOT / a.teacher)}
    student = {r["row_id"]: dict(zip(r["keys"], r["pred"], strict=True))
               for r in _jsonl(ROOT / a.oof / "oof_rows.jsonl")}
    reqs = []
    for v in kept:
        p = probes[v["seed_row"]]
        probe = {**p, "state": v["text"], "gold": v["intended"], "meta": {**p["meta"], "row_id": v["vid"]}}
        reqs.append(build_request(probe, student.get(v["seed_row"]), kev.get(v["seed_row"])))
    _write(gen / "variants.jsonl", kept)
    _write(gen / "verify_requests.jsonl", reqs)
    print(json.dumps({"parsed": n_parsed, "after_dedupe": len(uniq), "leak_rate": rates,
                      "dropped_sources": sorted(bad), "to_verify": len(reqs)},
                     indent=1))


def finalize(a, work: Path, gen: Path) -> None:
    variants = {v["vid"]: v for v in _jsonl(gen / "variants.jsonl")}
    probes = {p["meta"]["row_id"]: p for p in _jsonl(work / "oof_probe.jsonl")}
    blind = {r["row_id"]: r["probs"] for r in _jsonl(Path(a.verified))}
    items, rejected = [], Counter()
    for i, (vid, v) in enumerate(sorted(variants.items())):
        p = blind.get(vid)
        if p is None:
            rejected["not_scored"] += 1
        elif not verified(p, v["intended"]):
            rejected["verifier_disagrees"] += 1
        else:
            items.append(to_item(probes[v["seed_row"]], v, p, i, a.model))
    cells = Counter((x["source"], x["gold"]) for x in _jsonl(ROOT / a.out / "train.jsonl"))
    capped = cap_per_cell(items, cells)
    out = ROOT / a.out
    _write(out / "train_gen.jsonl", capped)
    by = defaultdict(Counter)
    for x in capped:
        by[x["source"]][x["meta"]["gen"]["edit_type"]] += 1
    rep = {"variants": len(variants), "verified": len(items), "rejected": dict(rejected),
           "capped_out": len(items) - len(capped), "kept": len(capped),
           "by_source": {s: dict(c) for s, c in by.items()}}
    (gen / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stage", "collect", "finalize"])
    ap.add_argument("--work", default="data/mayaz_v2_work")
    ap.add_argument("--v1", default="data/mayaz_v1")
    ap.add_argument("--oof", default="runs/oof")
    ap.add_argument("--teacher", default="data/interim/teacher/full/teacher_full.jsonl")
    ap.add_argument("--pass-b", default=None, help="stage: pass B output, for decision rules")
    ap.add_argument("--n-seeds", type=int, default=1500)
    ap.add_argument("--drafts")
    ap.add_argument("--drop-leaky", action="store_true", help="collect: drop sources above the leak limit, not stop")
    ap.add_argument("--verified")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="data/mayaz_v2")
    a = ap.parse_args()
    work = ROOT / a.work
    gen = work / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    {"stage": stage, "collect": collect, "finalize": finalize}[a.stage](a, work, gen)


if __name__ == "__main__":
    main()
