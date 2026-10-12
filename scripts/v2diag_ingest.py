"""V2 diagnostic suite, job K0 (Kaggle CPU): download, normalise, split 50/50, build self-built suites, scan overlap.

Usage: python scripts/v2diag_ingest.py --data MAYAZ_V1_DIR --out OUT [--work TMP]
Writes OUT/diagnose/<benchmark>.jsonl, OUT/sealed/<benchmark>.jsonl (salt mayaz-v2-sealed-2026-10, by group),
OUT/suites/{noise,ood,order}.jsonl (self-built, no sealed half), OUT/manifest.json (pinned revisions, raw-file
sha256, counts and sha256 of both halves) and OUT/contamination.json (diagnose half only; ids + counts).
The sealed half is written here once and never read again by any MayaZ code (mayaz.diag.split.assert_not_sealed).
decision-models-under-pressure (gazelle93; dataset v3, CC BY-SA 4.0) is used under private-evaluation-only terms:
no training or tuning on it, no redistribution, aggregate metrics only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from mayaz.diag import benchmarks as B
from mayaz.diag.split import SALT, file_sha256, write_halves
from mayaz.diag.suites import noise_suite, ood_suite, order_suite
from mayaz.gen.filter import _grams
from mayaz.text import state_text

LABEL = "Self-run diagnose half, unofficial"
HF = {  # repo, revision, files
    "fast_decisions": ("fastino/fast-decisions", "35afb79a0f611a1db44380e855ac2a821b0a4da1", None),
    "paws": ("google-research-datasets/paws", "161ece9501cf0a11f3e48bd356eaa82de46d6a09",
             ["labeled_final/test-00000-of-00001.parquet"]),
    "condaqa": ("lasha-nlp/CONDAQA", "3c9caa2f2f6960711e7f4d2e800581def2b6c183", ["test.json"]),
    "prompt_injections": ("deepset/prompt-injections", "4f61ecb038e9c3fb77e21034b22511b523772cdd",
                          ["data/test-00000-of-00001-701d16158af87368.parquet"]),
}
CONTRACT = ("kiddothe2b/contract-nli", "refs/convert/parquet", "contractnli_b/test/0000.parquet")
PRESSURE = ("https://github.com/gazelle93/decision-models-under-pressure.git",
            "21820dc8b455e37aebaf5a83122233b6e564c109")
FD_CONFIGS = ("agent_handoff", "banking_intent", "benefits_request", "clinic_request", "document_type",
              "email_triage", "news_topic", "paper_field", "product_feedback", "restaurant_review", "review_sentiment",
              "screen_tags", "sports_recap", "support_intent", "support_topic", "ticket_route", "travel_request")


def log(msg: str) -> None:
    print(f"[{LABEL}] {msg}", flush=True)


def jsonl_or_json(path: Path) -> list[dict]:
    text = path.read_text()
    try:
        d = json.loads(text)
        return d if isinstance(d, list) else d.get("data", [d])
    except json.JSONDecodeError:
        return [json.loads(x) for x in text.splitlines() if x.strip()]


def parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def download(raw: dict) -> dict[str, list[dict]]:
    from huggingface_hub import HfApi, hf_hub_download
    rows = {}
    repo, rev, _ = HF["fast_decisions"]
    fd = []
    for c in FD_CONFIGS:
        p = Path(hf_hub_download(repo, f"{c}.jsonl", repo_type="dataset", revision=rev))
        raw[f"fast_decisions/{c}.jsonl"] = {"repo": repo, "revision": rev, "sha256": file_sha256(p)}
        fd += [(c, i, r) for i, r in enumerate(jsonl_or_json(p))]
    rows["fast_decisions"] = fd
    for name in ("paws", "condaqa", "prompt_injections"):
        repo, rev, files = HF[name]
        p = Path(hf_hub_download(repo, files[0], repo_type="dataset", revision=rev))
        raw[f"{name}/{files[0]}"] = {"repo": repo, "revision": rev, "sha256": file_sha256(p)}
        rows[name] = parquet_rows(p) if p.suffix == ".parquet" else jsonl_or_json(p)
    repo, ref, f = CONTRACT
    sha = HfApi().dataset_info(repo, revision=ref).sha
    p = Path(hf_hub_download(repo, f, repo_type="dataset", revision=sha))
    raw[f"contract_nli/{f}"] = {"repo": repo, "revision": sha, "sha256": file_sha256(p)}
    rows["contract_nli"] = parquet_rows(p)
    return rows


def pressure_rows(work: Path, raw: dict) -> list[dict]:
    url, sha = PRESSURE
    d = work / "pressure"
    if not d.exists():
        subprocess.run(["git", "clone", "-q", url, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "checkout", "-q", sha], check=True)
    p = d / "dataset/v3/items.jsonl"
    raw["pressure/dataset/v3/items.jsonl"] = {"repo": url, "revision": sha, "sha256": file_sha256(p),
                                              "licence": "CC BY-SA 4.0 (dataset v3 README); private evaluation only"}
    return [json.loads(x) for x in open(p)]


def contamination(out: Path, data: Path) -> dict:
    """Word-5-gram overlap of every diagnose / suite item state with every MayaZ V1 text (train, calib, test, eval)."""
    items = {}
    for p in sorted((out / "diagnose").glob("*.jsonl")):
        for line in open(p):
            it = json.loads(line)
            items[it["id"]] = (it["benchmark"], _grams(state_text(it["state"])))
    index = defaultdict(set)
    for i, (_, g) in items.items():
        for x in g:
            index[x].add(i)
    best_j, best_c = defaultdict(float), defaultdict(float)
    files = [*data.glob("*.jsonl"), *(data / "eval").glob("*.jsonl")]
    for p in files:
        for line in open(p):
            r = json.loads(line)
            g = _grams(state_text(r["state"]))
            for i, c in Counter(i for x in g for i in index.get(x, ())).items():
                gi = items[i][1]
                best_j[i] = max(best_j[i], c / len(g | gi))
                best_c[i] = max(best_c[i], c / len(gi))
    flagged = sorted(i for i in items if best_j[i] >= 0.3 or best_c[i] >= 0.5)
    by = Counter(items[i][0] for i in flagged)
    total = Counter(b for b, _ in items.values())
    return {"label": LABEL, "rule": "flag if word-5-gram Jaccard >= 0.3 or >= 50% of the item's 5-grams appear in one "
            "MayaZ V1 text (train / calib / test / eval)", "corpus_files": [p.name for p in files],
            "by_benchmark": {b: {"diagnose_items": total[b], "flagged": by[b]} for b in sorted(total)},
            "flagged_ids": flagged}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/kaggle/temp/v2diag")
    a = ap.parse_args()
    out, data, work = Path(a.out), Path(a.data), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    raw: dict = {}
    rows = download(raw)
    rows["pressure"] = pressure_rows(work, raw)
    items = {
        "fast_decisions": [x for c, i, r in rows["fast_decisions"] for x in B.fast_decisions(c, i, r)],
        "paws": [B.paws(r) for r in rows["paws"]],
        "condaqa": [x for r in rows["condaqa"] if (x := B.condaqa(r))],
        "contract_nli": [B.contract_nli(i, r) for i, r in enumerate(rows["contract_nli"])],
        "pressure": [x for r in rows["pressure"] for x in B.pressure(r)],
        "prompt_injections": [x for i, r in enumerate(rows["prompt_injections"]) for x in B.prompt_injection(i, r)],
    }
    skipped = {"condaqa_span_answers": sum(r["label"] not in B.CONDAQA_LABELS for r in rows["condaqa"])}
    log(f"skipped: {skipped}")
    halves = {}
    for b, xs in items.items():
        ids = [x["id"] for x in xs]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{b}: duplicate item ids")
        halves[b] = write_halves(b, xs, out)
        n = {h: halves[b][h]["items"] for h in ("diagnose", "sealed")}
        log(f"{b}: {len(xs)} items -> diagnose {n['diagnose']} / sealed {n['sealed']}")
    test = [json.loads(x) for x in open(data / "test.jsonl")]
    fd_diag = [json.loads(x) for x in open(out / "diagnose" / "fast_decisions.jsonl")]
    suites = {"noise": noise_suite(test, 300), "ood": ood_suite(test, 200),
              "order": order_suite(test, 300, "mayaz-test") + order_suite(fd_diag, 300, "fast-decisions")}
    (out / "suites").mkdir(exist_ok=True)
    suite_info = {}
    for s, xs in suites.items():
        p = out / "suites" / f"{s}.jsonl"
        with open(p, "w") as f:
            for it in xs:
                f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
        suite_info[s] = {"items": len(xs), "sha256": file_sha256(p)}
        log(f"suite {s}: {len(xs)} items")
    cont = contamination(out, data)
    (out / "contamination.json").write_text(json.dumps(cont, indent=1))
    log(f"contamination: {json.dumps(cont['by_benchmark'])}")
    manifest = {"label": LABEL, "salt": SALT, "raw_files": raw, "halves": halves, "suites": suite_info,
                "skipped": skipped,
                "private_use_only": ["pressure", "contract_nli"],
                "notes": {"pressure": "gazelle93/decision-models-under-pressure dataset v3 (CC BY-SA 4.0): private "
                                      "evaluation only, no training or tuning, aggregate metrics only",
                          "contract_nli": "CC BY-NC-SA 4.0: private evaluation only",
                          "prompt_injections": "test split only; its train split is a V1 training source"}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log("K0 done")


if __name__ == "__main__":
    main()
