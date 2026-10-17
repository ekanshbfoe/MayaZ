"""Phase 1b prep (CPU, in the kernel): the decontaminated external pool, the DeBERTa download, one pre-tokenisation.

Downloads the train splits of PAWS-Wiki, WANLI, MNLI and BoolQ at pinned revisions; their non-train splits are read
only for contamination keys. A pool row is dropped when any state segment matches exclusion_keys.txt (fold items and
every held-out set, built locally) or a non-train split. Fixed sizes in top-up order (job["pool"]); MNLI last.
Then tokenises every DeBERTa row once (pool, fold items, agreement suites) into WORK/tok/tokens.npz + rows.jsonl:
pair (state, question), longest_first truncation at job["max_len"], no padding (batches pad dynamically).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dt_lib  # noqa: E402

try:  # the kernel ships the shared modules flat next to this file; locally they live in mayaz.teachers
    from rows import TASK_KEYS, contaminated, render_external, segment_keys
except ImportError:
    from mayaz.teachers.rows import TASK_KEYS, contaminated, render_external, segment_keys

SALT = "mayaz-phase1b-pool-2026-10"
SRC = {  # source -> (repo, revision, train files, held-out files)
    "paws": ("google-research-datasets/paws", "161ece9501cf0a11f3e48bd356eaa82de46d6a09",
             ["labeled_final/train-00000-of-00001.parquet"],
             ["labeled_final/validation-00000-of-00001.parquet", "labeled_final/test-00000-of-00001.parquet"]),
    "wanli": ("alisawuffles/WANLI", "61c95318fd71c55b6ba355d76253254615f387ec", ["train.jsonl"], ["test.jsonl"]),
    "boolq": ("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5", ["data/train-00000-of-00001.parquet"],
              ["data/validation-00000-of-00001.parquet"]),
    "mnli": ("nyu-mll/multi_nli", "da70db2af9d09693783c3320c4249840212ee221", ["data/train-00000-of-00001.parquet"],
             ["data/validation_matched-00000-of-00001.parquet", "data/validation_mismatched-00000-of-00001.parquet"]),
}
TASK_ID = {"paws": 0, "boolq": 1, "nli": 2}


def log(msg: str) -> None:
    print(f"[prep_deberta {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read(path: str) -> list[dict]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    return [json.loads(x) for x in open(path) if x.strip()]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def build_pool(inp: Path, job: dict) -> tuple[list[dict], dict]:
    from huggingface_hub import hf_hub_download
    excl = set((inp / "exclusion_keys.txt").read_text().split())
    n0 = len(excl)
    raw = {}
    for src, (repo, rev, train, held) in SRC.items():
        for f in held:
            for r in _read(hf_hub_download(repo, f, repo_type="dataset", revision=rev)):
                x = render_external(src, r)
                if x:
                    excl |= segment_keys(x["state"])
        rows = []
        for f in train:
            for i, r in enumerate(_read(hf_hub_download(repo, f, repo_type="dataset", revision=rev))):
                x = render_external(src, r)
                if x:
                    rows.append({**x, "rid": f"{src}/train/{r.get('id', i)}"})
        raw[src] = rows
        log(f"{src}: {len(rows)} labelled train rows")
    pool, stats = dt_lib.select_pool(raw, excl, job["pool"], SALT, segment_keys)
    stats["exclusion_keys"] = {"local": n0, "with_non_train_splits": len(excl)}
    assert not any(contaminated(r["state"], excl) for r in pool)
    return pool, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    inp, work = Path(a.input), Path(a.work)
    job = json.loads((inp / "job.json").read_text())
    tok_dir = work / "tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pool, stats = build_pool(inp, job)
    (work / "pool_manifest.json").write_text(json.dumps(stats, indent=1))
    log(f"pool {stats['total']} rows (shortfall {stats['shortfall']}) in {time.time() - t0:.0f}s")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    d = job["deberta"]
    path = snapshot_download(d["repo"], revision=d["revision"], local_dir=job["deberta_dir"],
                             allow_patterns=["*.json", "*.model", "*.bin", "*.safetensors", "*.txt"])
    tok = AutoTokenizer.from_pretrained(path)
    slow = AutoTokenizer.from_pretrained(path, use_fast=False)  # the reference sentencepiece tokenizer
    rows = [{"id": r["rid"], "kind": "pool", "task": r["task"], "source": r["source"], "fold": -1,
             "state": r["state"], "question": r["question"], "label": r["label"]} for r in pool]
    rows += [{"id": r["id"], "kind": "item", "task": r["task"], "source": r["source"], "fold": r["fold"],
              "state": r["state"], "question": r["question"], "label": r["label"]}
             for r in _jsonl(inp / "items.jsonl") if "deberta" in r["teachers"]]
    for s in ("paws", "boolq"):
        rows += [{"id": r["id"], "kind": f"agree_{s}", "task": r["task"], "source": s, "fold": -2,
                  "state": r["state"], "question": r["question"], "label": r["label"]}
                 for r in _jsonl(inp / f"agree_{s}.jsonl")]
    probe = rows[::max(1, len(rows) // 1000)]
    args = {"truncation": "longest_first", "max_length": job["max_len"]}
    mism = sum(tok(r["state"], r["question"], **args)["input_ids"]
               != slow(r["state"], r["question"], **args)["input_ids"] for r in probe)
    log(f"fast vs sentencepiece tokenizer: {mism} mismatches on {len(probe)} rows")
    if mism:  # never train on a tokenisation the reference tokenizer disagrees with
        tok = slow
    enc = [tok(r["state"], r["question"], **args)["input_ids"] for r in rows] if mism else \
        tok([r["state"] for r in rows], [r["question"] for r in rows], **args)["input_ids"]
    (work / "tokenizer.json").write_text(json.dumps({"fast": not mism, "probe_mismatches": mism,
                                                      "probe_rows": len(probe)}))
    lens = np.array([len(x) for x in enc], np.int32)
    np.savez(tok_dir / "tokens.npz", ids=np.concatenate([np.asarray(x, np.int32) for x in enc]),
             offsets=np.r_[0, np.cumsum(lens)].astype(np.int64), lens=lens,
             task=np.array([TASK_ID[r["task"]] for r in rows], np.int8), label=np.array([r["label"] for r in rows]),
             fold=np.array([r["fold"] for r in rows], np.int8))
    (tok_dir / "rows.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("id", "kind", "task", "source", "fold")})
                                                + "\n" for r in rows))
    assert TASK_KEYS["nli"] == ["entailment", "neutral", "contradiction"]
    log(f"tokenised {len(rows)} rows: mean length {lens.mean():.1f}, p95 {np.percentile(lens, 95):.0f}, "
        f"at cap {(lens >= job['max_len']).mean():.3f}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
