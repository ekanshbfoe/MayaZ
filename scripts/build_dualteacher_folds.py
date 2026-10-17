"""Phase 1b (rev. 3 roadmap, engineer decision 2026-10-17): teacher rows, 5 cross-fitting folds and exclusion keys.

Usage: python scripts/build_dualteacher_folds.py [--train data/mayaz_v2_17m/train_r2.jsonl]
           [--out data/interim/dualteacher] [--jevbench /home/red/jevbench-src]
Rows (one per train_r2 item, mayaz.teachers.rows rendering; label = index into the task's keys):
- WANLI (task nli) and base BoolQ (task boolq): relabelled; DeBERTa cross-fit, BoolQ also Qwen;
- HelpSteer2 (task hs2): relabelled by Qwen only;
- PAWS (task paws): trains DeBERTa and is never relabelled (human-gold block, teacher-eval only).
Folds: by group (views of one row stay together), stratified by task x gold, salted hash order within each stratum.
Writes OUT/items.jsonl, OUT/agree_paws.jsonl (Gate 1 PAWS suite), OUT/agree_boolq.jsonl (V1 BoolQ eval),
OUT/exclusion_keys.txt (segment keys of every fold item and every held-out set: Gate 1 suites, proxy dev, V1 calib /
test / eval, V2 calib-dev, JevBench public) and OUT/manifest.json (counts and input sha256s). The kernel drops any
external teacher-training row that shares a segment with these, and adds the non-train splits of its own sources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from mayaz.teachers.rows import TASK_KEYS, segment_keys
from mayaz.text import state_text

ROOT = Path(__file__).resolve().parents[1]
SALT = "mayaz-phase1b-2026-10"
K = 5
TASK_KEYS_ALL = {**TASK_KEYS, "hs2": ["true", "false"]}


def _plan(it: dict) -> tuple[str, list[str], bool] | None:
    block, src = it["meta"]["block"], it["source"]
    if block == "wanli":
        return "nli", ["deberta"], True
    if block == "helpsteer2":
        return "hs2", ["qwen"], True
    if block == "base" and src == "boolq":
        return "boolq", ["deberta", "qwen"], True
    if block == "paws":
        return "paws", ["deberta"], False
    return None


def teacher_rows(items: list[dict]) -> list[dict]:
    out = []
    for it in items:
        p = _plan(it)
        if p is None:
            continue
        task, teachers, relabel = p
        out.append({"id": it["id"], "group": it["group"], "block": it["meta"]["block"], "source": it["source"],
                    "task": task, "teachers": teachers, "relabel": relabel, "state": state_text(it["state"]),
                    "question": it["question"], "keys": TASK_KEYS_ALL[task],
                    "label": TASK_KEYS_ALL[task].index(it["gold"])})
    return out


def assign_folds(rows: list[dict], k: int = K, salt: str = SALT) -> dict[str, int]:
    first = {}
    for r in rows:
        first.setdefault(r["group"], r)
    strata = defaultdict(list)
    for g, r in first.items():
        strata[(r["task"], r["label"])].append(g)
    fold = {}
    for gs in strata.values():
        for i, g in enumerate(sorted(gs, key=lambda g: hashlib.blake2b(f"{salt}|{g}".encode()).hexdigest())):
            fold[g] = i % k
    for r in rows:
        r["fold"] = fold[r["group"]]
    return fold


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def _agree(path: Path, task: str) -> list[dict]:
    return [{"id": it.get("id") or it["row_id"], "task": task, "state": state_text(it["state"]),
             "question": it["question"], "keys": TASK_KEYS_ALL[task], "label": TASK_KEYS_ALL[task].index(it["gold"])}
            for it in _jsonl(path)]


def held_out_files(jevbench: Path) -> list[Path]:
    v1 = ROOT / "data/mayaz_v1"
    return [*sorted((ROOT / "data/gate1/suites").glob("*.jsonl")), *sorted((ROOT / "data/proxy_dev").glob("*.jsonl")),
            v1 / "calib.jsonl", v1 / "test.jsonl", *sorted((v1 / "eval").glob("*.jsonl")),
            ROOT / "data/mayaz_v2_17m/calib_dev.jsonl", *sorted((jevbench / "datasets/public").glob("*.jsonl"))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/mayaz_v2_17m/train_r2.jsonl")
    ap.add_argument("--out", default="data/interim/dualteacher")
    ap.add_argument("--jevbench", default="/home/red/jevbench-src")
    a = ap.parse_args()
    train = ROOT / a.train
    rows = teacher_rows(_jsonl(train))
    assign_folds(rows)
    agree = {"paws": _agree(ROOT / "data/gate1/suites/paws.jsonl", "paws"),
             "boolq": _agree(ROOT / "data/mayaz_v1/eval/boolq.jsonl", "boolq")}
    keys = set()
    for r in rows:
        keys |= segment_keys(r["state"])
    held = held_out_files(Path(a.jevbench))
    for p in held:
        for it in _jsonl(p):
            keys |= segment_keys(state_text(it["state"]))
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for t, xs in agree.items():
        (out / f"agree_{t}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in xs))
    (out / "exclusion_keys.txt").write_text("".join(k + "\n" for k in sorted(keys)))
    sha = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in [train, *held]}
    tf, tl = Counter((r["task"], r["fold"]) for r in rows), Counter((r["task"], r["label"]) for r in rows)
    man = {"salt": SALT, "k": K, "rows": len(rows),
           "by_task_fold": {f"{t}/{f}": n for (t, f), n in sorted(tf.items())},
           "by_task_label": {f"{t}/{lab}": n for (t, lab), n in sorted(tl.items())},
           "groups": len({r["group"] for r in rows}), "relabel": sum(r["relabel"] for r in rows),
           "agree": {t: len(x) for t, x in agree.items()}, "exclusion_keys": len(keys), "inputs_sha256": sha}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "inputs_sha256"}, indent=1))


if __name__ == "__main__":
    main()
