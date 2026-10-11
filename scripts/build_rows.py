"""Stage 1: raw parquet -> data/interim/rows/{train,eval}/<source>.jsonl + teacher_requests.jsonl + stats.json."""
from __future__ import annotations

import json
from pathlib import Path

from mayaz.data.pipeline import build

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "interim" / "rows"


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    train, evals, stats = build(ROOT / "data" / "raw", seed=0)
    for name, rows in train.items():
        write_jsonl(OUT / "train" / f"{name}.jsonl", (r.to_json() for r in rows))
    for name, rows in evals.items():
        write_jsonl(OUT / "eval" / f"{name}.jsonl", (r.to_json() for r in rows))
    requests = [r.to_json() for rows in train.values() for r in rows if r.gold_dist is None]
    write_jsonl(OUT / "teacher_requests.jsonl", requests)
    stats["_totals"] = {"train_rows": sum(len(v) for v in train.values()), "teacher_requests": len(requests),
                        "eval_rows": sum(len(v) for v in evals.values())}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
