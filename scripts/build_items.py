"""Stage 2: rows + teacher labels -> validated, split items + REPORT.md.

Usage: python scripts/build_items.py --out data/mayaz_v1 [--teacher data/interim/teacher/*.jsonl] [--pilot]
--pilot keeps only teacher-labelled rows (plus typed_decisions) and skips the size gates.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from mayaz.data.pipeline import assemble_items
from mayaz.data.report import gold_is_longest, gold_position, normalized_entropy, rendered_length
from mayaz.data.schema import validate_item
from mayaz.data.sources import Row
from mayaz.eval.metrics import BUCKETS

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "data/interim/rows"
MAX_LEN = 512


def load_rows() -> dict[str, list[Row]]:
    out = {}
    for p in sorted((ROWS / "train").glob("*.jsonl")):
        out[p.stem] = [Row(**json.loads(line)) for line in p.open()]
    return out


def load_teacher(patterns: list[str]) -> dict[str, dict]:
    t = {}
    for pat in patterns:
        for p in glob.glob(str(ROOT / pat) if not Path(pat).is_absolute() else pat):
            for line in open(p):
                r = json.loads(line)
                t[r["row_id"]] = r["probs"]
    return t


def table(counter: dict, cols: list[str]) -> str:
    lines = ["| " + " | ".join(["", *cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for k, row in counter.items():
        lines.append("| " + " | ".join([str(k), *[str(row.get(c, 0)) for c in cols]]) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mayaz_v1")
    ap.add_argument("--teacher", nargs="*", default=["data/interim/teacher/*.jsonl"])
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    teacher = load_teacher(a.teacher)
    if a.pilot:
        rows = {n: [x for x in rs if x.gold_dist is not None or x.row_id in teacher] for n, rs in rows.items()}
    splits, stats = assemble_items(rows, teacher, seed=0)

    errors = [(it["id"], e) for items in splits.values() for it in items for e in validate_item(it)]
    if errors:
        raise SystemExit(f"{len(errors)} invalid items, first: {errors[:5]}")
    for name, items in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    if not a.pilot:
        shutil.copytree(ROWS / "eval", out / "eval", dirs_exist_ok=True)

    tok = Tokenizer.from_file(str(ROOT / "data/raw/tokenizer/tokenizer.json"))
    cache: dict[str, int] = {}

    def count(s: str) -> int:
        if s not in cache:
            cache[s] = len(tok.encode(s, add_special_tokens=False).ids)
        return cache[s]

    allitems = [it for items in splits.values() for it in items]
    by_bucket = {s: Counter(it["meta"]["bucket"] for it in items) for s, items in splits.items()}
    by_type = {s: Counter(it["type"] for it in items) for s, items in splits.items()}
    by_source = defaultdict(Counter)
    for s, items in splits.items():
        for it in items:
            by_source[it["source"]][s] += 1
    lengths = [rendered_length(it, count) for it in allitems]
    ent = [normalized_entropy(it) for it in allitems]
    ent_hist = Counter(min(int(e * 10), 9) for e in ent)
    pos = [gold_position(it) for it in allitems]
    longest = sum(gold_is_longest(it) for it in allitems) / len(allitems)
    label_src = Counter(it["meta"]["label_source"] for it in allitems)

    labelled = {n: s for n, s in stats.items() if n != "typed_decisions"}
    n_lab = sum(s["rows"] - s["missing_teacher"] for s in labelled.values())
    overall_dispute = sum(s["disputed"] for s in labelled.values()) / max(n_lab, 1)
    gates = {
        "items_total": len(allitems),
        "min_items_per_bucket": min(sum(by_bucket[s][b] for s in splits) for b in BUCKETS),
        "min_calib_items_per_bucket": min(by_bucket["calib"][b] for b in BUCKETS),
        "teacher_gold_disagreement": round(overall_dispute, 4),
        "truncated_at_512": sum(n > MAX_LEN for n in lengths),
    }
    if not a.pilot:
        gates["pass"] = (47_500 <= gates["items_total"] <= 52_500 and gates["min_items_per_bucket"] >= 2000
                         and gates["min_calib_items_per_bucket"] >= 100)
    report = {"gates": gates, "per_source": stats, "label_source": label_src, "by_bucket": by_bucket,
              "by_type": by_type, "entropy_hist": dict(sorted(ent_hist.items())),
              "gold_position_mean": statistics.mean(pos), "gold_is_longest_rate": longest,
              "rendered_tokens": {"p50": statistics.median(lengths), "p95": sorted(lengths)[int(0.95 * len(lengths))],
                                  "max": max(lengths)}}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=dict))

    md = [f"# MayaZ dataset report ({a.out}{' — pilot' if a.pilot else ''})", "", "## Gates", "",
          table({k: {"value": v} for k, v in gates.items()}, ["value"]), "",
          "## Items per source and split", "", table(dict(sorted(by_source.items())), ["train", "calib", "test"]),
          "", "## Items per bucket", "", table(by_bucket, list(BUCKETS)), "",
          "## Items per type", "", table(by_type, ["choice", "score", "noul"]), "",
          "## Teacher agreement per source", "",
          table({n: {"rows": s["rows"], "missing_teacher": s["missing_teacher"], "disputed": s["disputed"],
                     "disputed_rate": round(s["disputed_rate"], 3)} for n, s in stats.items()},
                ["rows", "missing_teacher", "disputed", "disputed_rate"]), "",
          "## Distribution checks", "",
          f"- Label source: {dict(label_src)}",
          f"- Normalised target entropy histogram (tenths): {dict(sorted(ent_hist.items()))}",
          f"- Mean normalised gold position: {statistics.mean(pos):.3f} (0.5 = uniform)",
          f"- Gold option is the uniquely longest: {longest:.3f}",
          f"- Rendered tokens: p50 {report['rendered_tokens']['p50']}, p95 {report['rendered_tokens']['p95']}, "
          f"max {report['rendered_tokens']['max']}; over {MAX_LEN}: {gates['truncated_at_512']}", ""]
    (out / "REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
