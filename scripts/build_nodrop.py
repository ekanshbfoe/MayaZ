"""g20 / engineer decision 2026-10-25 (Fable post-g19 section 6): the no-drop mix - train_r8_pawspair with the 3,800
train_h3 base items that r4 dropped to make room for WANLI and HelpSteer2 put back. Runs on a Kaggle CPU kernel only
(engineer rule 2026-10-19; kaggle/cpujob, job "nodrop").

Usage: python scripts/build_nodrop.py --train data/mayaz_v2_17m/train_r8_pawspair.jsonl \
           --h3 data/mayaz_v2_17m/train_h3.jsonl --out DIR
The restored items are h3's base items whose id is absent from the training file, with h3's targets (r4 relabelled
only base BoolQ, none of which was dropped). Lines are copied as raw bytes - the training file's lines first, in
order, then the restored h3 lines in h3 order - so every r8 line is byte-identical on disk, not only after parsing
(Fable G19-5a). The count and the per-source split must equal r4's manifest (DROPPED); anything else fails the build.
Writes DIR/train_r9_nodrop.jsonl and DIR/report_train_r9_nodrop.json (aggregates only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

# data/mayaz_v2_17m/train_r4.manifest.json mix.dropped_by_source
DROPPED = {"amazon_reviews": 645, "banking77": 400, "cfpb": 258, "clinc150": 322, "dbpedia14": 232,
           "go_emotions": 299, "massive": 357, "snli": 634, "typed_decisions": 653}


def restore(train_lines: list[bytes], h3_lines: list[bytes], expect: dict[str, int] | None = DROPPED
            ) -> tuple[list[bytes], dict]:
    """train_lines plus the h3 base lines whose id the training file lacks; checked against expect by source."""
    have = {json.loads(x)["id"] for x in train_lines}
    back = []
    for x in h3_lines:
        it = json.loads(x)
        if it["meta"].get("block") == "base" and it["id"] not in have:
            back.append((x, it["source"]))
    by_source = dict(sorted(Counter(s for _, s in back).items()))
    if expect is not None and by_source != expect:
        raise ValueError(f"restored {by_source} != r4's dropped {expect}")
    return train_lines + [x for x, _ in back], {"restored": len(back), "restored_by_source": by_source}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _lines(p: Path) -> list[bytes]:
    with open(p, "rb") as f:
        return [x if x.endswith(b"\n") else x + b"\n" for x in f if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--h3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, h3, out = Path(a.train), Path(a.h3), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines, info = restore(_lines(src), _lines(h3))
    dst = out / "train_r9_nodrop.jsonl"
    with open(dst, "wb") as f:
        f.writelines(lines)
    by_block = Counter(json.loads(x)["meta"].get("block") for x in lines)
    report = {"file": dst.name, "sha256": _sha(dst), "items": len(lines), "built_from": src.name,
              "built_from_sha256": _sha(src), "h3": h3.name, "h3_sha256": _sha(h3), "by_block": dict(by_block),
              "note": "train_r8_pawspair with the 3,800 h3 base items dropped at r4 restored (g20); every r8 line "
                      "byte-identical on disk, restored lines byte-identical to h3", **info}
    (out / "report_train_r9_nodrop.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("sha256", "items", "by_block", "restored_by_source")}, indent=1))


if __name__ == "__main__":
    main()
