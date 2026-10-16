"""Phase 1 (rev. 2 roadmap): Kev-4B request file for the agreement gate and the judgement-pool labels.

Usage: python scripts/build_phase1_requests.py [--train data/mayaz_v2_17m/train_r2.jsonl]
           [--out data/interim/phase1/teacher_requests.jsonl]
Rows (teacher.build_request format: row_id, source, type, state, question, options [{key, text}], plus set / item_id /
order / gold for the local post-processing):
- agreement (read-only, never written under data/mayaz_v2_17m; Fable Phase-0 audit section 4): the Gate 1 PAWS suite
  (gate: Kev agreement with human gold >= 0.9, else Kev stays off every yes/no item) and the V1 BoolQ eval subset
  (not the BoolQ validation rows of the proxy fact family);
- label: the judgement pool of train_r2, blocks wanli and helpsteer2 only (asserted: no human-gold block such as paws,
  applies, injection, ood, noise or musique can enter).
yes/no (noul) items go in both option orders (#o0 as stored, #o1 reversed) so flips can be dropped; choice items once.
Kev's probabilities are tau = 1 targets. Writes OUT and OUT.manifest.json (counts, sha256 of the inputs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL_BLOCKS = ("wanli", "helpsteer2")
GOLD_BLOCKS = ("paws", "applies", "injection", "ood", "noise", "musique", "base")
AGREEMENT = {"paws": "data/gate1/suites/paws.jsonl", "boolq": "data/mayaz_v1/eval/boolq.jsonl"}


def _opts(it: dict) -> list[dict]:
    return [{"key": o["key"], "text": o.get("text") or o.get("description") or o["key"]} for o in it["options"]]


def rows_for(it: dict, item_id: str, set_name: str, source: str) -> list[dict]:
    opts = _opts(it)
    orders = [opts, opts[::-1]] if it["type"] == "noul" else [opts]
    return [{"row_id": f"{set_name}/{item_id}#o{k}", "set": set_name, "item_id": item_id, "order": k,
             "source": source, "type": it["type"], "state": it["state"], "question": it["question"],
             "options": o, "gold": it.get("gold")} for k, o in enumerate(orders)]


def build(train: Path) -> list[dict]:
    out = []
    for name, path in AGREEMENT.items():
        for line in open(ROOT / path):
            it = json.loads(line)
            out += rows_for(it, it.get("id") or it["row_id"], f"agree_{name}", name)
    for line in open(train):
        it = json.loads(line)
        block = it["meta"]["block"]
        if block not in LABEL_BLOCKS:
            continue
        assert block not in GOLD_BLOCKS and it["meta"].get("label_source") == "gold_v2", it["id"]
        out += rows_for(it, it["id"], "label", it["source"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/mayaz_v2_17m/train_r2.jsonl")
    ap.add_argument("--out", default="data/interim/phase1/teacher_requests.jsonl")
    a = ap.parse_args()
    rows = build(ROOT / a.train)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    sha = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in [a.train, *AGREEMENT.values()]}
    man = {"rows": len(rows), "by_set": dict(Counter(r["set"] for r in rows)),
           "by_set_type": {f"{k[0]}/{k[1]}": v for k, v in Counter((r["set"], r["type"]) for r in rows).items()},
           "inputs_sha256": sha, "tau": 1.0, "label_blocks": list(LABEL_BLOCKS)}
    Path(str(out) + ".manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
