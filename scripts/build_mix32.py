"""32M training mix, about 98k items (32M roadmap §1.1, Phase 1.1; engineer 2026-10-31). Kaggle CPU only (mix32).

Usage: python scripts/build_mix32.py --base data/mayaz_v2_17m/train_r9_nodrop.jsonl --jevbench DIR
           --musique FILE [--extra NAME=PATH ...] [--out data/mayaz_v2_32m]
The r9 file (57,388 items) is kept byte-identical; six blocks from train splits only are added:
  intent32    14,000  Banking77 / CLINC150 / MASSIVE-en rows r9 does not hold, and MTOP-en (3,500 each)
  yesno32     14,000  BoolQ rows r9 does not hold (3,000: its clean no-answers run out at about 1,670); WANLI
                      (4,000), MNLI and ANLI r1-r3 binarised, entailment vs not
                      (3,500 each); every source 50 / 50
  paws32       4,000  2,000 PAWS-Wiki minimal pairs from sentence-1 groups r9 does not hold (the g19 pair format;
                      both golds at the same same-bag rate, since half same-bag is not reachable: pick_pairs fill)
  adequacy32   2,000  HelpSteer2 helpfulness yes/no on prompts r9 does not hold (1,000 per gold: 2,339 unhelpful
                      responses exist outside r9 and validation prompts, many lost to protected segments)
  ordinal32    4,000  HelpSteer2 helpfulness 0-4 as score items, level-balanced, on prompts no other block holds
  musique32    3,000  MuSiQue-Ans answer choice over the 20 paragraphs
The roadmap's policy (+4k) and tool-selection (+2k) blocks have no builder yet; their 6k go to intent (+2k) and yes/no
(+4k). Targets are smoothed gold (teacher targets are a later candidate). Each block draws spare candidates (2-4x, or
the whole pool for row sources; yes/no sources keep exactly 50 / 50 after drops) and drops any item whose
state matches a protected set (scripts/scan_train_overlap.py index: exact, a >= 20-char line segment, MinHash >= .6; the
proxy-dev-32 halves and the yes/no dev set added with --extra) or any r9 state exactly, then takes its size. Sources
need check_trainable with the 32M mandate's allow-list (ANLI, MNLI): the file is releasable: false. Writes
OUT/train_r10_mix100k.jsonl, OUT/report_train_r10_mix100k.json (aggregates only).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mayaz.data import v2mix as M
from mayaz.data.schema import validate_item
from mayaz.data.sources import MANDATE_32M_ALLOW, SOURCES, V2_SOURCES, check_trainable, convert, mtop_rows
from mayaz.text import state_text

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SALT = "mayaz-v2-mix32-2026-10"
SIZES = {"intent32": {"banking77": 3500, "clinc150": 3500, "massive": 3500, "mtop": 3500},
         "yesno32": {"boolq": 3000, "wanli": 4000, "mnli": 3500, "anli": 3500},
         "paws32": {"paws": 4000}, "adequacy32": {"helpsteer2": 2000}, "ordinal32": {"helpsteer2": 4000},
         "musique32": {"musique": 3000}}
MTOP = ("mteb/mtop_intent", "9a200bf94b01afa0438a39c54f6a3aceaf78856f")  # script repo: no parquet export; en/ files
HF = {"mnli": ("nyu-mll/multi_nli", "default"),
      "anli": ("facebook/anli", "plain_text")}
NLI_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}
OUT_NAME = "train_r10_mix100k"


V1_EVAL_FILES = ("calib.jsonl", "calib_dev.jsonl", "calib_holdout.jsonl", "test.jsonl")


def eval_row_ids(v1: Path = ROOT / "data/mayaz_v1") -> set[str]:
    """Source rows behind every V1 evaluation item (Fable Phase 1 audit P1-1: 158 mix items were calib-holdout rows
    under new renderings); no block takes them, whatever the state text."""
    return {json.loads(x)["meta"]["row_id"] for f in V1_EVAL_FILES for x in open(v1 / f) if x.strip()}


class Protected:
    """The B11 scan's protected-set index (exact / segment / near) plus r9's exact state keys."""

    def __init__(self, jevbench: Path, extra: dict[str, Path], base: list[dict]):
        sc = self.sc = _load("scan_train_overlap")
        keys, segs, sigs = set(), set(), []
        for paths in sc.protected(jevbench, extra).values():
            k, s, g = sc.index(paths)
            keys |= k
            segs |= s
            if len(g) and g.shape[1] > 1:
                sigs.append(g)
        self.keys, self.segs = keys, segs
        self.sigs = np.concatenate(sigs) if sigs else None
        self.base_keys = {sc.exact_key(sc._state(it), "") for it in base}

    def reason(self, it: dict) -> str | None:
        sc = self.sc
        st = sc._state(it)
        k = sc.exact_key(st, "")
        if k in self.keys:
            return "protected_exact"
        if not sc.segment_keys(st).isdisjoint(self.segs):
            return "protected_segment"
        if self.sigs is not None and float((self.sigs == sc.minhash_signature(st)).mean(1).max()) >= sc.NEAR_DUP:
            return "protected_near"
        if k in self.base_keys:
            return "r9_exact"
        return None


def take(cands: list[dict], n: int, prot: Protected, block: str, seen: set[str], drops: Counter) -> list[dict]:
    """The first n candidates that are valid, new (id and state) and clear of every protected set."""
    out = []
    for it in cands:
        if len(out) == n:
            break
        st = state_text(it["state"])
        key = (st, it["question"])
        why = ("invalid" if validate_item(it) else "duplicate_id" if it["id"] in seen
               else "duplicate_state" if key in seen else prot.reason(it))
        if why:
            drops[why] += 1
            continue
        seen |= {it["id"], key}
        it["meta"]["block"] = block
        out.append(it)
    if len(out) < n:
        raise SystemExit(f"{block}: {len(out)} clean items < {n} (drops {dict(drops)})")
    return out


def take_balanced(cands: list[dict], n: int, prot: Protected, block: str, seen: set[str], drops: Counter
                  ) -> list[dict]:
    """take() per gold for yes/no candidates: exactly n // 2 true and n - n // 2 false after every drop."""
    return [it for g, k in (("true", n // 2), ("false", n - n // 2))
            for it in take([c for c in cands if c["gold"] == g], k, prot, block, seen, drops)]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def fetch(px, musique: Path) -> dict[str, object]:
    """Raw train splits (the proxy builders' fetchers; datasets-server parquet, pinned HF files)."""
    v2 = _load("build_v2_17m")
    raw = {}
    for name in ("banking77", "clinc150", "massive", "boolq"):
        spec = SOURCES[name]
        raw[name] = pq.read_table(px._parquet_split(spec.hf_id, spec.config, "train", name)).to_pylist()
    raw["mtop"] = pq.read_table(v2._dl(*MTOP, "en/train-00000-of-00001.parquet")).to_pylist()
    raw["mnli"] = pq.read_table(px._parquet_split(*HF["mnli"], "train", "mnli")).to_pylist()
    raw["anli"] = [r for s in ("train_r1", "train_r2", "train_r3")
                   for r in pq.read_table(px._parquet_split(*HF["anli"], s, f"anli_{s}")).to_pylist()]
    raw["wanli"] = _jsonl(v2._dl(*v2.WANLI, "train.jsonl"))
    raw["paws"] = pq.read_table(v2._dl(*v2.PAWS, "labeled_final/train-00000-of-00001.parquet")).to_pylist()
    raw["helpsteer2"] = [json.loads(x) for x in gzip.open(v2._dl(*v2.HELPSTEER2, "train.jsonl.gz"), "rt")]
    raw["helpsteer2_val"] = [json.loads(x) for x in gzip.open(v2._dl(*v2.HELPSTEER2, "validation.jsonl.gz"), "rt")]
    raw["musique"] = _jsonl(musique)
    return raw


def _prompt(it: dict) -> str:
    s = state_text(it["state"])
    return s.split("User request:\n", 1)[-1].split("\n\nAssistant response:\n", 1)[0]


def build(base: list[dict], raw: dict, prot: Protected) -> tuple[list[dict], dict]:
    pp = _load("build_paws_pairs")
    used_rows = {it["meta"].get("row_id") for it in base if it["meta"].get("row_id")} | eval_row_ids()
    seen = {it["id"] for it in base}
    drops: dict[str, Counter] = defaultdict(Counter)
    blocks: dict[str, list[dict]] = defaultdict(list)

    def add(block: str, src: str, cands: list[dict]) -> None:
        pick = take_balanced if cands and cands[0]["type"] == "noul" else take  # yes/no stays exactly 50 / 50
        blocks[block] += pick(cands, SIZES[block][src], prot, block, seen, drops[f"{block}/{src}"])

    for src in ("banking77", "clinc150", "massive", "mtop"):
        rows = (list(mtop_rows(raw["mtop"], "train", sorted({r["label_text"] for r in raw["mtop"]})))
                if src == "mtop" else list(convert(src, raw[src], "train")))
        # the whole pool: MASSIVE shares utterances with the reserved HWU64 (near-duplicate drops)
        add("intent32", src, M.rows_block(rows, len(rows), SALT, "intent32", used_rows))
    boolq = list(convert("boolq", raw["boolq"], "train"))  # one passage serves several questions: the whole pool
    add("yesno32", "boolq", M.rows_block(boolq, len(boolq), SALT, "yesno32", used_rows))
    r9_wanli = {it["id"].removeprefix("v2/wanli/") for it in base if it["source"] == "wanli"}
    nli = {"wanli": [{"id": r["id"], "premise": r["premise"], "hypothesis": r["hypothesis"], "gold": r["gold"],
                      "group": r.get("pairID", r["id"])} for r in raw["wanli"] if str(r["id"]) not in r9_wanli],
           "mnli": [{"id": i, "premise": r["premise"], "hypothesis": r["hypothesis"], "gold": NLI_LABELS[r["label"]],
                     "group": r.get("promptID", i)} for i, r in enumerate(raw["mnli"]) if r["label"] in NLI_LABELS],
           "anli": [{"id": r["uid"], "premise": r["premise"], "hypothesis": r["hypothesis"],
                     "gold": NLI_LABELS[r["label"]]} for r in raw["anli"] if r["label"] in NLI_LABELS]}
    for src, rows in nli.items():
        add("yesno32", src, M.nli_yesno_block(rows, src, 4 * SIZES["yesno32"][src], SALT))
    # PAWS: whole pairs from sentence-1 groups r9 does not hold; rows whose item is protected are excluded up front
    r9_groups = {it["meta"].get("cgroup") for it in base if it["source"] == "paws"}
    # and so are rows whose (state, question) is taken or repeats within PAWS, so take() never breaks a pair
    keys = {r["id"]: (state_text((it := pp.paws_item(r))["state"]), it["question"]) for r in raw["paws"]}
    n_key = Counter(keys.values())
    excl = {r["id"] for r in raw["paws"] if pp.cgroup_of(r) in r9_groups or keys[r["id"]] in seen
            or n_key[keys[r["id"]]] > 1 or prot.reason(pp.paws_item(r))}
    picked, pinfo = pp.pick_pairs(raw["paws"], set(), SIZES["paws32"]["paws"] // 2, SALT, excl, fill=True)
    items = [pp.paws_item(r) for r in picked]
    blocks["paws32"] = take(items, SIZES["paws32"]["paws"], prot, "paws32", seen, drops["paws32/paws"])
    held = {r["prompt"] for r in raw["helpsteer2_val"]}
    r9_prompts = {_prompt(it) for it in base if it["source"] == "helpsteer2"}
    # the whole unused pool: HelpSteer2 train holds 2,339 helpfulness <= 1 responses outside r9 and validation prompts,
    # and the seventh run lost 930 to protected segments (1,451 clean for 2,000), so the block is 1,000 per gold
    add("adequacy32", "helpsteer2", M.helpsteer2_block(
        raw["helpsteer2"], 2 * len(raw["helpsteer2"]), held | r9_prompts, seed=f"{SALT}|adequacy"))
    taken = {_prompt(it) for it in blocks["adequacy32"]}
    add("ordinal32", "helpsteer2", M.helpsteer2_ordinal_block(
        raw["helpsteer2"], 2 * SIZES["ordinal32"]["helpsteer2"], held | r9_prompts | taken,
        seed=f"{SALT}|ordinal"))
    add("musique32", "musique", M.musique_block(raw["musique"], 2 * SIZES["musique32"]["musique"],
                                                seed=f"{SALT}|musique"))
    new = [it for b in SIZES for it in blocks[b]]
    check_trainable(new, allow=MANDATE_32M_ALLOW)
    info = {"drops": {k: dict(v) for k, v in sorted(drops.items())}, "paws_pairs": pinfo,
            "paws_excluded_rows": len(excl)}
    return base + new, info


def report(items: list[dict], base_n: int, info: dict, revisions: dict, path: Path) -> dict:
    new = items[base_n:]
    yes = defaultdict(list)
    for it in new:
        if it["type"] == "noul":
            yes[it["meta"].get("template", "?")].append(it["gold"] == "true")
    srcs = Counter(it["source"] for it in new)
    lic = {s: (SOURCES[s].licence if s in SOURCES else V2_SOURCES.get(s, ("?",))[0]) for s in srcs}
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "items": len(items),
            "base": {"file": "train_r9_nodrop.jsonl", "items": base_n},
            "by_block": dict(Counter(it["meta"].get("block", "?") for it in items)),
            "new_by_block_source": dict(Counter(f"{it['meta']['block']}/{it['source']}" for it in new)),
            "new_by_type": dict(Counter(it["type"] for it in new)),
            "new_by_bucket": dict(Counter(it["meta"]["bucket"] for it in new)),
            "new_yes_rate_by_template": {t: round(sum(v) / len(v), 4) for t, v in sorted(yes.items())},
            "licences": lic, "releasable": not (set(srcs) & MANDATE_32M_ALLOW),
            "releasable_reason": "ANLI (cc-by-nc-4.0) and MNLI (mixed) admitted under the 32M mandate (private "
                                 "training only)", "revisions": revisions, **info,
            "deferred": {"policy32": "no builder yet (+4k moved to yesno32)",
                         "tools32": "no builder yet (+2k moved to intent32)"}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--jevbench", required=True)
    ap.add_argument("--musique", required=True, help="musique_ans_v1.0_train.jsonl (official release)")
    ap.add_argument("--extra", action="append", default=[], help="NAME=PATH protected set (file or folder)")
    ap.add_argument("--out", default=str(ROOT / "data/mayaz_v2_32m"))
    a = ap.parse_args()
    base = _jsonl(Path(a.base))
    prot = Protected(Path(a.jevbench), {k: Path(v) for k, v in (e.split("=", 1) for e in a.extra)}, base)
    px = _load("build_proxy_dev")
    items, info = build(base, fetch(px, Path(a.musique)), prot)
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{len(ids) - len(set(ids))} repeated item ids")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{OUT_NAME}.jsonl"
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    v2 = _load("build_v2_17m")
    revisions = {**{k: px._rev(v[0]) for k, v in HF.items()}, "mtop": MTOP[1],
                 **{s: px._rev(SOURCES[s].hf_id) for s in ("banking77", "clinc150", "massive", "boolq")},
                 "wanli": v2.WANLI[1], "paws": v2.PAWS[1], "helpsteer2": v2.HELPSTEER2[1],
                 "musique": "official release musique_v1.0.zip"}
    rep = report(items, len(base), info, revisions, path)
    (out / f"report_{OUT_NAME}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("items", "by_block", "releasable", "sha256")}, indent=1))


if __name__ == "__main__":
    main()
