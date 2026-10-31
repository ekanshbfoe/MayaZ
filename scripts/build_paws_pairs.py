"""g19 / engineer decision 2026-10-24 (after the g18 trace): the paired PAWS block - every PAWS item meets its
minimal-pair partner in training. Runs on a Kaggle CPU kernel only (engineer rule 2026-10-19; kaggle/cpujob, job
"pawspair").

Usage: python scripts/build_paws_pairs.py --train data/mayaz_v2_17m/train_r7_needle.jsonl --out DIR
The PAWS block of train_r7_needle samples items one by one (balanced on gold x same-bag-of-words), so meta.cgroup
(sentence 1) is a singleton for most items and the margin / consistency terms touch about 2 % of the block. This
rebuild keeps the block's size, yes-rate (.5), item format, targets (smoothed gold, no teacher) and cgroup key, and
changes only which PAWS-Wiki labeled_final *train* rows are taken: whole minimal pairs - one paraphrase and one
non-paraphrase of the same sentence 1 - so every PAWS item has an opposite-gold partner in its cgroup (plan_epoch
keeps a cgroup in one micro-batch; the g19 pair contrast term acts across it), with each gold half
same-bag-of-words as in Gate 1's PAWS suite. PAWS-Wiki rows that match a Gate 1 item exactly, by line segment or
as a MinHash near-duplicate are never taken (r7's block carried 122 near hits; this one carries none). Groups
holding an r7 PAWS item come first and keep that item, so as many r7 items as possible stay; the partner and the
remaining pairs are drawn by a salted hash. Every other item of the file is byte-identical. Writes
DIR/train_r8_pawspair.jsonl, DIR/report_train_r8_pawspair.json and DIR/pawspair_manifest.json (aggregates only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from mayaz.data.v2mix import make_item, smoothed
from mayaz.diag import benchmarks as B

SALT = "mayaz-v2-pawspair-2026-10"
PAWS = ("google-research-datasets/paws", "161ece9501cf0a11f3e48bd356eaa82de46d6a09")


def cgroup_of(r: dict) -> str:
    return "paws|" + hashlib.blake2b(r["sentence1"].encode(), digest_size=6).hexdigest()


def _rank(key: str, salt: str) -> str:
    return hashlib.blake2b(f"{salt}|{key}".encode(), digest_size=8).hexdigest()


def paws_item(r: dict) -> dict:
    """The r7 PAWS item format (v2mix.paws_block) with meta.block and meta.same_bag_of_words, so the file shows its
    own balance (Fable post-g19 G19-5b)."""
    it = B.paws(r)
    out = make_item(f"v2/{it['id']}", "paws", it["group"], "noul", it["state"], it["question"],
                    [(o["key"], o["description"]) for o in it["options"]], smoothed(["true", "false"], it["gold"]),
                    it["gold"], template="paws", cgroup=cgroup_of(r))
    out["meta"]["block"] = "paws"
    out["meta"]["same_bag_of_words"] = it["meta"]["same_bag_of_words"]
    return out


def same_bag(r: dict) -> bool:
    return B.paws(r)["meta"]["same_bag_of_words"]


def pick_pairs(rows: list[dict], keep: set[str], n_pairs: int, salt: str = SALT,
               exclude: set | None = None, fill: bool = False) -> tuple[list[dict], dict]:
    """n_pairs minimal pairs (one gold-yes, one gold-no row of the same sentence 1), as rows, balanced on
    same-bag-of-words: a quarter of the pairs of each (yes same-bag, no same-bag) cell, so each gold is half
    same-bag as in Gate 1's PAWS suite (Fable post-g18 G18-3; engineer decision 2026-10-24). Scarcest cells are
    filled first. keep: item ids to keep where their group and cell allow (a missing half is drawn by salted hash).
    exclude: row ids never taken (overlap with Gate 1).
    fill: where the groups cannot make each gold half same-bag, keep the two golds' same-bag rates equal instead (so
    same-bag still says nothing about gold): the two mixed cells take equal counts, as many as both can, and the two
    matched cells take the rest (build_mix32: the PAWS train groups r9 does not hold have 297 with a same-bag yes
    and any no, for 2,000 pairs)."""
    groups: dict[str, dict[int, list[dict]]] = defaultdict(lambda: {0: [], 1: []})
    for r in rows:
        if exclude and r["id"] in exclude:
            continue
        groups[cgroup_of(r)][int(r["label"])].append(r)
    eligible = {g: v for g, v in groups.items() if v[0] and v[1]}

    def kept(v):
        return [r for lab in (1, 0) for r in v[lab] if f"v2/paws/{r['id']}" in keep]

    def rows_of(v, lab, sb):
        return [r for r in v[lab] if same_bag(r) == sb]

    order = sorted(eligible, key=lambda g: (not kept(eligible[g]), _rank(g, salt)))
    cells = [(ys, ns) for ys in (True, False) for ns in (True, False)]
    supply = {c: sum(bool(rows_of(eligible[g], 1, c[0]) and rows_of(eligible[g], 0, c[1])) for g in order)
              for c in cells}
    quota = {c: n_pairs // 4 + (i < n_pairs % 4) for i, c in enumerate(sorted(cells, key=lambda c: supply[c]))}
    used: set[str] = set()
    out, kept_n = [], 0

    def take(c, n):
        nonlocal kept_n
        pairs = []
        for g in order:
            if len(pairs) == n:
                break
            v = eligible[g]
            if g in used or not (rows_of(v, 1, c[0]) and rows_of(v, 0, c[1])):
                continue
            used.add(g)
            k = kept(v)
            pair = {}
            for lab, sb in ((1, c[0]), (0, c[1])):  # an r7 item of this gold and cell where there is one
                mine = [r for r in k if int(r["label"]) == lab and same_bag(r) == sb]
                pair[lab] = mine[0] if mine else min(rows_of(v, lab, sb), key=lambda r: _rank(str(r["id"]), salt))
                kept_n += bool(mine)
            pairs.append((pair[1], pair[0]))
        return pairs

    got = {}
    for c in sorted(cells, key=lambda c: supply[c]):
        n = quota[c]
        if fill and c[0] != c[1] and (c[1], c[0]) in got:  # the mixed cells take equal counts
            n = min(n, len(got[(c[1], c[0])]))
        got[c] = take(c, n)
        if not fill and len(got[c]) < quota[c]:
            raise ValueError(f"cell {c}: {len(got[c])} eligible PAWS groups < {quota[c]} pairs")
    if fill:
        mixed = [(True, False), (False, True)]
        m = min(len(got[c]) for c in mixed)
        for c in mixed:  # pairs past the mirror's count go back unused
            for y, _ in got[c][m:]:
                used.discard(cgroup_of(y))
            got[c] = got[c][:m]
        for c in sorted([(True, True), (False, False)], key=lambda c: supply[c]):
            got[c] += take(c, n_pairs - sum(map(len, got.values())))
        if sum(map(len, got.values())) < n_pairs:
            raise ValueError(f"{sum(map(len, got.values()))} eligible PAWS groups < {n_pairs} pairs")
    for c in sorted(cells, key=lambda c: supply[c]):
        for y, n in got[c]:
            out += [y, n]
    info = {"pairs": n_pairs, "items": len(out), "eligible_groups": len(eligible), "groups": len(groups),
            "kept_items": kept_n, "excluded_rows": len(exclude or ()),
            "cell_supply": {f"yes_sb={c[0]}|no_sb={c[1]}": supply[c] for c in cells},
            "pairs_per_cell": {f"yes_sb={c[0]}|no_sb={c[1]}": len(got[c]) for c in cells},
            "same_bag_of_words": dict(Counter(f"{'true' if int(r['label']) else 'false'}|{same_bag(r)}"
                                              for r in out))}
    return out, info


def rebuild(train: list[dict], rows: list[dict], salt: str = SALT, exclude: set | None = None
            ) -> tuple[list[dict], dict]:
    """train with its PAWS block replaced by a paired block of the same size (rounded down to whole pairs)."""
    old = [it for it in train if it.get("meta", {}).get("block") == "paws"]
    picked, info = pick_pairs(rows, {it["id"] for it in old}, len(old) // 2, salt, exclude)
    new = [paws_item(r) for r in picked]
    out = [it for it in train if it.get("meta", {}).get("block") != "paws"] + new
    cg = Counter(it["meta"]["cgroup"] for it in new)
    golds = defaultdict(set)
    for it in new:
        golds[it["meta"]["cgroup"]].add(it["gold"])
    info.update({"old_items": len(old), "new_items": len(new),
                 "yes_rate": sum(it["gold"] == "true" for it in new) / max(1, len(new)),
                 "cgroup_sizes": dict(Counter(cg.values())),
                 "cgroups_with_both_golds": sum(len(v) == 2 for v in golds.values()),
                 "total_items": len(out)})
    return out, info


def gate1_overlap(rows: list[dict]) -> set:
    """Row ids whose item matches any Gate 1 item exactly, shares a >= 20-char line segment or is a MinHash
    near-duplicate (>= 0.6) - the B11 scan's own tests (scripts/scan_train_overlap.py), so the block adds none."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("scan", Path(__file__).with_name("scan_train_overlap.py"))
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    keys, segs, sigs = sc.index(sorted((sc.ROOT / "data/gate1/suites").glob("*.jsonl")))
    out = set()
    for r in rows:
        st = sc._state(paws_item(r))
        if (sc.exact_key(st, "") in keys or not sc.segment_keys(st).isdisjoint(segs)
                or float((sigs == sc.minhash_signature(st)).mean(1).max()) >= sc.NEAR_DUP):
            out.add(r["id"])
    return out


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.train), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = [json.loads(x) for x in open(src) if x.strip()]
    pf = hf_hub_download(PAWS[0], "labeled_final/train-00000-of-00001.parquet", repo_type="dataset",
                         revision=PAWS[1])
    rows = pq.read_table(pf, columns=["id", "sentence1", "sentence2", "label"]).to_pylist()
    items, info = rebuild(train, rows, exclude=gate1_overlap(rows))
    dst = out / "train_r8_pawspair.jsonl"
    with open(dst, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    report = {"file": dst.name, "sha256": _sha(dst), "built_from": src.name, "built_from_sha256": _sha(src),
              "by_block": dict(Counter(it["meta"].get("block") for it in items)),
              "note": "train_r7_needle with its PAWS block rebuilt as minimal pairs of the same size (g19); every "
                      "other item byte-identical", "paws_pairs": info,
              "paws_source": {"repo": PAWS[0], "revision": PAWS[1], "split": "labeled_final/train"}}
    (out / "report_train_r8_pawspair.json").write_text(json.dumps(report, indent=1))
    (out / "pawspair_manifest.json").write_text(json.dumps({"salt": SALT, **info}, indent=1))
    print(json.dumps({k: report[k] for k in ("sha256", "by_block")} | {"paws_pairs": info}, indent=1))


if __name__ == "__main__":
    main()
