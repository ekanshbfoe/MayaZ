"""V2 17M training mixture (doc/rules/v2.md §1: at most 50,000 items for the 17M tier; PLAN.md A5).

Usage: python scripts/build_v2_17m.py [--v1 data/mayaz_v1] [--out data/mayaz_v2_17m] [--total 50000] [--exact]
           [--paws 6000] [--applies 3000] [--ood 3000] [--noise 3000] [--inj-per-item 2]
Blocks (train splits only): V1 base (label-flattened downsample), PAWS-Wiki train, CondaQA train, "applies" yes/no,
OOD / none-of-these, noisy views, injection wordings; NOTA as a distractor on 15% of base choice items; yes/no
balanced to 0.45-0.55 per template. Every item is validated (mayaz.data.schema) and checked for exact state overlap
with Gate 1, V1 calib/test/eval and the PAWS / CondaQA dev+test files (overlapping items are dropped, counts kept).
Writes OUT/train.jsonl, OUT/calib_dev.jsonl (V1's, with templates) and OUT/report.json (aggregates only).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from mayaz.data import v2mix as M
from mayaz.data.dedupe import exact_key
from mayaz.data.schema import validate_item
from mayaz.data.sources import check_trainable
from mayaz.diag import benchmarks as B
from mayaz.diag.split import file_sha256
from mayaz.text import state_text
from mayaz.train.distil import distil_items

PAWS = ("google-research-datasets/paws", "161ece9501cf0a11f3e48bd356eaa82de46d6a09")
CONDAQA = ("lasha-nlp/CONDAQA", "3c9caa2f2f6960711e7f4d2e800581def2b6c183")
WANLI = ("alisawuffles/WANLI", "61c95318fd71c55b6ba355d76253254615f387ec")
HELPSTEER2 = ("nvidia/HelpSteer2", "990b2711a36180dd19d9c94b8627844866f8982a")
ROOT = Path(__file__).resolve().parents[1]
CAP_17M = 50_000


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def _dl(repo: str, rev: str, f: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, f, repo_type="dataset", revision=rev))


def _fire_rate(items: list[dict]) -> dict[str, float]:
    """Per block: share of items whose state exceeds the 512-position render budget, i.e. where select-then-read
    changes the input (R1: it must fire in training, not only at serving)."""
    from mayaz.model.render import DEFAULT_RENDER, TextEncoder, render_item
    tok, by = TextEncoder(), {}
    for it in items:
        r = render_item(it, tok, DEFAULT_RENDER)
        by.setdefault(it["meta"]["block"], []).append(r.state_len < len(tok.ids(state_text(it["state"]))))
    return {b: round(sum(v) / len(v), 4) for b, v in sorted(by.items())}


def _key(state) -> str:
    return exact_key(state_text(state), "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="data/mayaz_v1")
    ap.add_argument("--gate1", default="data/gate1")
    ap.add_argument("--out", default="data/mayaz_v2_17m")
    ap.add_argument("--total", type=int, default=CAP_17M)
    ap.add_argument("--paws", type=int, default=6000)
    ap.add_argument("--applies", type=int, default=3000)
    ap.add_argument("--ood", type=int, default=3000)
    ap.add_argument("--noise", type=int, default=3000)
    ap.add_argument("--inj-per-item", type=int, default=2)
    ap.add_argument("--wide", type=int, default=0, help="wide option lists (K 24-64, near/random) from train intents")
    ap.add_argument("--nota-rate", type=float, default=0.15, help="share of base choice items given a NOTA distractor")
    ap.add_argument("--exact", action="store_true", help="top up to exactly --total with PAWS-Wiki train items")
    ap.add_argument("--no-flatten", action="store_true", help="V1 base keeps its natural label distribution")
    ap.add_argument("--no-condaqa", action="store_true", help="leave out the CondaQA train block")
    ap.add_argument("--condaqa-n", type=int, default=0, help="cap the CondaQA block (whole edit groups); 0 = all")
    ap.add_argument("--legacy-dedupe", action="store_true",
                    help="reproduce the g1-g4 data: dedupe ignored options and kept one view per intent row (F10)")
    ap.add_argument("--name", default="train.jsonl", help="output file name inside --out (data variants)")
    ap.add_argument("--wanli", type=int, default=0, help="WANLI train NLI items (judgement pool)")
    ap.add_argument("--helpsteer2", type=int, default=0, help="HelpSteer2 train adequacy items (judgement pool)")
    ap.add_argument("--musique", type=int, default=0, help="MuSiQue-Ans train long-state items (official release in "
                                                           "data/raw/musique)")
    ap.add_argument("--min-base", type=int, default=0, help="fail unless the V1 base keeps at least this many items "
                                                             "(rev. 2: >= 35,000, R12)")
    ap.add_argument("--proxy", default="data/proxy_dev", help="proxy dev set: held out like Gate 1 and calib")
    ap.add_argument("--kd", help="cross-fit 68M teacher logits (teacher_logits_cf.jsonl): distil the V1 base block "
                                 "as for the shipped 17M (target = a*t_v1 + (1-a)*softmax(z/tau), gold margin kept)")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-tau", type=float, default=2.0)
    a = ap.parse_args()
    if a.total > CAP_17M:
        raise SystemExit(f"--total {a.total} exceeds the 17M cap {CAP_17M} (doc/rules/v2.md §1)")
    import pyarrow.parquet as pq
    v1, out = Path(a.v1), Path(a.out)
    train = _jsonl(v1 / "train.jsonl")
    paws_tr = _dl(*PAWS, "labeled_final/train-00000-of-00001.parquet")
    cq_tr = _dl(*CONDAQA, "train.json")
    blocks = {
        "paws": M.paws_block(paws_rows := pq.read_table(paws_tr).to_pylist(), a.paws),
        "condaqa": [] if a.no_condaqa else M.cap_groups(M.condaqa_block(_jsonl(cq_tr)), a.condaqa_n or 10**9),
        "applies": M.applies_block(train, a.applies),
        "ood": M.ood_block(train, a.ood),
        "injection": M.injection_block(train, a.inj_per_item),
    }
    if a.wide:
        blocks["wide"] = M.wide_block(train, a.wide)
    if a.wanli:
        blocks["wanli"] = M.wanli_block(_jsonl(_dl(*WANLI, "train.jsonl")), a.wanli)
    if a.helpsteer2:
        import gzip

        def hs(f):
            return [json.loads(x) for x in gzip.open(_dl(*HELPSTEER2, f), "rt")]
        held_prompts = {r["prompt"] for r in hs("validation.jsonl.gz")}  # the proxy dev set's adequacy source
        blocks["helpsteer2"] = M.helpsteer2_block(hs("train.jsonl.gz"), a.helpsteer2, held_prompts)
    if a.musique:
        blocks["musique"] = M.musique_block(_jsonl(ROOT / "data/raw/musique/data/musique_ans_v1.0_train.jsonl"),
                                            a.musique)
    rest = sum(len(v) for v in blocks.values())
    base_n = a.total - rest - a.noise
    base = M.base_subset(train, base_n, flatten=not a.no_flatten, legacy_dedupe=a.legacy_dedupe)
    kd_stats = None
    if a.kd:  # out-of-fold teacher logits on V1 train items only (no calib / eval data involved)
        logits = {(r := json.loads(x))["id"]: r for x in open(a.kd)}
        base, kd_stats = distil_items(base, logits, a.kd_alpha, a.kd_tau)
    base = [M.nota_distractor(it, a.nota_rate) for it in base]
    noisy = M.noise_block(base, a.noise)
    blocks = {"base": M.mark_noise_originals(base, noisy), "noise": noisy, **blocks}

    # exact-state overlap with everything that is evaluated
    held = [*(_jsonl(p) for p in sorted((Path(a.gate1) / "suites").glob("*.jsonl"))),
            *(_jsonl(p) for p in sorted(Path(a.proxy).glob("proxy_dev_*.jsonl")))]
    keys = {_key(it["state"]) for items in held for it in items}
    for f in ("calib.jsonl", "test.jsonl"):
        keys |= {_key(it["state"]) for it in _jsonl(v1 / f)}
    for p in sorted((v1 / "eval").glob("*.jsonl")):
        keys |= {_key(it["state"]) for it in _jsonl(p)}
    for f in ("labeled_final/validation-00000-of-00001.parquet", "labeled_final/test-00000-of-00001.parquet"):
        keys |= {_key(B.paws(r)["state"]) for r in pq.read_table(_dl(*PAWS, f)).to_pylist()}
    for f in ("dev.json", "test.json"):
        keys |= {_key(r["sentence1"]) for r in _jsonl(_dl(*CONDAQA, f))}
    keys.discard(_key(""))
    report = {"cap": CAP_17M, "kd": kd_stats and {**kd_stats, "alpha": a.kd_alpha, "tau": a.kd_tau},
              "blocks_before": {k: len(v) for k, v in blocks.items()}, "dropped_overlap": {},
              "dropped_invalid": {}}
    items = []
    for name, v in blocks.items():
        if name == "ood":  # unrelated states are reused train states on purpose; their option sets are train too
            kept = v
        else:
            kept = [it for it in v if _key(it["state"]) not in keys]
        report["dropped_overlap"][name] = len(v) - len(kept)
        bad = [it for it in kept if validate_item(it)]
        report["dropped_invalid"][name] = len(bad)
        if bad:
            report.setdefault("invalid_examples", {})[name] = validate_item(bad[0])
        items += [{**it, "meta": {**it["meta"], "block": name}} for it in kept if not validate_item(it)]
    items = M.balance_yes(items)
    if a.exact:  # top up to exactly --total with unused PAWS-Wiki train items (user decision 2026-10-14)
        need = a.total - len(items)
        if need < 0:
            raise SystemExit(f"{len(items)} items already exceed --total {a.total}")
        fill = [it for it in M.paws_fill(paws_rows, {it["id"] for it in items}, need + 50)
                if _key(it["state"]) not in keys and not validate_item(it)][:need]
        items += [{**it, "meta": {**it["meta"], "block": "paws"}} for it in fill]
        report["paws_fill"] = len(fill)
        if len(items) != a.total:
            raise SystemExit(f"could not reach exactly {a.total} items ({len(items)})")
    n_base = sum(it["meta"]["block"] == "base" for it in items)
    if n_base < a.min_base:  # R12: the V1 base carries calib-dev and wide-K (F9/F10)
        raise SystemExit(f"V1 base has {n_base} items after overlap/balance drops, below --min-base {a.min_base}")
    report["select_fire_rate"] = _fire_rate(items)
    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate item ids")
    try:
        check_trainable(items)  # R14: refuse eval-only, non-commercial or unregistered sources before writing
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if len(items) > CAP_17M:
        raise SystemExit(f"{len(items)} items exceed the 17M cap {CAP_17M}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / a.name, "w") as f:
        for it in sorted(items, key=lambda x: x["id"]):
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(out / "calib_dev.jsonl", "w") as f:
        for it in _jsonl(v1 / "calib_dev.jsonl"):
            f.write(json.dumps(M.with_template(it), ensure_ascii=False) + "\n")
    yr = M.yes_rate_by_template(items)
    report.update({
        "items": len(items), "by_block": dict(Counter(it["meta"]["block"] for it in items)),
        "by_type": dict(Counter(it["type"] for it in items)),
        "by_bucket": dict(Counter(it["meta"]["bucket"] for it in items)),
        "templates": len({it["meta"]["template"] for it in items}),
        "cgroups": len({it["meta"].get("cgroup") for it in items} - {None}),
        "noul_yes_rate_by_template": {t: round(r, 3) for t, r in sorted(yr.items())},
        "variant": {"name": a.name, "flatten": not a.no_flatten, "wide": a.wide, "nota_rate": a.nota_rate,
                    "kd": bool(a.kd), "paws": a.paws, "applies": a.applies, "ood": a.ood,
                    "noise": a.noise, "inj_per_item": a.inj_per_item},
        "sha256": {"train": file_sha256(out / a.name), "paws_train": file_sha256(paws_tr),
                   "condaqa_train": file_sha256(cq_tr), "v1_train": file_sha256(v1 / "train.jsonl")},
        "licences": {"paws_wiki": "free for any purpose (Google LLC)", "condaqa": "apache-2.0",
                     "v1": "see src/mayaz/data/sources.py"}})
    (out / ("report.json" if a.name == "train.jsonl" else f"report_{Path(a.name).stem}.json")).write_text(
        json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("items", "by_block", "by_type", "dropped_overlap", "dropped_invalid")},
                     indent=1))


if __name__ == "__main__":
    main()
