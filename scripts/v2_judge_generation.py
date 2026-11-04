"""Judge one V2 generation after its gate kernel: ratchet every candidate against the current best, update the
ledger and the best pointer, archive failures (doc/rules/v2.md §5; aggregates only).

Usage: python scripts/v2_judge_generation.py --gen g1 --train-run runs/v2train_g1 --gate-run runs/v2gate_g1
           [--best research/v2-17m/best.json] [--floor research/v2-17m/noise_floor.json] [--ratchet-dir DIR]
Fused kernel (kaggle/v2gen): --train-run and --gate-run are the same folder and --ratchet-dir RUN/ratchet reuses the
ratchet JSONs computed in the kernel by the same scripts/ratchet.py, but only when their "against" equals the
current best id and their JevBench rule equals the current one (otherwise the ratchet is recomputed locally).
Inputs: the training kernel output (gen/generation.json, gen/cands/<cid>/train_summary.json, ckpt.pt, mayaz-17m/)
and the gate kernel output (gate1/<cid>/preds_mayaz-17m_s0.jsonl, jevbench/<cid>/mayaz-17m-C/).
best.json: {"id", "gate1_preds", "jev_run", "bench"} of M_{N-1} (M0 at the start).
Per candidate: scripts/ratchet.py (Gate 1 targets from the candidate's "targets"; JevBench paired; RSS from the
JevBench run; latency is PENDING until the local 10%-CPU bench of the promoted candidate). Promotion: among the
candidates whose verdict is PASS (latency pending allowed), the one with the best JevBench accuracy, then calib-dev
accuracy. FAIL candidates: train_summary, ratchet JSON and weights are copied to
runs/failed_experiments/model_<cid>_<UTC>/ (gitignored). Writes research/v2-17m/judged_<gen>.json and appends
results.tsv rows; the caller commits (PASS rows, FAIL rows with the "FAIL:" prefix).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RSS_MB = 400.0  # deployment memory budget (same value as scripts/ratchet.py)
TIER = os.environ.get("MAYAZ_TIER", "mayaz-17m")
_tspec = importlib.util.spec_from_file_location("mayaz_tiers", ROOT / "src/mayaz/tiers.py")
tiers = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(tiers)
R = ROOT / os.environ.get("MAYAZ_RESEARCH", tiers.research_dir(TIER))  # Fable G32-1 G7: follows the tier
DATA_DIR = ROOT / os.environ.get("MAYAZ_DATA_DIR", tiers.DATA_DIR)


def ratchet(cid: str, targets: list[str], best: dict, cand_preds: Path, cand_jev: Path, floor: Path | None,
            pre: Path | None = None, bench: Path | None = None) -> dict:
    out = ROOT / f"doc/runs/ratchet_{cid}.json"
    seeds = best.get("seeds") or []
    # kernel ratchets carry no RSS / latency bench and compare against best/ alone (one run)
    if pre and (pre / f"{cid}.json").exists() and not bench and len(seeds) < 2:
        res = json.loads((pre / f"{cid}.json").read_text())
        if res.get("against") == best["id"] and res.get("targets") == targets and rules_current(res):
            out.write_text(json.dumps(res, indent=1, default=float))
            return res
    cmd = [sys.executable, str(ROOT / "scripts/ratchet.py"), "--id", cid, "--target", ",".join(targets),
           "--a-gate1", ",".join(x["gate1_preds"] for x in seeds) if len(seeds) >= 2 else best["gate1_preds"],
           "--b-gate1", str(cand_preds),
           "--a-jev", ",".join(x["jev_run"] for x in seeds) if len(seeds) >= 2 else best["jev_run"],
           "--b-jev", str(cand_jev), "--out", str(out)]
    if floor and floor.exists():
        cmd += ["--noise-floor", str(floor)]
    if bench:
        cmd += ["--a-bench", best["bench"], "--b-bench", str(bench)]
    subprocess.run(cmd, check=False, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    return json.loads(out.read_text())


def valid_weight(p: Path) -> bool:
    """A downloaded checkpoint (torch zip) or ONNX file that actually loads. Kaggle can return a 502 HTML page with
    exit 0 under the file's name (g9), so size alone is not enough."""
    if not p.exists() or p.stat().st_size < 1024:
        return False
    try:
        if p.suffix == ".onnx":
            import onnx

            onnx.load(str(p), load_external_data=False)
        else:
            import zipfile

            with zipfile.ZipFile(p) as z:
                return z.testzip() is None
        return True
    except Exception:
        return False


def recipe_key(cand: dict) -> str:
    """A candidate's recipe without its seed: data file, training, render and probe config (the probe's rule
    changes the shipped weights, g17)."""
    return json.dumps({"train_file": cand.get("train_file"), "train": cand.get("train", {}),
                       "render": cand.get("render", {}), "probe": cand.get("probe")}, sort_keys=True)


def _ratchet_const(name: str) -> float:
    return float((ROOT / "scripts/ratchet.py").read_text().split(f"{name} = ", 1)[1].split()[0])


def jev_rule() -> str:
    """The JevBench rule of the current scripts/ratchet.py (kernel ratchets made under an older rule are redone)."""
    return f"CI lower bound > {_ratchet_const('JEV_MIN_LO') * 100:+.1f} pt"


def rules_current(res: dict) -> bool:
    """A kernel ratchet is reused only when its JevBench rule and, if it has one, its anchor rule are the current
    scripts/ratchet.py's (Fable G18-5d: a ratchet made under the pre-repair anchor is redone, not reused)."""
    lo, drift = _ratchet_const("JEV_MIN_LO"), _ratchet_const("ANCHOR_MAX_DRIFT")
    anchor = res.get("criteria", {}).get("G2_anchor", {}).get("rule")
    return (res.get("criteria", {}).get("G2_jevbench", {}).get("rule") == jev_rule() and anchor in (
        None, f"vs best-ever run: CI lower bound > {lo * 100:+.1f} pt",
        f"vs best-ever run (recipe mean): delta > {drift * 100:+.1f} pt and CI lower bound > {lo * 100:+.1f} pt"))


def effective(res: dict) -> str:
    """PASS when every criterion except the not-yet-run latency bench passes."""
    st = {k: v["status"] for k, v in res["criteria"].items()}
    if "FAIL" in st.values():
        return "FAIL"
    return "PASS" if all(v == "PASS" for k, v in st.items() if k != "latency") else "PENDING"


def failed_reason(res: dict) -> str:
    bad = [k for k, v in res["criteria"].items() if v["status"] == "FAIL"]
    parts = []
    for k in bad:
        c = res["criteria"][k]
        if k == "G1_target":  # Fable C6: name the deciding clause (rule: delta < -floor and CI upper < 0)
            parts.append("G1 target " + ", ".join(
                f"{s} {v['delta']:+.3f} (" + (f"CI upper {v['ci95'][1]:+.3f} not < 0" if v["ci95"][1] >= 0
                                               else "inside the seed floor") + ")"
                for s, v in c.get("slices", {}).items()) + (f" missing {c['missing']}" if c.get("missing") else ""))
        elif k == "G1_others":  # Fable D10: the floor the delta was held against
            fl = res.get("noise_floor") if isinstance(res.get("noise_floor"), dict) else {}
            parts.append("G1 regressed " + ", ".join(
                f"{s} {v['delta']:+.3f}" + (f" > floor {fl[s]:.3f}" if s in fl else "") for s, v in c["worse"].items()))
        elif k == "G2_jevbench":
            parts.append(f"JevBench {c.get('delta', 0):+.3f} CI {c.get('ci95')}")
        elif k == "G2_anchor":  # Fable G17-8a: the anchor's numbers and its rule, as for the other clauses
            ci = c.get("ci95") or [float("nan")] * 2
            parts.append(f"JevBench anchor {c.get('delta', 0) * 100:+.1f} pt CI [{ci[0] * 100:+.1f}, "
                         f"{ci[1] * 100:+.1f}] ({c.get('rule', '')})")
        elif k == "calib_dev":
            parts.append(f"calib-dev {c['acc_b']:.3f} vs threshold {c['threshold']:.3f} (baseline {c['acc_a']:.3f})")
        elif k == "proxy_dev":
            parts.append(f"proxy A {c['acc_b']:.3f} vs threshold {c['threshold']:.3f} (baseline {c['acc_a']:.3f})")
        elif k.startswith("noul_vs_"):
            parts.append(f"{k} {c['acc_b']:.3f} vs {c['acc_a']:.3f} (needs > {c['threshold']:.3f})")
        elif k in ("rss", "rss_jevbench"):
            parts.append(f"RSS (JevBench path) {c.get('vmhwm_b_mb')} MB")
        elif k == "G1_mean_regression":
            parts.append("recipe-mean regression " + ", ".join(
                f"{sl} {v['delta']:+.3f} > baseline-only floor {v['floor_baseline_only']:.3f} (CI lower "
                f"{v['ci95'][0]:+.3f})" for sl, v in c["slices"].items() if v["worse"]))
        elif k == "promotion_2se":
            parts.append(f"selection score {c['acc_b']:.4f} vs {c['threshold']:.4f} (baseline {c['acc_a']:.4f} + "
                         f"{c['k']:g} x SE {c['se']:.4f})")
        elif k == "G1_mean_delta":
            parts.append("recipe mean over limit " + ", ".join(
                f"{sl} {v['recipe_mean']:.3f} > {v['limit']:.3f}" for sl, v in c["slices"].items() if v["worse"]))
        elif k == "G1_seed_max":
            parts.append("seed max " + ", ".join(f"{s} {e:.3f} > {c['max_error'][s]:.2f}"
                                                 for s, es in c["over"].items() for e in es))
        else:
            parts.append(k)
    return "; ".join(parts)


def archive_failure(cid: str, tr: Path, ts: str, ratchet_json: Path | None = None) -> None:
    """runs/failed_experiments/model_<cid>_<ts>/: summary, ratchet and only weights that load (WEIGHTS_PENDING lists
    the rest for the background download)."""
    dst = ROOT / f"runs/failed_experiments/model_{cid}_{ts}"
    dst.mkdir(parents=True, exist_ok=True)
    src = tr / f"gen/cands/{cid}"
    if (src / "train_summary.json").exists():
        shutil.copy(src / "train_summary.json", dst / "train_summary.json")
    missing = []
    if valid_weight(src / "ckpt.pt"):
        shutil.copy(src / "ckpt.pt", dst / "ckpt.pt")
    else:
        missing.append("ckpt.pt")
    if (src / TIER).exists():  # release files; the ONNX only when it is a real model
        shutil.copytree(src / TIER, dst / TIER, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.onnx"))
        onnx_src = src / f"{TIER}/mayaz_fp32.onnx"
        if valid_weight(onnx_src):
            shutil.copy(onnx_src, dst / f"{TIER}/mayaz_fp32.onnx")
        else:
            missing.append(f"{TIER}/mayaz_fp32.onnx")
    if missing:
        (dst / "WEIGHTS_PENDING").write_text("\n".join(missing) + "\n")
    r = ratchet_json or ROOT / f"doc/runs/ratchet_{cid}.json"
    if r.exists():
        shutil.copy(r, dst / "ratchet.json")


def group_recipes(gen: list[dict]) -> dict[str, list[dict]]:
    """Trained runs grouped by recipe (same data, training and render config; the seed does not count), keyed by the
    candidates' "recipe" name, else by the first run's cid. Crashed runs are left out. One name may not cover two
    configs, nor one config two names (P2, Fable audit 0.1-0.3: that silently dropped or merged runs)."""
    by: dict[tuple[str, str], list[dict]] = {}
    for g in gen:
        if g.get("status") == "ok":
            c = g.get("cand", {})
            by.setdefault((c.get("recipe") or "", recipe_key(c)), []).append(g)
    out: dict[str, list[dict]] = {}
    configs: dict[str, str] = {}
    for (name, key), runs in by.items():
        label = name or runs[0]["cid"]
        if label in out or (name and key in configs.values() and configs.get(label) != key):
            raise ValueError(f"recipe name collision: {label!r} names more than one config, or one config has "
                             "several names")
        out[label], configs[label] = runs, key
    return out


def recipe_vmhwm(jevs: list[Path]) -> float | None:
    """Peak VmHWM over the recipe's own JevBench runs (memory.json samples); None when a run has no samples."""
    peaks = []
    for j in jevs:
        p = Path(j) / "memory.json"
        samples = json.loads(p.read_text()).get("samples") if p.exists() else None
        if not samples:
            return None
        peaks.append(max(x["VmHWM"] for x in samples))
    return max(peaks) if peaks else None


def resolve_rss(res: dict, jevs: list[Path] | None = None) -> None:
    """P1 (Fable audit 0.1-0.3): a recipe's peak RSS is known from its JevBench runs (VmHWM sampled while the served
    model answered 231 items); judge it against the 400 MB budget instead of leaving it pending. Latency stays
    pending (allowed by effective()) until the shipped soup is benchmarked. No measurement = stays PENDING.
    Fable C5: the peak is the recipe's own runs' (the ratchet's value also covers the baseline's runs; kept as
    vmhwm_max_mb_any)."""
    crit = res.get("criteria", {})
    if crit.get("rss", {}).get("status") != "PENDING":
        return
    anyrun = crit.get("G2_jevbench", {}).get("vmhwm_max_mb_run")
    hwm = recipe_vmhwm(jevs) if jevs else None
    if hwm is None:
        hwm = anyrun
    if hwm is None or hwm != hwm:
        return
    crit["rss"] = {"status": "PASS" if hwm < RSS_MB else "FAIL", "vmhwm_b_mb": hwm, "limit_mb": RSS_MB,
                   "vmhwm_max_mb_any": anyrun, "source": "peak VmHWM of the recipe's own JevBench runs"}


def label_rss(res: dict, cids: list[str]) -> None:
    """Fable D6: the RSS criterion measures the JevBench path (requests of at most ~640 tokens), not the deployment
    path; rename it rss_jevbench (same status, still deciding) and report the server replay's peak next to it
    (doc/runs/replay_*.json, scripts/replay_server.py; reported only, PENDING until a replay of the recipe exists)."""
    crit = res.get("criteria", {})
    if "rss" in crit:
        crit["rss_jevbench"] = crit.pop("rss")
    found = {}
    for p in sorted((ROOT / "doc/runs").glob("replay_*.json")):
        for key, v in json.loads(p.read_text()).get("summary", {}).items():
            name, var = key.split("|")
            if name in cids:
                found.setdefault(var, {})[name] = v["peak_hwm_mb"]
    res["rss_replay"] = ({"status": "REPORTED", "limit_mb": RSS_MB, "peak_hwm_mb_by_variant": found,
                          "over_budget": {v: [n for n, m in d.items() if m > RSS_MB] for v, d in found.items()}}
                         if found else {"status": "PENDING", "note": "no server replay of this recipe's runs yet; "
                                        "Phase 6 reads RSS on the replay path (deployed allocator)"})


def calib_dev_recipe(accs_a: list[float], accs_b: list[float]) -> dict:
    """PLAN.md A2 criterion 6 on recipes: the candidate recipe's mean calib-dev accuracy may not fall below the
    baseline recipe's mean by more than max(0.01, 1.4826 MAD x sqrt(1/S_a + 1/S_b)) (same rule as ratchet floors)."""
    return seed_floor_criterion(accs_a, accs_b)


def proxy_score_a(path: Path) -> float | None:
    """Half-A proxy selection score of one run (scripts/proxy_eval.py "score_by_half": routing, intent, ordinal,
    multi-hop only - Gate 0.4 option 1; the other families are diagnostics and never decide)."""
    if not path.exists():
        return None
    return (json.loads(path.read_text()).get("score_by_half") or {}).get("A")


def proxy_recipe(scores_a: list[float], scores_b: list[float | None]) -> dict:
    """Fable Q1: proxy dev criterion of the recipe ratchet - the candidate recipe's mean half-A score may not fall
    below the baseline recipe's by more than its seed floor (calib_dev_recipe's rule). A run without a proxy score
    makes the criterion MISSING, so the recipe can never be promoted (no silent fallback to calib-dev)."""
    if any(x is None for x in scores_b):
        return {"status": "MISSING", "reason": "a run has no proxy dev score", "runs_without": scores_b.count(None)}
    return {**seed_floor_criterion(scores_a, scores_b), "half": "A"}


NOUL_FAMILIES = ("fact", "adequacy")  # the proxy's yes/no families (both halves; never used for selection)


def noul_score(items: list[dict], correct: dict[str, int]) -> float:
    """Fable S2 (Gen B gate "noul balanced accuracy improves"): balanced accuracy over the proxy's yes/no families,
    halves A and B together (these families never enter selection, so B is not spent), item-weighted."""
    from mayaz.proxy import proxy_score

    return proxy_score(items, correct, None, NOUL_FAMILIES)["score"]


def no_target_g1(res: dict) -> None:
    """A recipe judged without target slices (candidate "judge": true, e.g. Gen B's no-regression arms): the locked
    ratchet reads the empty list as one missing slice ""; G1 is then no-regression only (G1_others decides)."""
    t = res["criteria"]["G1_target"]
    assert t.get("missing") == [""] and not t.get("slices"), t
    res["criteria"]["G1_target"] = {"status": "PASS", "slices": {}, "missing": [],
                                    "note": "no target slices pre-registered: no-regression only (G1_others)"}


def improvement_criterion(ref: list[float | None], cand: list[float | None]) -> dict:
    """The candidate recipe's mean must exceed the reference recipe's by more than the seed floor (the calib-dev
    rule, sign reversed: a gain, not a no-regression check). A missing run score makes it MISSING."""
    if any(x is None for x in [*ref, *cand]) or not ref or not cand:
        return {"status": "MISSING", "reason": "a run has no proxy noul score"}
    c = seed_floor_criterion(ref, cand)
    return {**c, "status": "PASS" if c["acc_b"] > c["acc_a"] + c["floor"] else "FAIL",
            "threshold": c["acc_a"] + c["floor"], "delta": c["acc_b"] - c["acc_a"]}


# contrast metric -> (criterion prefix, run folder in the kernel output / best.json seed key, item files): both read
# the yes/no families (NOUL_FAMILIES) by balanced accuracy; the yes/no dev set (scripts/build_yesno_dev.py, about
# 1,500 items, engineer decision 2026-10-19) is the same metric on four times the proxy's 350 items
PROXY = tiers.proxy_set(TIER)  # Fable G32-1 G1: the tier's proxy dev set (32M: proxy-dev-32)
CONTRAST_METRICS = {"proxy_noul_bal_acc": ("noul", "proxy", f"{PROXY['dir']}/{PROXY['prefix']}"),
                    "yesno_dev_bal_acc": ("yesno", "yesno", "data/yesno_dev/yesno_dev")}
# the headline's aggregation (Fable G18-5e): proxy.score_all over the yes/no families, seed-mean of each run's score
AGGREGATION = "seed mean of score_all: item-count-weighted mean of per-family balanced accuracies"


def contrast_criteria(recipe: str, spec: dict, scores: dict[str, list[float | None]]) -> dict:
    """Pre-registered contrasts (candidate "contrast": {"metric": a CONTRAST_METRICS key, "over": [references]}):
    one criterion per reference, recipe vs reference on the metric. The reference "baseline" is the incumbent's
    seeds (best.json; Fable B2), so a recipe without a within-generation control still has to show a gain."""
    prefix = CONTRAST_METRICS[spec.get("metric")][0]
    return {f"{prefix}_vs_{ref}": improvement_criterion(scores.get(ref) or [None], scores[recipe])
            for ref in spec["over"]}


# Fable B10: a selection family built by the same generator as a training block is in-distribution for any mix that
# holds the block (g11: proxy A +8 pt from multi_hop_long alone, JevBench flat); it leaves the selection score of a
# generation in which the baseline or any recipe trains on that block
FAMILY_TRAIN_BLOCK = PROXY["family_train_block"]  # per proxy set (tiers.PROXY_SETS)
# Fable Q5: proxy sources that are in every V2 mix through the V1 base; the added blocks count by their own name
BASE_SOURCES = ("massive", "clinc150", "boolq", "amazon_reviews")


def train_report(train_file: str) -> dict:
    """The data report of a training file (data/mayaz_v2_17m/report_<stem>.json): blocks and sha256 (Fable B12)."""
    # 17M files and r9 live in DATA_DIR; the 32M mixes in data/mayaz_v2_32m (Fable Phase 1 audit P1-5)
    name = f"report_{Path(train_file).stem}.json"
    p = next((d / name for d in (DATA_DIR, ROOT / "data/mayaz_v2_32m") if (d / name).exists()), DATA_DIR / name)
    if train_file and not p.exists() and TIER != "mayaz-17m":  # Fable G32-1 G7: no silent null sha at 32M
        raise SystemExit(f"no data report {p}")
    d = json.loads(p.read_text()) if p.exists() else {}
    sha = d.get("sha256")
    return {"file": train_file, "blocks": sorted(d.get("by_block") or {}),
            "sha256": sha if isinstance(sha, str) else (sha or {}).get("train")}


def baseline_cand(seeds: list[dict]) -> dict | None:
    """The incumbent's candidate spec, from the generation spec that names its first seed."""
    for p in sorted((R / "generations").glob("g*.json")):
        if p.name.endswith(".amend.json"):
            continue
        for c in json.loads(p.read_text()):
            if c.get("cid") == seeds[0]["id"]:
                return c
    return None


def baseline_train_file(seeds: list[dict]) -> str | None:
    """The incumbent's training file, from the generation spec that names its first seed."""
    c = baseline_cand(seeds)
    return None if c is None else c.get("train_file", "train.jsonl")


NEEDLE_SUITE = ROOT / "data/gate1/suites/needle.jsonl"
PAWS_SUITE = ROOT / "data/gate1/suites/paws.jsonl"
NEEDLE_SOURCE = ROOT / "data/mayaz_v1/calib_dev.jsonl"  # build_gate1.needle_items: the needle is this item's state
_VISIBLE: dict[str, frozenset[str]] = {}


def needle_visible(render: dict | None) -> frozenset[str]:
    """Fable C3: ids of the Gate 1 needle items whose needle (the calib-dev item's own state, inner tokens) lies whole
    inside the state tokens the render keeps. Deterministic from the render config and the locked suite (512 head-only:
    103 of 240; 1,024: 160; 512 select: 77). The suite is read, never changed; no evaluator is involved."""
    key = json.dumps(render or {}, sort_keys=True)
    if key not in _VISIBLE:
        from mayaz.model.render import RenderConfig, TextEncoder, render_item
        from mayaz.text import option_text, state_text

        tok, cfg = TextEncoder(), RenderConfig.from_dict(render)
        src = {}
        for x in open(NEEDLE_SOURCE):
            it = json.loads(x)
            src[it["id"]] = it["state"]
        vis = set()
        for x in open(NEEDLE_SUITE):
            it = json.loads(x)
            nd = tok.ids(state_text(src[it["group"]]))[1:-1]
            opts = [{"key": o["key"], "text": option_text(it["type"], o["key"], o.get("description"))}
                    for o in it["options"]]
            r = render_item({"type": it["type"], "state": it["state"], "question": it["question"], "options": opts},
                            tok, cfg)
            kept, n = r.input_ids[1:1 + r.state_len], len(nd)
            if any(kept[i:i + n] == nd for i in range(len(kept) - n + 1)):
                vis.add(it["id"])
        _VISIBLE[key] = frozenset(vis)
    return _VISIBLE[key]


def needle_split(preds: list[Path], visible: frozenset[str]) -> dict | None:
    """Fable C3 (reported, never decides): per-run needle accuracy on the window-visible and hidden items."""
    if not preds or not all(Path(p).exists() for p in preds):
        return None
    gold = {it["id"]: it["gold"] for it in map(json.loads, open(NEEDLE_SUITE))}
    out = {}
    for name, keep in (("visible", True), ("hidden", False)):
        ids = {i for i in gold if (i in visible) == keep}
        accs = []
        for p in preds:
            rows = [r for r in map(json.loads, open(p)) if r["id"] in ids]
            accs.append(float(np.mean([r["choice"] == gold[r["id"]] for r in rows])) if rows else None)
        out[name] = {"n": len(ids), "acc": None if None in accs else float(np.mean(accs)), "accs": accs}
    out["source_sha256"] = file_sha256(NEEDLE_SOURCE)  # Fable D8: the split rests on this unlocked file
    return out


def paws_split(preds: list[Path]) -> dict | None:
    """Fable post-g18 G18-3 (reported, never decides): per-run Gate 1 PAWS error on the same-bag-of-words half (the
    word-scrambled, adversarial items) and the rest."""
    if not preds or not all(Path(p).exists() for p in preds):
        return None
    suite = {it["id"]: it for it in map(json.loads, open(PAWS_SUITE))}
    out = {}
    for name, keep in (("same_bag", True), ("different_bag", False)):
        ids = {i for i, it in suite.items() if bool(it["meta"].get("same_bag_of_words")) == keep}
        errs = []
        for p in preds:
            rows = [r for r in map(json.loads, open(p)) if r["id"] in ids]
            errs.append(float(np.mean([r["choice"] != suite[r["id"]]["gold"] for r in rows])) if rows else None)
        out[name] = {"n": len(ids), "error": None if None in errs else float(np.mean(errs)), "errors": errs}
    return out


def file_sha256(p: Path) -> str | None:
    import hashlib

    if not Path(p).exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def mean_regression_criterion(items: list[dict], preds_as: list[dict], preds_bs: list[dict], slices: list[str],
                              n_boot: int = 500) -> dict:
    """Engineer decision 2026-10-25 (Fable post-g19 G19-2 / G19-4), pre-registered by amendment "mean_regression":
    per slice, FAIL when the recipe's seed-mean error exceeds the baseline's by more than the floor from the
    baseline's seeds alone (so the candidate's own collapses cannot widen it, as the pooled floor did in g19) AND
    the group-bootstrap CI of the delta (the locked recipe_bootstrap on that slice's items) lies above 0. With
    G1_stability (one collapse of four allowed) it replaces the absolute per-seed bound (G1_seed_max) where an
    amendment says so."""
    from mayaz.eval import gate1 as G

    out = {}
    for s in slices:
        its = [it for it in items if it["benchmark"] == s]
        b = G.recipe_bootstrap(its, preds_as, preds_bs, n=n_boot)[s]
        floor = max(0.01, G.robust_scale([b["errors_a"]]) * float(np.sqrt(1 / b["seeds_a"] + 1 / b["seeds_b"])))
        out[s] = {**b, "floor_baseline_only": floor, "worse": bool(b["delta"] > floor and b["ci95"][0] > 0)}
    return {"status": "FAIL" if any(v["worse"] for v in out.values()) else "PASS", "slices": out,
            "rule": "recipe mean delta > baseline-only seed floor and group-bootstrap CI lower bound > 0"}


def seed_max_criterion(summaries: list[dict], max_error: dict[str, float]) -> dict:
    """Fable C7 (pre-registered by amendment "seed_max_error"): no candidate seed above the absolute error bound on
    the named Gate 1 slices, so a collapsed seed in the yardstick is not inherited as an allowance."""
    over = {s: [x[s]["error"] for x in summaries if x[s]["error"] > m] for s, m in max_error.items()}
    over = {s: es for s, es in over.items() if es}
    return {"status": "FAIL" if over else "PASS", "max_error": max_error, "over": over,
            "errors_b": {s: [x[s]["error"] for x in summaries] for s in max_error}}


def promotion_criterion(scores_a: list[float], scores_b: list[float | None], k: float = 2.0) -> dict:
    """Roadmap 32M §1 promotion (Fable G32-1 G3: the judge now applies the rule the roadmap states): the candidate
    recipe's mean selection score beats the incumbent's by >= k x SE, SE = pooled seed SD / sqrt(4) (pooled over both
    recipes' seeds around their own means; sqrt of the candidate's seed count, 4 in every decided arm)."""
    if any(x is None for x in scores_b) or len(scores_a) < 2 or len(scores_b) < 2:
        return {"status": "MISSING", "reason": "a run has no selection score, or < 2 seeds a side"}
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    sd = float(np.sqrt((((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / (len(a) + len(b) - 2)))
    se = sd / np.sqrt(len(b))
    return {"status": "PASS" if b.mean() - a.mean() >= k * se else "FAIL", "acc_a": float(a.mean()),
            "acc_b": float(b.mean()), "delta": float(b.mean() - a.mean()), "pooled_sd": sd, "se": float(se), "k": k,
            "threshold": float(a.mean() + k * se), "score": "proxy selection score, half A (tier proxy set)"}


def mean_delta_criterion(base_errors: dict[str, list[float]], summaries: list[dict],
                         max_delta: dict[str, float]) -> dict:
    """Fable G32-1 G5 (pre-registered by amendment "mean_max_delta"): the recipe-mean Gate 1 error on the named
    slices may exceed the baseline recipe's mean by at most an absolute margin (not the MAD floor, which four
    unstable baseline seeds widen to .149 on injection)."""
    out = {}
    for sl, m in max_delta.items():
        a, b = float(np.mean(base_errors[sl])), float(np.mean([x[sl]["error"] for x in summaries]))
        out[sl] = {"baseline_mean": a, "recipe_mean": b, "limit": a + m, "worse": b > a + m}
    return {"status": "FAIL" if any(v["worse"] for v in out.values()) else "PASS", "max_delta": max_delta,
            "slices": out}


def excluded_families(blocks: list[list[str]]) -> list[str]:
    """Fable B10: selection families out of this generation's selection score (any side trains on their block)."""
    held = {b for bs in blocks for b in bs}
    return sorted(f for f, b in FAMILY_TRAIN_BLOCK.items() if b in held)


def selection_a(path: Path, items: list[dict], exclude: list[str]) -> float | None:
    """proxy_score_a, recomputed from the run's per-item correctness without the excluded families (Fable B10)."""
    if not path.exists():
        return None
    tiers.check_proxy_scores(json.loads(path.read_text()), TIER)  # Fable G32-1 G1: never the other tier's set
    if not exclude:
        return proxy_score_a(path)
    from mayaz.proxy import SELECTION_FAMILIES, proxy_score

    fams = tuple(f for f in SELECTION_FAMILIES if f not in exclude)
    return proxy_score(items, json.loads(path.read_text())["correct"], "A", fams)["score"]


def proxy_split(items: list[dict], runs: list[dict | None], blocks: list[str]) -> dict | None:
    """Fable Q5 (reported, never decides): recipe-mean proxy score (A + B, all families) on items whose source is in
    this mix vs not in it (V1 base sources plus the added blocks by name)."""
    if not runs or None in runs or not items:
        return None
    from mayaz.proxy import proxy_score

    src = set(blocks) | (set(BASE_SOURCES) if "base" in blocks else set())
    out = {}
    for name, keep in (("in_training", True), ("unseen", False)):
        xs = [it for it in items if (it["source"] in src) == keep]
        out[name] = {"score": float(np.mean([proxy_score(xs, c)["score"] for c in runs])) if xs else None,
                     "n": len(xs), "families": sorted({it["meta"]["family"] for it in xs})}
    return out


def _noul_arrays(items: list[dict]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    xs = [it for it in items if it["meta"]["family"] in NOUL_FAMILIES]
    return xs, np.array([it["meta"]["family"] for it in xs]), np.array([it["gold"] for it in xs])


def _bal_acc_rows(c: np.ndarray, fam: np.ndarray, gold: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """noul_score of each run (rows of c) on the item multiset idx: per-family balanced accuracy, item-weighted."""
    tot, n = np.zeros(len(c)), 0
    for f in np.unique(fam[idx]):
        sel = idx[fam[idx] == f]
        tot += len(sel) * np.mean([c[:, sel[gold[sel] == g]].mean(1) for g in np.unique(gold[sel])], 0)
        n += len(sel)
    return tot / n


def contrast_diagnostics(items: list[dict], ref: list[dict], cand: list[dict], n_boot: int = 2000,
                         seed: int = 0) -> dict:
    """Fable B1 (reported, never decides): item-bootstrap 95% CI of the recipe-mean noul difference (cand - ref; items
    resampled within family, the same resample for every run), the difference per family, and the minimum detectable
    effect 2.8 x bootstrap SE (two-sided 5%, 80% power). ref / cand: each run's proxy "correct" map."""
    xs, fam, gold = _noul_arrays(items)
    c = np.array([[r[it["id"]] for it in xs] for r in [*ref, *cand]], dtype=float)
    k = len(ref)

    def diff(idx: np.ndarray) -> float:
        v = _bal_acc_rows(c, fam, gold, idx)
        return float(v[k:].mean() - v[:k].mean())

    full = np.arange(len(xs))
    rng = np.random.default_rng(seed)
    by_f = [np.flatnonzero(fam == f) for f in np.unique(fam)]
    boots = np.array([diff(np.concatenate([rng.choice(ix, len(ix)) for ix in by_f])) for _ in range(n_boot)])
    se = float(boots.std(ddof=1))
    return {"delta": diff(full), "ci95_items": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "se_items": se, "mde": 2.8 * se, "n_boot": n_boot,
            "by_family": {str(f): diff(np.flatnonzero(fam == f)) for f in np.unique(fam)},
            "by_family_metric": "balanced accuracy delta (cand - ref), per family",  # Fable G17-8f
            "n_by_family": {str(f): int((fam == f).sum()) for f in np.unique(fam)}}


def attempts_against(best_id: str, gen: str) -> int:
    """Fable B2: how many recipes have now been judged against this incumbent (earlier judged_*.json + this one)."""
    n = 0
    for p in R.glob("judged_*.json"):
        d = json.loads(p.read_text())
        if d.get("gen") != gen and d.get("against") == best_id:
            n += sum(r.get("verdict") != "NOT_JUDGED" for r in d.get("recipes", []))
    return n


def seed_floor_criterion(accs_a: list[float], accs_b: list[float]) -> dict:
    from mayaz.eval.gate1 import robust_scale

    a, b = float(np.mean(accs_a)), float(np.mean(accs_b))
    f = float(np.sqrt(1 / len(accs_a) + 1 / len(accs_b)))
    floor = max(0.01, robust_scale([accs_a, accs_b]) * f)
    base = max(0.01, robust_scale([accs_a]) * f)  # Fable D4: reported, the pooled floor decides
    return {"status": "PASS" if b >= a - floor else "FAIL", "acc_a": a, "acc_b": b, "floor": floor,
            "threshold": a - floor, "seeds_a": len(accs_a), "seeds_b": len(accs_b), "floor_decides": "pooled",
            "floor_baseline_only": base, "would_pass_baseline_floor": b >= a - base}


def gate1_floor_report(res: dict, base_errors: dict[str, list[float]]) -> dict:
    """Fable D4 (reported, never decides): per Gate 1 slice, the pooled floor the locked ratchet used next to the
    floor from the baseline's seeds alone (an unstable candidate cannot widen it), and where the outcome would
    differ. A slice's CI is known only for targets and regressions the ratchet listed; elsewhere a delta within
    both floors passes under both. A delta between them on a slice the ratchet passed means its CI included 0 under
    the pooled floor: "passed_by_ci_pooled" (Fable G17-8c). A delta between the floors that the pooled floor's
    width passed (the ratchet never consulted a CI) is "passed_by_pooled_floor" (Fable G18-5c / G19-4);
    "ci_not_recorded" only when nothing is known."""
    from mayaz.eval.gate1 import robust_scale

    pooled = res.get("noise_floor") if isinstance(res.get("noise_floor"), dict) else {}
    runs = res.get("gate1_summary_bs") or []
    crit = res.get("criteria", {})
    known = {**crit.get("G1_target", {}).get("slices", {}), **crit.get("G1_others", {}).get("worse", {})}
    targets = set(res.get("targets") or [])
    out = {}
    for s, ea in sorted(base_errors.items()):
        if s == "order" or not runs or s not in runs[0]:
            continue
        eb = [r[s]["error"] for r in runs]
        f = float(np.sqrt(1 / len(ea) + 1 / len(eb)))
        base = max(0.01, robust_scale([ea]) * f)
        delta = float(np.mean(eb) - np.mean(ea))
        row = {"delta": delta, "floor_pooled": pooled.get(s), "floor_baseline_only": base}
        ci = known.get(s, {}).get("ci95")
        if s in targets:
            row["would_pass_baseline_floor"] = bool(ci is not None and delta < -base and ci[1] < 0)
        elif delta <= base:
            row["would_pass_baseline_floor"] = True
        elif pooled.get(s) is not None and delta <= pooled[s]:
            row["would_pass_baseline_floor"] = "passed_by_pooled_floor"
        elif ci is not None:
            row["would_pass_baseline_floor"] = not ci[0] > 0
        elif crit.get("G1_others", {}).get("status") in ("PASS", "FAIL") and s not in known:
            row["would_pass_baseline_floor"] = "passed_by_ci_pooled"
        else:
            row["would_pass_baseline_floor"] = "ci_not_recorded"
        out[s] = row
    return {"floor_decides": "pooled", "slices": out}


def baseline_gate1_errors(seeds: list[dict]) -> dict[str, list[float]]:
    from mayaz.eval import gate1 as G

    if not all((ROOT / x["gate1_preds"]).exists() for x in seeds):
        return {}
    items = [json.loads(x) for p in sorted((ROOT / "data/gate1/suites").glob("*.jsonl")) for x in open(p) if x.strip()]
    sums = [G.summarize(items, {r["id"]: r for r in map(json.loads, open(ROOT / x["gate1_preds"]))}) for x in seeds]
    return {s: [m[s]["error"] for m in sums] for s in sums[0]}


JEV_LEN_BUCKETS = ((0, 200), (200, 400), (400, 10**9))
TRANSFER_FAMILIES = ("multi_hop_long", "extraction")


def transfer_readings(proxy_paths: list[Path], jev_runs: list[Path]) -> dict:
    """Fable D2 (reported, never decides; JevBench is never used for selection): long-input readings beyond the
    needle template - the proxy's multi_hop_long and extraction families and JevBench accuracy by input length -
    as seed means with the per-seed values."""
    fam = {f: [] for f in TRANSFER_FAMILIES}
    for p in proxy_paths:
        d = json.loads(Path(p).read_text()) if Path(p).exists() else {}
        for f in TRANSFER_FAMILIES:
            fam[f].append(d.get("score_by_family", {}).get(f))
    jev = {f"{lo}-{hi if hi < 10**9 else 'up'}": [] for lo, hi in JEV_LEN_BUCKETS}
    for r in jev_runs:
        rows = [json.loads(x) for x in open(Path(r) / "results.jsonl")] if (Path(r) / "results.jsonl").exists() else []
        for (lo, hi), k in zip(JEV_LEN_BUCKETS, jev, strict=True):
            c = [bool(x.get("correct")) for x in rows if lo <= (x.get("usage") or {}).get("input_tokens", -1) < hi]
            jev[k].append(float(np.mean(c)) if c else None)

    def mean(v):
        return None if not v or None in v else float(np.mean(v))
    return {"proxy": {f: {"mean": mean(v), "runs": v} for f, v in fam.items()},
            "jevbench_by_input_tokens": {k: {"mean": mean(v), "runs": v} for k, v in jev.items()}}


def probe_report(runs: list[dict]) -> dict | None:
    """The per-epoch injection probe (mayaz.train.probe) of each run: the rule, the epoch shipped, the trace."""
    ps = [(g["cid"], g.get("probe")) for g in runs]
    if not any(p for _, p in ps):
        return None
    return {cid: None if not p else {
        "rule": p.get("rule"), "rolled_back": p.get("rolled_back"), "shipped_epoch": p.get("shipped_epoch"),
        "recall_by_epoch": [t["recall_at_95_benign"] for t in p.get("trace", [])],
        "bal_acc_by_epoch": [t["balanced_accuracy"] for t in p.get("trace", [])],
        "probe_items": (p.get("split") or {}).get("probe_items")} for cid, p in ps}


def trace_report(runs: list[dict]) -> dict | None:
    """The per-epoch training trace (mayaz.train.probe, g18 on; recorded only, the last epoch is always shipped): per
    run, each traced block's training-item accuracy by epoch, injection recall at 95 % benign pass, calib-dev."""
    ts = [(g["cid"], g.get("trace")) for g in runs]
    if not any(t for _, t in ts):
        return None
    out = {}
    for cid, t in ts:
        if not t:
            out[cid] = None
            continue
        rows = t.get("trace", [])
        out[cid] = {b: [r[b]["accuracy"] for r in rows] for b in t.get("blocks", [])}
        if "injection" in t.get("blocks", []):
            out[cid]["injection_recall_at_95"] = [r["injection"].get("recall_at_95_benign") for r in rows]
        if t.get("calib_dev"):
            out[cid]["calib_dev"] = [r["calib_dev"]["accuracy"] for r in rows]
    return out


def gpu_start(csv: Path | None) -> str | None:
    """Fable G18-4 / G20-4: the first gpu_util.csv sample (nvidia-smi, UTC) with non-zero utilisation - when the
    kernel's training actually started."""
    if not csv or not Path(csv).exists():
        return None
    with open(csv) as f:
        for line in f:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[2].endswith("%") and parts[2] != "0 %":
                return parts[0].split(".")[0].replace("/", "-").replace(" ", "T") + "Z"
    return None


def record_times(amend: str | None, jevs: list[Path], gpu_csv: Path | None = None) -> dict:
    """Fable D10 / B9: when the amendment was committed, when the kernel's GPUs first worked (gpu_util.csv) and when
    the recipe's first JevBench row was written, so "recorded before results" can be checked from the record (UTC,
    ISO 8601)."""
    out = {"amendment_committed": None, "first_gpu_use": gpu_start(gpu_csv), "first_jevbench_row": None}
    if amend:
        r = subprocess.run(["git", "-C", str(ROOT), "log", "--diff-filter=A", "-1", "--format=%cI", "--", amend],
                           capture_output=True, text=True)
        if r.stdout.strip():  # Fable G17-8b: one time zone in the record (UTC, like the JevBench row)
            from datetime import UTC, datetime
            out["amendment_committed"] = datetime.fromisoformat(r.stdout.strip()).astimezone(UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
    ts = [json.loads(x)["ts"] for j in jevs if (Path(j) / "results.jsonl").exists()
          for x in open(Path(j) / "results.jsonl") if x.strip()]
    if ts:
        out["first_jevbench_row"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(min(ts)))
    if out["amendment_committed"] and out["first_jevbench_row"]:
        from datetime import datetime
        out["amendment_before_results"] = (datetime.fromisoformat(out["amendment_committed"].replace("Z", "+00:00"))
                                           < datetime.fromisoformat(out["first_jevbench_row"].replace("Z", "+00:00")))
    if out["amendment_committed"] and out["first_gpu_use"]:
        out["amendment_before_gpu"] = out["amendment_committed"] < out["first_gpu_use"]
    return out


def apply_amendment(gen: list[dict], amend: dict) -> list[dict]:
    """A dated judging amendment recorded before the generation's results exist (e.g. g10: no-regression only, as the
    roadmap gate says): "targets" / "judge" replace every candidate's; the kernel's generation.json is not changed."""
    keys = {k: amend[k] for k in ("targets", "judge", "contrast", "seed_max_error", "mean_regression",
                                  "mean_max_delta") if k in amend}
    return [{**g, "cand": {**g.get("cand", {}), **keys}} for g in gen]


def pick_recipe(passed: list[dict], prefer: str | None = None) -> dict:
    """Promotion among passing recipes: proxy dev half-A mean, then calib-dev mean. JevBench never decides (engineer
    decision 2026-10-15: it is a no-regression gate only). A recipe without a proxy score cannot be promoted
    (Fable Q1): it never reaches PASS, and this refuses it if it does."""
    if any(r.get("proxy_dev") is None for r in passed):
        raise SystemExit("refusing to promote: a passing recipe has no proxy dev score (Fable Q1)")
    for r in passed:  # an amendment's preferred recipe wins whenever it passes (engineer decision, pre-registered)
        if prefer and r["recipe"] == prefer:
            return r
    return max(passed, key=lambda r: (r["proxy_dev"], r["calib_dev"]))


JEV_SPLITS = {"easy": 48, "original": 72, "hard": 111}  # JevBench public-231 by task_id prefix (roadmap §7)
TARGET_TOTAL = 135  # roadmap §7: the public-231 total the 32M target needs
COLLAPSE = 0.40  # Gate 1 injection error above which a seed counts as collapsed (17M F11; ratchet G1_stability)


def paws_hedging(preds: Path) -> dict | None:
    """17M FAILURE_MODES F12 (Fable G32-1 G8c): share of Gate 1 PAWS items with P(yes) in [.2, .8], and the yes-rate."""
    if not Path(preds).exists():
        return None
    ids = {json.loads(x)["id"] for x in open(PAWS_SUITE) if x.strip()}
    rows = [r for r in map(json.loads, open(preds)) if r["id"] in ids]
    py = np.array([r["probs"]["true"] for r in rows])
    return {"n": len(rows), "share": float(np.mean((py >= .2) & (py <= .8))),
            "yes_rate": float(np.mean([r["choice"] == "true" for r in rows]))}


def jev_correct_by_split(run: Path) -> dict | None:
    p = Path(run) / "results.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(x) for x in open(p) if x.strip()]
    out = {k: sum(bool(r["correct"]) for r in rows if r["task_id"].startswith(f"{k}-")) for k in JEV_SPLITS}
    return {**out, "n": len(rows)}


def target_arithmetic(jev_runs: dict[str, Path]) -> dict:
    """Roadmap §7 row (Fable G32-1 G8d): per-seed correct counts on easy / original / hard and the seed-mean totals
    against the target. Self-run on JevBench public items, unofficial; tracked, never selects."""
    by = {cid: jev_correct_by_split(r) for cid, r in jev_runs.items()}
    by = {c: v for c, v in by.items() if v}
    if not by:
        return {}
    mean = {k: float(np.mean([v[k] for v in by.values()])) for k in JEV_SPLITS}
    return {"label": "roadmap §7 row; Self-run on JevBench public items, unofficial; tracked, never selects",
            "correct_by_seed_easy_original_hard": {c: [v[k] for k in JEV_SPLITS] for c, v in by.items()},
            **{k: mean[k] / n for k, n in JEV_SPLITS.items()},
            "easy_plus_original_of_120": mean["easy"] + mean["original"], "hard_of_111": mean["hard"],
            "total_of_231": sum(mean.values()), "target_total": TARGET_TOTAL,
            "gap": TARGET_TOTAL - sum(mean.values())}


def recipe_summary(runs: dict[str, dict]) -> dict:
    """Seed means from full-precision run values (Fable G32-1 G8a), the calib-dev seed SD / SE, injection collapses
    and each seed's weakest injection wording (G5)."""
    rs = list(runs.values())

    def mean(k: str) -> float | None:
        v = [r.get(k) for r in rs]
        return None if any(x is None for x in v) else float(np.mean(v))

    cd = [r["calib_dev"] for r in rs]
    sd = float(np.std(cd, ddof=1)) if len(cd) > 1 else None
    slices = sorted(set.intersection(*(set(r.get("gate1_error") or {}) for r in rs))) if rs else []
    return {"seeds": list(runs), "calib_dev": float(np.mean(cd)), "calib_dev_seed_sd": sd,
            "calib_dev_se": sd / np.sqrt(len(cd)) if sd is not None else None,
            "jevbench": mean("jevbench_accuracy"), "proxy_A": mean("proxy_A"), "proxy_B": mean("proxy_B"),
            "proxy_A_seeds": [r.get("proxy_A") for r in rs], "proxy_B_seeds": [r.get("proxy_B") for r in rs],
            "yesno_bal_acc": mean("yesno_bal_acc"), "yesno_bal_acc_seeds": [r.get("yesno_bal_acc") for r in rs],
            "gate1_error": {k: float(np.mean([r["gate1_error"][k] for r in rs])) for k in slices},
            "injection_error_by_seed": [r.get("gate1_error", {}).get("injection") for r in rs],
            "injection_collapses_over_40": sum((r.get("gate1_error", {}).get("injection") or 0) > COLLAPSE for r in rs),
            "injection_min_wording_recall_by_seed": [r.get("injection_min_wording_recall") for r in rs],
            "rss_jevbench_peak_mb": [r.get("rss_jevbench_peak_mb") for r in rs]}


def baseline_run(g: dict, gr: Path, proxy_dir: Path, items: list[dict]) -> dict:
    """One run's readings from the raw kernel files (calib-dev from generation.json at full precision)."""
    from mayaz.eval import gate1 as G

    cid = g["cid"]
    preds = gr / f"gate1/{cid}/preds_{TIER}_s0.jsonl"
    jev = gr / f"jevbench/{cid}/{TIER}-C"
    summ = G.summarize(items, {r["id"]: r for r in map(json.loads, open(preds))}) if preds.exists() else {}
    jrows = [json.loads(x) for x in open(jev / "results.jsonl") if x.strip()] if (jev / "results.jsonl").exists() \
        else []
    pf = proxy_dir / f"{cid}.json"
    proxy = json.loads(pf.read_text()) if pf.exists() else None
    if proxy:
        tiers.check_proxy_scores(proxy, TIER)
    yn = gr / f"yesno/{cid}.json"
    yes = json.loads(yn.read_text()) if yn.exists() else None
    wording = (summ.get("injection") or {}).get("recall_by_wording") or {}
    return {"calib_dev": (g.get("calib_dev") or {}).get("accuracy"),
            "gate1_error": {k: v["error"] for k, v in summ.items()},
            "injection_recall_by_wording": wording or None,
            "injection_min_wording_recall": min(wording.values()) if wording else None,
            "jevbench_accuracy": float(np.mean([bool(r["correct"]) for r in jrows])) if jrows else None,
            "rss_jevbench_peak_mb": recipe_vmhwm([jev]),
            "proxy_A": (proxy or {}).get("score_by_half", {}).get("A"),
            "proxy_B": (proxy or {}).get("score_by_half", {}).get("B"),
            "yesno_accuracy": (yes or {}).get("accuracy"), "yesno_bal_acc": (yes or {}).get("score_all"),
            "paws_hedging": paws_hedging(preds), "train_s": g.get("train_s")}


CARRIED = ("decision", "provenance", "releasable", "releasable_reason", "vs_17m_reference", "kernel", "wall_s",
           "yesno_note")


def judge_baseline(a, gens: list[tuple[list[dict], Path, Path]]) -> dict:
    """--baseline (Fable G32-1 G3): the record of a generation that sets a tier's first baseline, written from the
    raw kernel files instead of by hand. Nothing is compared or promoted: every recipe's runs (across the given
    kernels) are read and aggregated; the narrative "decision" an earlier record carried is kept, labelled."""
    items = [json.loads(x) for q in sorted((ROOT / "data/gate1/suites").glob("*.jsonl")) for x in open(q) if x.strip()]
    runs, jevs, groups = {}, {}, {}
    for gen, _tr, gr in gens:
        proxy_dir = Path(a.proxy_dir) if a.proxy_dir else gr / "proxy"
        for g in gen:
            if g.get("status") != "ok" or (a.recipes and g["cand"].get("recipe") not in a.recipes.split(",")):
                continue
            runs[g["cid"]] = baseline_run(g, gr, proxy_dir, items)
            jevs[g["cid"]] = gr / f"jevbench/{g['cid']}/{TIER}-C"
            groups.setdefault(g["cand"].get("recipe") or g["cid"], []).append(g["cid"])
    recipes = {r: recipe_summary({c: runs[c] for c in cids}) for r, cids in groups.items()}
    for r, cids in groups.items():
        recipes[r]["target_arithmetic"] = target_arithmetic({c: jevs[c] for c in cids})
    out_path = R / f"judged_{a.gen}.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    out = {"gen": a.gen, "mode": "baseline", "tier": TIER,
           "assembled_by": "scripts/v2_judge_generation.py --baseline (Fable G32-1 G3)",
           "train_runs": [str(tr) for _, tr, _ in gens], "gate_runs": [str(gr) for _, _, gr in gens],
           "proxy_set": PROXY["name"], "proxy_dir": a.proxy_dir,
           "jevbench_label": "Self-run on JevBench public items, unofficial",
           "runs": runs, "recipes": recipes,
           "times": record_times(getattr(a, "amend", None), list(jevs.values()),
                                 gens[-1][2] / "gpu_util.csv"),
           "amendment": getattr(a, "amendment", None),
           **{k: prev[k] for k in CARRIED if k in prev},
           "carried_from_previous_record": [k for k in CARRIED if k in prev]}
    out_path.write_text(json.dumps(out, indent=1, default=float))
    return out


def judge_recipes(a, best: dict, gen: list[dict], tr: Path, gr: Path, ts: str) -> None:
    """--by-recipe (engineer decisions 2026-10-15): each recipe's runs together against the baseline recipe's seeds
    (best.json "seeds"), one ratchet per recipe, promotion by proxy-dev then calib-dev mean."""
    seeds = best.get("seeds") or []
    if len(seeds) < 2:
        raise SystemExit("--by-recipe needs best.json 'seeds' with >= 2 runs of the baseline recipe")
    pfiles = [ROOT / f"{PROXY['dir']}/{PROXY['prefix']}_{h}.jsonl" for h in ("A", "B")]
    pitems = [json.loads(x) for f in pfiles if f.exists() for x in open(f) if x.strip()]
    base_train = train_report(baseline_train_file(seeds) or "")
    reports = {r: train_report(runs[0]["cand"].get("train_file", "train.jsonl"))
               for r, runs in group_recipes(gen).items()}
    exclude = excluded_families([base_train["blocks"], *(x["blocks"] for x in reports.values())])
    base_proxy = [selection_a(ROOT / x["proxy"], pitems, exclude) if x.get("proxy") else None for x in seeds]
    if any(x is None for x in base_proxy):
        raise SystemExit("--by-recipe needs a proxy dev score (best.json seeds[].proxy) for every baseline seed")
    base_correct = [json.loads((ROOT / x["proxy"]).read_text()).get("correct") for x in seeds]
    base_g1 = baseline_gate1_errors(seeds)
    base_transfer = transfer_readings([ROOT / x["proxy"] for x in seeds], [ROOT / x["jev_run"] for x in seeds])
    rows, judged, passed = [], [], []
    noul: dict[str, list[float | None]] = {}
    correct: dict[str, list[dict | None]] = {}
    spec = next((g["cand"]["contrast"] for g in gen if g.get("cand", {}).get("contrast")), None)
    prefix, folder, files = CONTRAST_METRICS[spec["metric"]] if spec else (None, None, None)
    if spec:
        citems = [json.loads(x) for h in ("A", "B") for x in open(ROOT / f"{files}_{h}.jsonl") if x.strip()]
        if any(not x.get(folder) for x in seeds):
            raise SystemExit(f"contrast {spec['metric']} needs best.json seeds[].{folder} for every baseline seed")
        groups = {**{r: [gr / f"{folder}/{g['cid']}.json" for g in runs] for r, runs in group_recipes(gen).items()},
                  "baseline": [ROOT / x[folder] for x in seeds]}
        for rname, ps in groups.items():
            correct[rname] = [json.loads(p.read_text())["correct"] if p.exists() else None for p in ps]
            noul[rname] = [None if c is None else noul_score(citems, c) for c in correct[rname]]
    for rname, runs in group_recipes(gen).items():
        targets = runs[0]["cand"].get("targets") or []
        rid = rname if rname.startswith(f"{a.gen}-") else f"{a.gen}-{rname}"
        # P11: a run without Gate 1 predictions or a complete JevBench run is dropped from its recipe, not fatal
        dropped = [g["cid"] for g in runs
                   if not (gr / f"gate1/{g['cid']}/preds_{TIER}_s0.jsonl").exists()
                   or not (gr / f"jevbench/{g['cid']}/{TIER}-C/results.jsonl").exists()]
        runs = [g for g in runs if g["cid"] not in dropped]
        cids = [g["cid"] for g in runs]
        preds = [gr / f"gate1/{c}/preds_{TIER}_s0.jsonl" for c in cids]
        jevs = [gr / f"jevbench/{c}/{TIER}-C" for c in cids]
        calib = [(g.get("calib_dev") or {}).get("accuracy") for g in runs]
        proxy = [selection_a(gr / f"proxy/{c}.json", pitems, exclude) for c in cids]
        run_correct = [json.loads(p.read_text()).get("correct") if p.exists() else None
                       for p in (gr / f"proxy/{c}.json" for c in cids)]
        if (not targets and not runs[0]["cand"].get("judge")) or len(runs) < 2:
            verdict, res = "NOT_JUDGED", {"reason": "replicates only, or < 2 complete runs"}
        else:
            out = ROOT / f"doc/runs/ratchet_{rid}.json"
            pre = Path(a.ratchet_dir) / f"{rname}.json" if a.ratchet_dir else None
            res = json.loads(pre.read_text()) if pre and pre.exists() else None
            if not (res and res.get("against") == best["id"] and res.get("candidate_runs") == len(runs)
                    and res.get("targets") == targets and rules_current(res)):
                cmd = [sys.executable, str(ROOT / "scripts/ratchet.py"), "--id", rid, "--target", ",".join(targets),
                       "--a-gate1", ",".join(x["gate1_preds"] for x in seeds), "--b-gate1", ",".join(map(str, preds)),
                       "--a-jev", ",".join(x["jev_run"] for x in seeds), "--b-jev", ",".join(map(str, jevs)),
                       "--out", str(out)]
                if best.get("anchor_jev"):
                    cmd += ["--jev-anchor", ",".join(best["anchor_jev"])]
                subprocess.run(cmd, check=False, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
                res = json.loads(out.read_text())
            else:
                out.write_text(json.dumps(res, indent=1, default=float))
            if not targets:
                no_target_g1(res)
            res["criteria"]["calib_dev"] = calib_dev_recipe([x["calib_dev_acc"] for x in seeds], calib)
            res["criteria"]["proxy_dev"] = proxy_recipe(base_proxy, proxy)
            if runs[0]["cand"].get("contrast"):
                cc = contrast_criteria(rname, runs[0]["cand"]["contrast"], noul)
                if runs[0]["cand"]["contrast"].get("decides", True):
                    res["criteria"].update(cc)
                else:  # pre-registered as reported only (Gen C: the needle target decides); Fable C6: no verdict
                    res["contrast_report"] = {k: {**v, "status": "REPORTED", "would_pass": v["status"] == "PASS",
                                                  "aggregation": AGGREGATION} for k, v in cc.items()}
                res["contrast_diagnostics"] = {
                    f"{prefix}_vs_{ref}": contrast_diagnostics(citems, correct[ref], correct[rname])
                    for ref in runs[0]["cand"]["contrast"]["over"]
                    if correct.get(ref) and None not in correct[ref] and None not in correct[rname]}
            if runs[0]["cand"].get("seed_max_error"):
                res["criteria"]["G1_seed_max"] = seed_max_criterion(res.get("gate1_summary_bs") or [],
                                                                    runs[0]["cand"]["seed_max_error"])
            if runs[0]["cand"].get("mean_max_delta"):
                res["criteria"]["G1_mean_delta"] = mean_delta_criterion(
                    base_g1, res.get("gate1_summary_bs") or [], runs[0]["cand"]["mean_max_delta"])
            if TIER != "mayaz-17m":  # roadmap 32M §1: promotion needs >= 2 SE on the selection score (G3)
                res["criteria"]["promotion_2se"] = promotion_criterion(base_proxy, proxy)
            if runs[0]["cand"].get("mean_regression"):
                g1 = [it for q in sorted((ROOT / "data/gate1/suites").glob("*.jsonl")) for it in _jsonl(q)]
                load = lambda q: {r["id"]: r for r in _jsonl(q)}  # noqa: E731
                res["criteria"]["G1_mean_regression"] = mean_regression_criterion(
                    g1, [load(ROOT / x["gate1_preds"]) for x in seeds], [load(q) for q in preds],
                    runs[0]["cand"]["mean_regression"]["slices"])
            resolve_rss(res, jevs)
            label_rss(res, cids)
            res["floor_report"] = gate1_floor_report(res, base_g1)
            res["times"] = record_times(getattr(a, "amend", None), jevs, gr / "gpu_util.csv")
            verdict = effective(res)
            res["verdict"] = verdict  # Fable B8: the ratchet's own verdict predates the recipe criteria
            res["reason"] = failed_reason(res) if verdict == "FAIL" else ""
            out.write_text(json.dumps(res, indent=1, default=float))
        jv = res.get("criteria", {}).get("G2_jevbench", {}).get("acc_b")
        rec = {"recipe": rname, "id": rid, "runs": cids, "dropped_runs": dropped, "verdict": verdict,
               "reason": res.get("reason", ""),
               "targets": targets, "calib_dev": float(np.mean(calib)),
               "proxy_dev": float(np.mean(proxy)) if all(x is not None for x in proxy) else None, "jevbench": jv,
               "contrast_metric": spec and spec["metric"], "contrast_scores": noul.get(rname),
               "contrast_report": res.get("contrast_report"),
               "contrast_diagnostics": res.get("contrast_diagnostics"),
               "selection_families_excluded": exclude, "train": reports[rname],
               "proxy_split": proxy_split(pitems, run_correct, reports[rname]["blocks"]),
               # Fable C4: the baseline on the same partition (the recipe's in-training / unseen sources)
               "proxy_split_baseline": proxy_split(pitems, base_correct, reports[rname]["blocks"]),
               "needle_split": {"recipe": needle_split(preds, vis := needle_visible(runs[0]["cand"].get("render"))),
                                "baseline_same_items": needle_split([ROOT / x["gate1_preds"] for x in seeds], vis)},
               "paws_split": {"recipe": paws_split(preds),
                              "baseline": paws_split([ROOT / x["gate1_preds"] for x in seeds])},
               "injection_recall_by_wording": [s.get("injection", {}).get("recall_by_wording")
                                               for s in res.get("gate1_summary_bs") or []],
               # Fable G32-1 G5: each seed's weakest wording (reported; >= .50 is the pre-registered reading)
               "injection_min_wording_recall": [min(w.values()) if (w := s.get("injection", {}).get(
                   "recall_by_wording")) else None for s in res.get("gate1_summary_bs") or []],
               "floor_report": res.get("floor_report"), "rss_replay": res.get("rss_replay"),
               "times": res.get("times"), "probe": probe_report(runs), "trace": trace_report(runs),
               # Fable G4-8: the recipe's yes/no dev reading (report only), as baseline_run reads it per run
               "yesno_bal_acc_seeds": (yn := [json.loads(q.read_text()).get("score_all") if q.exists() else None
                                              for q in (gr / f"yesno/{c}.json" for c in cids)]),
               "yesno_bal_acc": float(np.mean(yn)) if yn and None not in yn else None,
               "transfer": transfer_readings([gr / f"proxy/{c}.json" for c in cids], jevs),
               "preds": [str(p) for p in preds], "jev_runs": [str(j) for j in jevs]}
        judged.append(rec)
        if verdict in ("PASS", "PENDING"):
            passed.append(rec)
        for g in runs:
            if verdict == "FAIL":
                archive_failure(g["cid"], tr, ts, ROOT / f"doc/runs/ratchet_{rid}.json")
            key = ""
            if "gate1_summary_b" in res:
                key = " ".join(f"{s}={res['gate1_summary_b'][s]['error']:.3f}" for s in targets
                               if s in res["gate1_summary_b"])
            rows.append("\t".join([g["cid"], a.gen, f"recipe {rname}: " + g["cand"].get("note", ""),
                                   ",".join(targets), verdict, "" if jv is None else f"{jv:.3f}", key, ""]))
    promoted = pick_recipe([r for r in passed if r["verdict"] == "PASS"], getattr(a, "prefer", None)) if any(
        r["verdict"] == "PASS" for r in passed) else None
    if promoted:
        new_seeds = [{"id": c, "gate1_preds": p, "jev_run": j, "calib_dev_acc": (g.get("calib_dev") or {})["accuracy"],
                      "proxy": str(gr / f"proxy/{c}.json")}
                     for c, p, j, g in zip(promoted["runs"], promoted["preds"], promoted["jev_runs"],
                                           group_recipes(gen)[promoted["recipe"]], strict=True)]
        anchor, anchor_acc = best.get("anchor_jev"), best.get("anchor_jev_acc", -1.0)
        if (promoted["jevbench"] or 0) > anchor_acc:  # the drift guard follows the best JevBench mean ever promoted
            anchor, anchor_acc = promoted["jev_runs"], promoted["jevbench"]
        new_best = {"id": promoted["id"], "recipe": promoted["recipe"], "seeds": new_seeds,
                    "gate1_preds": new_seeds[0]["gate1_preds"], "jev_run": new_seeds[0]["jev_run"],
                    "calib_dev_acc": promoted["calib_dev"], "anchor_jev": anchor, "anchor_jev_acc": anchor_acc,
                    "bench": best.get("bench"), "previous": best["id"], "gen": a.gen,
                    "note": "recipe promotion (seed means); ship as a greedy soup judged soup-vs-soup (Phase 6)"}
        Path(a.best).write_text(json.dumps(new_best, indent=1))
    with open(R / "results.tsv", "a") as f:
        for r in rows:
            f.write(r + "\n")
    out = {"gen": a.gen, "mode": "by-recipe", "against": best["id"], "recipes": judged,
           "amendment": getattr(a, "amendment", None), "contrast_metric": spec and spec["metric"],
           "baseline_contrast_scores": noul.get("baseline"), "baseline_train": base_train,
           "baseline_proxy_split": proxy_split(pitems, base_correct, base_train["blocks"]),
           "baseline_transfer": base_transfer,
           "baseline_needle_split": needle_split([ROOT / x["gate1_preds"] for x in seeds],
                                                 needle_visible((baseline_cand(seeds) or {}).get("render"))),
           "selection_families_excluded": exclude,
           "recipes_judged_against_incumbent": attempts_against(best["id"], a.gen) + sum(
               r["verdict"] != "NOT_JUDGED" for r in judged),
           "promoted": promoted and promoted["id"], "failed_in_a_row_reset": bool(promoted)}
    (R / f"judged_{a.gen}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"promoted": out["promoted"], **{r["id"]: r["verdict"] for r in judged}}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--train-run", required=True, help="kernel output dir (--baseline: comma-separated, paired with "
                                                        "--gate-run)")
    ap.add_argument("--gate-run", required=True)
    ap.add_argument("--best", default=str(R / "best.json"))
    ap.add_argument("--floor", default=str(R / "noise_floor.json"))
    ap.add_argument("--ratchet-dir")
    ap.add_argument("--bench-dir", help="local 10%%-CPU benches (scripts/bench_server.py on calib-dev items, never "
                                        "calib-holdout): <dir>/<cid>.json, against best.json's 'bench'")
    ap.add_argument("--by-recipe", action="store_true", help="judge recipes on their seed means (rev. 2 rule)")
    ap.add_argument("--amend", help="dated judging amendment JSON (targets / judge / prefer), recorded in the output")
    ap.add_argument("--baseline", action="store_true",
                    help="record a tier's first baseline generation from the raw files (no comparison; Fable G32-1 G3)")
    ap.add_argument("--recipes", help="--baseline: only these recipe names (e.g. a confirm spanning two kernels)")
    ap.add_argument("--proxy-dir", help="proxy score files <cid>.json (default <gate-run>/proxy); must be on the "
                                        "tier's proxy set")
    a = ap.parse_args()
    if a.baseline:
        a.amendment = json.loads(Path(a.amend).read_text()) if a.amend else None
        trs, grs = a.train_run.split(","), a.gate_run.split(",")
        gens = [(json.loads((Path(t) / "gen/generation.json").read_text()), Path(t), Path(g))
                for t, g in zip(trs, grs, strict=True)]
        out = judge_baseline(a, gens)
        print(json.dumps({r: {k: v[k] for k in ("calib_dev", "jevbench", "proxy_A")}
                          for r, v in out["recipes"].items()},
                         indent=1))
        return
    tr, gr = Path(a.train_run), Path(a.gate_run)
    best = json.loads(Path(a.best).read_text())
    tiers.check_best_tier(best, TIER)
    gen = json.loads((tr / "gen/generation.json").read_text())
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    a.amendment = json.loads(Path(a.amend).read_text()) if a.amend else None
    a.prefer = (a.amendment or {}).get("prefer")
    if a.amendment:
        gen = apply_amendment(gen, a.amendment)
    if a.by_recipe:
        judge_recipes(a, best, gen, tr, gr, ts)
        return
    rows, judged = [], []
    for g in gen:
        cid = g["cid"]
        targets = g.get("cand", {}).get("targets") or []
        preds = gr / f"gate1/{cid}/preds_{TIER}_s0.jsonl"
        jev = gr / f"jevbench/{cid}/{TIER}-C"
        bench = None
        if g.get("status") != "ok" or not preds.exists() or not targets:
            verdict = "NOT_JUDGED" if g.get("status") == "ok" and not targets else "FAIL"
            res = {"verdict": verdict, "reason": g.get("status") if verdict == "FAIL" else "seed replicate"}
        else:
            bench = Path(a.bench_dir) / f"{cid}.json" if a.bench_dir else None
            bench = bench if bench and bench.exists() and best.get("bench") else None
            res = ratchet(cid, targets, best, preds, jev, Path(a.floor), a.ratchet_dir and Path(a.ratchet_dir), bench)
            # PLAN.md A2 criterion 6: in-distribution calib-dev accuracy must not regress beyond the seed floor
            acc = (g.get("calib_dev") or {}).get("accuracy")
            floor_cd = max(0.01, json.loads(Path(a.floor).read_text()).get("_calib_dev", 0.0)
                           if Path(a.floor).exists() else 0.01)
            # baseline: best["calib_dev_bar"] when set (M0: its calib-holdout .776, because its calib-dev .785 won a
            # selection on calib-dev; engineer decision 2026-10-14), else the best model's calib-dev accuracy
            bar = best.get("calib_dev_bar", best["calib_dev_acc"])
            accs = [x["calib_dev_acc"] for x in best.get("seeds") or []]
            if len(accs) >= 2:  # the baseline recipe's mean over its seeds (engineer decision 2026-10-15)
                bar = float(np.mean(accs))
                floor_cd = max(0.01, float(np.std(accs, ddof=1) * np.sqrt(1 + 1 / len(accs))))
            ok_cd = acc is not None and acc >= bar - floor_cd
            res["criteria"]["calib_dev"] = {"status": "PASS" if ok_cd else "FAIL", "acc_b": acc, "acc_a": bar,
                                            "acc_a_calib_dev": best["calib_dev_acc"], "floor": floor_cd,
                                            "threshold": bar - floor_cd}
            res["effective"] = effective(res)
            verdict = res["effective"]
            res["reason"] = failed_reason(res) if verdict == "FAIL" else ""
        jv = res.get("criteria", {}).get("G2_jevbench", {}).get("acc_b")
        judged.append({"cid": cid, "verdict": verdict, "reason": res.get("reason", ""), "jevbench": jv,
                       "calib_dev_acc": (g.get("calib_dev") or {}).get("accuracy"), "targets": targets,
                       "preds": str(preds), "jev_run": str(jev), "bench": bench and str(bench)})
        if verdict == "FAIL":
            archive_failure(cid, tr, ts)
        key = ""
        if "gate1_summary_b" in res:
            key = " ".join(f"{s}={res['gate1_summary_b'][s]['error']:.3f}" for s in targets
                           if s in res["gate1_summary_b"])
        rows.append("\t".join([cid, a.gen, g.get("cand", {}).get("note", ""), ",".join(targets), verdict,
                               "" if jv is None else f"{jv:.3f}", key, ""]))
    passed = [j for j in judged if j["verdict"] == "PASS"]
    # P8: JevBench is a no-regression gate only (engineer decision 2026-10-15), never a promotion tie-break
    promoted = max(passed, key=lambda j: j["calib_dev_acc"] or 0) if passed else None
    if promoted:
        new_best = {"id": promoted["cid"], "gate1_preds": promoted["preds"], "jev_run": promoted["jev_run"],
                    "calib_dev_acc": promoted["calib_dev_acc"], "bench": promoted["bench"], "previous": best["id"],
                    "gen": a.gen}
        # baseline for the next generation: every run of the promoted recipe (same data, training, render; any seed)
        rk = {g["cid"]: recipe_key(g.get("cand", {})) for g in gen}
        seeds = [{"id": g["cid"], "gate1_preds": str(gr / f"gate1/{g['cid']}/preds_{TIER}_s0.jsonl"),
                  "jev_run": str(gr / f"jevbench/{g['cid']}/{TIER}-C"),
                  "calib_dev_acc": (g.get("calib_dev") or {}).get("accuracy")}
                 for g in gen if g.get("status") == "ok" and rk[g["cid"]] == rk[promoted["cid"]]]
        new_best["seeds"] = seeds
        if len(seeds) < 2:
            new_best["seeds_note"] = "one run of this recipe: add seed replicates before the next judged generation"
        Path(a.best).write_text(json.dumps(new_best, indent=1))
    with open(R / "results.tsv", "a") as f:
        for r in rows:
            f.write(r + "\n")
    out = {"gen": a.gen, "against": best["id"], "judged": judged, "promoted": promoted and promoted["cid"],
           "failed_in_a_row_reset": bool(promoted)}
    (R / f"judged_{a.gen}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"promoted": out["promoted"], **{j["cid"]: j["verdict"] for j in judged}}, indent=1))


if __name__ == "__main__":
    main()
