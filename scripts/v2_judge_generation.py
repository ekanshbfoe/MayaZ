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
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "research/v2-17m"


def ratchet(cid: str, targets: list[str], best: dict, cand_preds: Path, cand_jev: Path, floor: Path | None,
            pre: Path | None = None, bench: Path | None = None) -> dict:
    out = ROOT / f"doc/runs/ratchet_{cid}.json"
    seeds = best.get("seeds") or []
    # kernel ratchets carry no RSS / latency bench and compare against best/ alone (one run)
    if pre and (pre / f"{cid}.json").exists() and not bench and len(seeds) < 2:
        res = json.loads((pre / f"{cid}.json").read_text())
        if (res.get("against") == best["id"] and res.get("targets") == targets
                and res["criteria"].get("G2_jevbench", {}).get("rule") == jev_rule()):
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
    """A candidate's recipe without its seed: data file, training config and render config."""
    return json.dumps({"train_file": cand.get("train_file"), "train": cand.get("train", {}),
                       "render": cand.get("render", {})}, sort_keys=True)


def jev_rule() -> str:
    """The JevBench rule of the current scripts/ratchet.py (kernel ratchets made under an older rule are redone)."""
    src = (ROOT / "scripts/ratchet.py").read_text()
    lo = float(src.split("JEV_MIN_LO = ", 1)[1].split()[0])
    return f"CI lower bound > {lo * 100:+.1f} pt"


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
        if k == "G1_target":
            parts.append("G1 target " + ", ".join(f"{s} {v['delta']:+.3f}" for s, v in c.get("slices", {}).items())
                         + (f" missing {c['missing']}" if c.get("missing") else ""))
        elif k == "G1_others":
            parts.append("G1 regressed " + ", ".join(f"{s} {v['delta']:+.3f}" for s, v in c["worse"].items()))
        elif k == "G2_jevbench":
            parts.append(f"JevBench {c.get('delta', 0):+.3f} CI {c.get('ci95')}")
        elif k == "calib_dev":
            parts.append(f"calib-dev {c['acc_b']:.3f} vs {c['acc_a']:.3f}")
        elif k == "rss":
            parts.append(f"RSS {c.get('vmhwm_b_mb')} MB")
        else:
            parts.append(k)
    return "; ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--gate-run", required=True)
    ap.add_argument("--best", default=str(R / "best.json"))
    ap.add_argument("--floor", default=str(R / "noise_floor.json"))
    ap.add_argument("--ratchet-dir")
    ap.add_argument("--bench-dir", help="local 10%%-CPU benches (scripts/bench_server.py on calib-dev items, never "
                                        "calib-holdout): <dir>/<cid>.json, against best.json's 'bench'")
    a = ap.parse_args()
    tr, gr = Path(a.train_run), Path(a.gate_run)
    best = json.loads(Path(a.best).read_text())
    gen = json.loads((tr / "gen/generation.json").read_text())
    rows, judged = [], []
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for g in gen:
        cid = g["cid"]
        targets = g.get("cand", {}).get("targets") or []
        preds = gr / f"gate1/{cid}/preds_mayaz-17m_s0.jsonl"
        jev = gr / f"jevbench/{cid}/mayaz-17m-C"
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
            if (src / "mayaz-17m").exists():  # release files; the ONNX only when it is a real model
                shutil.copytree(src / "mayaz-17m", dst / "mayaz-17m", dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("*.onnx"))
                onnx_src = src / "mayaz-17m/mayaz_fp32.onnx"
                if valid_weight(onnx_src):
                    shutil.copy(onnx_src, dst / "mayaz-17m/mayaz_fp32.onnx")
                else:
                    missing.append("mayaz-17m/mayaz_fp32.onnx")
            if missing:  # filled later by the background weight download, which verifies the same way
                (dst / "WEIGHTS_PENDING").write_text("\n".join(missing) + "\n")
            if (ROOT / f"doc/runs/ratchet_{cid}.json").exists():
                shutil.copy(ROOT / f"doc/runs/ratchet_{cid}.json", dst / "ratchet.json")
        key = ""
        if "gate1_summary_b" in res:
            key = " ".join(f"{s}={res['gate1_summary_b'][s]['error']:.3f}" for s in targets
                           if s in res["gate1_summary_b"])
        rows.append("\t".join([cid, a.gen, g.get("cand", {}).get("note", ""), ",".join(targets), verdict,
                               "" if jv is None else f"{jv:.3f}", key, ""]))
    passed = [j for j in judged if j["verdict"] == "PASS"]
    promoted = max(passed, key=lambda j: (j["jevbench"] or 0, j["calib_dev_acc"] or 0)) if passed else None
    if promoted:
        new_best = {"id": promoted["cid"], "gate1_preds": promoted["preds"], "jev_run": promoted["jev_run"],
                    "calib_dev_acc": promoted["calib_dev_acc"], "bench": promoted["bench"], "previous": best["id"],
                    "gen": a.gen}
        # baseline for the next generation: every run of the promoted recipe (same data, training, render; any seed)
        rk = {g["cid"]: recipe_key(g.get("cand", {})) for g in gen}
        seeds = [{"id": g["cid"], "gate1_preds": str(gr / f"gate1/{g['cid']}/preds_mayaz-17m_s0.jsonl"),
                  "jev_run": str(gr / f"jevbench/{g['cid']}/mayaz-17m-C"),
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
