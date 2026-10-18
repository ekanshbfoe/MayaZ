"""scripts/fit_dualteacher.py on a synthetic run: good teachers pass, a constant Qwen yes-lean is removed, the BoolQ
ensemble is used, PAWS is never relabelled, and a leaked out-of-fold row stops the fit."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "scripts/fit_dualteacher.py").exists():  # the slim Kaggle code package ships neither kernel nor script
    pytest.skip("Phase 1b code not shipped", allow_module_level=True)
spec = importlib.util.spec_from_file_location("fdt", ROOT / "scripts/fit_dualteacher.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def _w(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _setup(tmp_path, leak=False, deb_T=1.0):
    """Teacher logits are calibrated by construction (gold drawn from softmax(z)); deb_T != 1 miscalibrates DeBERTa."""
    rng = np.random.default_rng(0)
    zs = {}

    def draw(key, ncls, scale):
        z = rng.normal(0, scale, ncls)
        p = np.exp(z - z.max())
        zs[key] = z.round(4).tolist()
        return int(rng.choice(ncls, p=p / p.sum()))
    folds, run = tmp_path / "f", tmp_path / "r"
    folds.mkdir()
    run.mkdir()
    items = []
    for task, n, ncls, teachers, relabel in [("nli", 600, 3, ["deberta"], True), ("hs2", 600, 2, ["qwen"], True),
                                              ("boolq", 600, 2, ["deberta", "qwen"], True),
                                              ("paws", 300, 2, ["deberta"], False)]:
        keys = ["entailment", "neutral", "contradiction"] if ncls == 3 else ["true", "false"]
        for i in range(n):
            items.append({"id": f"{task}{i}", "task": task, "label": draw(f"{task}{i}", ncls, 4.0), "fold": i % 5,
                          "teachers": teachers, "relabel": relabel, "keys": keys})
    _w(folds / "items.jsonl", items)
    suites = {s: [{"id": f"{s}s{i}", "task": s, "label": draw(f"{s}s{i}", 2, 8.0), "keys": ["true", "false"]}
                  for i in range(400)] for s in ("paws", "boolq")}
    for s, rows in suites.items():
        _w(folds / f"agree_{s}.jsonl", rows)

    for k in range(5):
        mine = [it for it in items if it["fold"] == k and "deberta" in it["teachers"]]
        _w(run / f"deberta_oof_{k}.jsonl", [{"id": it["id"], "kind": "item", "task": it["task"], "fold": k,
                                             "logits": zs[it["id"]], "T": deb_T} for it in mine])
        train = [it["id"] for it in items if it["fold"] != k] + ([mine[0]["id"]] if leak and k == 0 else [])
        (run / f"train_ids_{k}.txt").write_text("\n".join(train))
        _w(run / f"deberta_agree_{k}.jsonl", [{"id": r["id"], "kind": f"agree_{s}", "task": s, "fold": k,
                                               "logits": zs[r["id"]], "T": deb_T}
                                              for s, rows in suites.items() for r in rows])
    q = []
    for it in [it for it in items if "qwen" in it["teachers"]] + [{**r, "set": "agree_boolq"} for r in suites["boolq"]]:
        c = (2.0 if it["label"] == 0 else -2.0) + rng.normal(0, 1)
        q.append({"id": it["id"], "set": it.get("set", "items"), "task": it["task"], "z_std": c + 1.5,
                  "z_neg": -c + 1.5, "bounded": False})  # a constant +1.5 lean toward "Yes" on both prompts
    _w(run / "qwen_raw.jsonl", q)
    return run, folds


def test_good_teachers_pass_and_targets_are_written(tmp_path):
    run, folds = _setup(tmp_path)
    out, rep = F.fit(run, folds)
    assert all(rep["gates"].values()), rep["gates"]
    assert rep["targets"]["by_task"] == {"nli": 600, "hs2": 600, "boolq": 600}
    assert not any(r["id"].startswith("paws") for r in out)
    assert all(r["teachers"] == ["deberta", "qwen"] and r["w"] is not None for r in out if r["task"] == "boolq")
    assert abs(rep["qwen"]["hs2"]["yes_rate"] - rep["qwen"]["hs2"]["gold_yes_rate"]) < 0.05
    assert rep["qwen"]["hs2"]["raw_yes_rate_std"] > rep["qwen"]["hs2"]["gold_yes_rate"] + 0.1
    assert all(abs(sum(r["p"]) - 1) < 1e-5 for r in out)


def test_a_leaked_out_of_fold_row_stops_the_fit(tmp_path):
    run, folds = _setup(tmp_path, leak=True)
    with pytest.raises(SystemExit, match="disjointness"):
        F.fit(run, folds)


def test_a_miscalibrated_deberta_is_switched_off_and_boolq_falls_back_to_qwen(tmp_path):
    run, folds = _setup(tmp_path, deb_T=3.0)
    out, rep = F.fit(run, folds)
    assert not rep["gates"]["deberta/nli"] and not rep["gates"]["deberta/boolq"] and rep["gates"]["qwen/boolq"]
    assert rep["targets"]["by_task"] == {"nli": 0, "hs2": 600, "boolq": 600}
    assert all(r["teachers"] == ["qwen"] for r in out if r["task"] == "boolq")
