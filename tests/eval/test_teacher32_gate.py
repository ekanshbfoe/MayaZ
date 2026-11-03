"""scripts/teacher32_gate.py end to end on fake outputs: a letter-biased teacher is caught, a clean one passes."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from mayaz.teachers import letters as L

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("teacher32_gate", ROOT / "scripts/teacher32_gate.py")
TG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TG)


def _fake(tmp, name, items, letter_bias, rng):
    d = tmp / name
    d.mkdir()
    with open(d / "raw.jsonl", "w") as f:
        for n, it in enumerate(items):
            k, keys = len(it["options"]), [o["key"] for o in it["options"]]
            content = rng.normal(0, 0.3, k)
            content[keys.index(it["gold"]) if n % 10 else (keys.index(it["gold"]) + 1 + n % 7) % k] += 3.0
            for s in L.shifts(k):
                lp = content[L.order(k, s)] + np.array([letter_bias] + [0.0] * (k - 1))
                f.write(json.dumps({"id": it["id"], "k": k, "s": s, "lp": L.log_softmax(lp).tolist()}) + "\n")
    with open(d / "cf.jsonl", "w") as f:
        for q, k in {(it["question"], len(it["options"])) for it in items}:
            for v in L.CONTENT_FREE:
                lp = np.array([letter_bias] + [0.0] * (k - 1)) + rng.normal(0, 0.01, k)
                f.write(json.dumps({"question": q, "k": k, "variant": v, "lp": L.log_softmax(lp).tolist()}) + "\n")
    return d


def test_gate_end_to_end_flags_a_letter_biased_teacher_for_legacy_only(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    items = []
    for i in range(600):
        k = [2, 4, 7][i % 3]
        keys = [f"{i % 3}l{x}" for x in rng.choice(80, k, replace=False)]
        items.append({"id": f"s{i % 3}/{i}", "source": ["banking77", "clinc150", "massive"][i % 3],
                      "question": f"q{i % 3}", "state": "x", "gold": keys[i % k],
                      "options": [{"key": x} for x in keys]})
    (tmp_path / "fold.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    clean, biased = _fake(tmp_path, "clean", items, 0.0, rng), _fake(tmp_path, "biased", items, 1.5, rng)
    out = tmp_path / "gate.json"
    monkeypatch.setattr("sys.argv", ["x", "--run", f"clean={clean}", "--run", f"biased={biased}",
                                     "--items", str(tmp_path / "fold.jsonl"), "--out", str(out)])
    TG.main()
    r = json.loads(out.read_text())
    c, b = r["teachers"]["clean"], r["teachers"]["biased"]
    assert c["usable"] and c["raw_tv"] < 0.05
    assert b["usable"] and "raw_tv" in b["pure_fails"] and not b["pure_eligible"]  # calibrated away, but not pure
    assert b["raw_flip"] > c["raw_flip"] and r["agreement"]["argmax_agree"] > 0.95
    assert r["ensemble"]["members"] == ["clean", "biased"] and not r["ensemble"]["pure_eligible"]
    assert r["decision"].startswith("arm B only")


def test_mix_builder_keeps_r9_and_retargets_the_block_per_arm(tmp_path):
    _spec2 = importlib.util.spec_from_file_location("bism", ROOT / "scripts/build_intent_soft_mix.py")
    BM = importlib.util.module_from_spec(_spec2)
    _spec2.loader.exec_module(BM)
    keys = ["a", "b", "c"]
    it = {"id": "x/1", "options": [{"key": k} for k in keys], "gold": "b", "meta": {"label_source": "gold_v2"},
          "target": {"a": 0.05, "b": 0.9, "c": 0.05}}
    agree, against = np.array([0.0, 2.0, 1.0]), np.array([0.0, -3.0, 4.0])
    new_a, how_a = BM.retarget([it, {**it, "id": "x/2"}], {"x/1": agree, "x/2": against}, 1.0, "A", ["q"])
    assert how_a == {"pure": 1, "gold": 1} and new_a[0]["meta"]["label_source"] == "teacher32"
    assert new_a[1]["target"] == it["target"] and new_a[1]["meta"]["label_source"] == "gold_v2"
    new_b, how_b = BM.retarget([it], {"x/1": agree}, 1.0, "B", ["q"])
    assert how_b == {"legacy": 1} and new_b[0]["meta"]["teacher32"]["arm"] == "B"
    assert 0 < BM.entropy({"a": 0.5, "b": 0.5}) == 1.0 and BM.entropy({"a": 1.0, "b": 0.0}) == 0.0


def test_gate_v2_reads_raw_and_drops_a_letter_biased_teacher(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    items = []
    for i in range(600):
        k = [2, 4, 7][i % 3]
        keys = [f"{i % 3}l{x}" for x in rng.choice(80, k, replace=False)]
        items.append({"id": f"s{i % 3}/{i}", "source": ["banking77", "clinc150", "massive"][i % 3],
                      "question": f"q{i % 3}", "state": "x", "gold": keys[i % k],
                      "options": [{"key": x} for x in keys]})
    (tmp_path / "fold2.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    clean, biased = _fake(tmp_path, "clean", items, 0.0, rng), _fake(tmp_path, "biased", items, 2.5, rng)
    out = tmp_path / "gate.json"
    monkeypatch.setattr("sys.argv", ["x", "--version", "2", "--run", f"clean={clean}", "--run", f"biased={biased}",
                                     "--items", str(tmp_path / "fold2.jsonl"), "--out", str(out)])
    TG.main()
    r = json.loads(out.read_text())
    assert r["gate_version"] == 2 and r["calibrate"] is False
    c, b = r["teachers"]["clean"], r["teachers"]["biased"]
    assert c["usable"], c["fails"]
    assert not b["usable"] and {"flip", "position_gap"} & set(b["fails"])  # no calibration hides a letter bias
    assert r["ensemble"]["members"] == ["clean"]
