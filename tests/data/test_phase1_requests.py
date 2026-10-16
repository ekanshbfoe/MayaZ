"""scripts/build_phase1_requests.py: both orders for yes/no, the judgement pool only, never a gold block."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p1", ROOT / "scripts/build_phase1_requests.py")
P1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P1)


def _it(i, block, typ="noul", src="x"):
    opts = [{"key": "true", "text": "yes"}, {"key": "false", "text": "no"}] if typ == "noul" else \
        [{"key": k, "text": k} for k in ("a", "b", "c")]
    return {"id": f"{block}/{i}", "source": src, "type": typ, "state": "s", "question": "q?", "options": opts,
            "gold": opts[0]["key"], "meta": {"block": block, "label_source": "gold_v2"}}


def test_yes_no_items_go_in_both_orders_and_choice_once():
    r = P1.rows_for(_it(0, "helpsteer2"), "h0", "label", "helpsteer2")
    assert [x["row_id"] for x in r] == ["label/h0#o0", "label/h0#o1"]
    assert [o["key"] for o in r[1]["options"]] == ["false", "true"]
    assert len(P1.rows_for(_it(1, "wanli", "choice"), "w1", "label", "wanli")) == 1


def test_only_the_judgement_pool_is_labelled(tmp_path, monkeypatch):
    train = tmp_path / "train.jsonl"
    items = [_it(0, "helpsteer2"), _it(1, "wanli", "choice"), _it(2, "paws"), _it(3, "musique", "choice")]
    train.write_text("".join(json.dumps(x) + "\n" for x in items))
    monkeypatch.setattr(P1, "AGREEMENT", {})
    rows = P1.build(train)
    assert {r["item_id"] for r in rows} == {"helpsteer2/0", "wanli/1"}


def test_a_teacher_labelled_item_in_the_pool_is_refused(tmp_path, monkeypatch):
    it = _it(0, "helpsteer2")
    it["meta"]["label_source"] = "teacher"
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps(it) + "\n")
    monkeypatch.setattr(P1, "AGREEMENT", {})
    with pytest.raises(AssertionError):
        P1.build(train)
