import importlib.util
import random
from pathlib import Path

import numpy as np

from mayaz.data.dedupe import minhash_signature
from mayaz.data.schema import validate_item

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_proxy_dev_32", ROOT / "scripts/build_proxy_dev_32.py")
p32 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p32)


def _ok(items):
    for it in items:
        assert not validate_item(it), (it["id"], validate_item(it))
        assert it["gold"] in {o["key"] for o in it["options"]}
        assert it["meta"]["n_options"] == len(it["options"]) and it["id"].startswith("proxy32/")
        assert abs(sum(it["target"].values()) - 1) < 1e-9 and max(it["target"], key=it["target"].get) == it["gold"]


def test_intent_subsets_keep_gold_and_draw_k():
    names = [f"intent_{i}" for i in range(64)]
    rows = [{"utterance": f"please do thing number {i}", "label": i} for i in range(40)]
    items = p32.intent_items(rows, names, "hwu64", (4, 6, 8), random.Random(0))
    _ok(items)
    assert {len(it["options"]) for it in items} <= {4, 6, 8}
    assert all(it["meta"]["family"] == "intent" and it["source"] == "hwu64" for it in items)


def _api_row(i, names, gold, file="F-level-1-1.jsonl"):
    descs = "\n".join(f'{{"name": "{n}", "description": "Does {n}.", "input_parameters": {{}}}}' for n in names)
    return {"file": file, "id": i, "instruction": f"Generate.\nAPI descriptions:\n{descs}",
            "input": f"User: request {i}\nGenerate API Request:\n",
            "expected_output": f"API-Request: [{gold}(x='1')]"}


def test_routing_tops_up_from_pool_and_skips_unlisted_gold():
    rows = [_api_row(0, ["AddAlarm"], "AddAlarm"), _api_row(1, ["QueryWeather", "GetToday"], "QueryWeather"),
            _api_row(2, ["SendMail", "ReadMail", "DeleteMail", "Draft"], "ReadMail"),
            _api_row(3, ["Calc"], "NotListed")]
    items = p32.routing_items(rows, random.Random(0))
    _ok(items)
    assert [it["gold"] for it in items] == ["AddAlarm", "QueryWeather", "ReadMail"]
    assert all(len(it["options"]) in (3, 4, 6) for it in items)
    assert all("Generate API Request" not in it["state"] for it in items)
    assert items[0]["group"] == "routing/F-level-1-1.jsonl"
    again = p32.routing_items([*rows, _api_row(0, ["AddAlarm"], "AddAlarm", "G-level-1-2.jsonl")], random.Random(0))
    assert len({it["id"] for it in again}) == 4  # row ids restart per file; item ids must not


def test_split_halves_refuses_repeated_ids():
    import pytest
    with pytest.raises(ValueError, match="repeated"):
        p32.split_halves([_item("fact", 1, "a"), _item("fact", 1, "b")])


def test_fact_adequacy_ordinal_nli():
    fact = p32.fact_items([{"qid": "q1", "question": "Is it?", "answer": True, "facts": "It is."},
                           {"qid": "q2", "question": "Is it?", "answer": False, "facts": ""}])
    _ok(fact)
    assert [it["gold"] for it in fact] == ["true"]
    comp = lambda h: {"response": f"answer rated {h}", "annotations": {"helpfulness": {"Rating": h}}}  # noqa: E731
    adeq = p32.adequacy_items([{"instruction": "a", "completions": [comp("5")]},
                               {"instruction": "b", "completions": [comp("1"), comp("N/A")]},
                               {"instruction": "c", "completions": [comp("3")]}], random.Random(0))
    _ok(adeq)
    assert [it["gold"] for it in adeq] == ["true", "false"]
    ordi = p32.ordinal_items([{"label": 4, "text": "great\\nplace"}])
    _ok(ordi)
    assert ordi[0]["gold"] == "4" and ordi[0]["state"] == "great\nplace" and len(ordi[0]["options"]) == 5
    nli = p32.nli_items([{"sentence1": "p", "sentence2": "h", "label": 1, "idx": 3}],
                        [{"sentence1": "p2", "sentence2": "h2", "gold_label": "entailment"},
                         {"sentence1": "p3", "sentence2": "h3", "gold_label": ""}])
    _ok(nli)
    assert [it["gold"] for it in nli] == ["not_entailment", "entailment"]


def test_twowiki_maps_to_musique_layout_and_builds_in_text_options():
    paras = {"title": ["Film A", "Person B", "Person C", "Person D"],
             "sentences": [["Film A was directed by Person B."], ["Person B is the son of Mary Smith."],
                           ["Person C married John Brown."], ["Person D knew Ann Lee and Tom Gray."]]}
    rows = [{"id": "x1", "question": "Who is the mother of the director of Film A?", "answer": "Mary Smith",
             "type": "compositional", "evidences": [["Film A", "director", "Person B"],
                                                    ["Person B", "mother", "Mary Smith"]], "context": paras},
            {"id": "x2", "question": "Who married C?", "answer": "John Brown", "evidences": [], "context": paras},
            {"id": "x3", "question": "Same?", "answer": "yes", "evidences": [], "context": paras},
            {"id": "x6", "question": "Which came first, Person C or Person D?", "answer": "Person C",
             "type": "comparison", "evidences": [], "context": paras},
            {"id": "x4", "question": "Who knew D?", "answer": "Ann Lee", "evidences": [], "context": paras},
            {"id": "x5", "question": "Who else knew D?", "answer": "Tom Gray", "evidences": [], "context": paras}]
    r = p32.twowiki_row(rows[0])
    assert r["paragraphs"][1] == {"title": "Person B", "paragraph_text": "Person B is the son of Mary Smith."}
    assert [d["answer"] for d in r["question_decomposition"]] == ["Person B", "Mary Smith"]
    items = p32.multi_hop_items(rows, random.Random(0))
    _ok(items)
    assert all(it["gold"] != "yes" for it in items)
    assert "proxy32/multi_hop_long/2wiki/validation/x6" not in {it["id"] for it in items}
    for it in items:
        assert len(it["options"]) == 4
        assert all(o["text"].split(": ", 1)[-1] in it["state"] for o in it["options"])


def _item(fam, i, state):
    return {"id": f"proxy32/{fam}/{i}", "source": "s", "group": f"{fam}/g{i}", "type": "noul", "state": state,
            "question": "Q?", "options": [{"key": "true", "text": "yes"}, {"key": "false", "text": "no"}],
            "target": {"true": 0.99, "false": 0.01}, "gold": "true", "hard_negatives": [],
            "meta": {"family": fam, "n_options": 2, "bucket": "2"}}


def _text(i):
    return " ".join(f"word{i}x{j} token{i * 7 + j}" for j in range(30))


def test_select_drops_overlap_dupes_and_near_dupes_then_caps():
    pool = [_item("fact", i, _text(i)) for i in range(8)] + [_item("fact", 99, _text(5))]
    keys = {p32.exact_key(_text(1), "")}
    sigs = minhash_signature(_text(2))[None, :]
    items, rep = p32.select({"fact": pool}, {"fact": 4}, keys, sigs, seed=0)
    ids = {it["id"] for it in items}
    assert len(items) == 4 and "proxy32/fact/1" not in ids and "proxy32/fact/2" not in ids
    full, rep = p32.select({"fact": pool}, {"fact": 100}, keys, sigs, seed=0)
    assert rep["fact"]["dropped"] == {"exact_overlap": 1, "near_duplicate": 1, "duplicate_state": 1}
    assert rep["fact"]["kept"] == 6 and rep["fact"]["gold"] == {"true": 6}
    again, _ = p32.select({"fact": pool}, {"fact": 4}, keys, sigs, seed=0)
    assert [x["id"] for x in again] == [x["id"] for x in items]  # deterministic


def test_select_without_near_index_and_halves_by_group():
    items, _ = p32.select({"fact": [_item("fact", i, _text(i)) for i in range(20)]}, {"fact": 20}, set(),
                          np.zeros((0, 128), dtype=np.uint64), seed=0)
    halves = p32.split_halves(items)
    assert set(halves) == {"A", "B"} and sum(map(len, halves.values())) == 20
    assert all(it["meta"]["half"] == h for h, xs in halves.items() for it in xs)
