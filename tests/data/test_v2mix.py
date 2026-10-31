"""V2 mixture blocks: label flattening, yes/no balance, NOTA distractors stay valid items."""
from mayaz.data import v2mix as M
from mayaz.data.schema import validate_item


def _choice(i, src, gold, keys=("a", "b", "c")):
    return M.make_item(f"{src}/{i}", src, f"g{i}", "choice", f"state number {i} about things", "Which one?",
                       [(k, None) for k in keys], M.smoothed(list(keys), gold), gold)


def test_smoothed_target_is_valid():
    it = _choice(0, "banking77", "b")
    assert validate_item(it) == [] and it["target"]["b"] == 0.9


def test_base_subset_flattens_labels():
    train = [_choice(i, "banking77", "a" if i % 10 else "b") for i in range(100)]
    out = M.base_subset(train, 20)
    golds = [it["gold"] for it in out]
    assert len(out) == 20 and golds.count("b") == 10  # equal per-label cap until the minority runs out


def test_base_subset_keeps_every_option_count_view_of_a_row():
    # V1 renders each intent row twice with different option lists (e.g. K=2 and K=20); both are distinct items
    two = _choice(1, "banking77", "a", keys=("a", "b"))
    wide = {**_choice(1, "banking77", "a", keys=tuple("abcdefgh")), "id": "banking77/1#6-20"}
    dup = {**two, "id": "banking77/1#dup"}  # same state, question and options: still a duplicate
    out = M.base_subset([two, wide, dup], 3, flatten=False)
    assert sorted(len(it["options"]) for it in out) == [2, 8]


def test_balance_yes_brings_template_into_band():
    items = [M.make_item(f"n/{i}", "boolq", f"g{i}", "noul", "s", "q?", [("true", None), ("false", None)],
                         M.smoothed(["true", "false"], "true" if i < 80 else "false"),
                         "true" if i < 80 else "false", template="t") for i in range(100)]
    out = M.balance_yes(items)
    rate = sum(it["gold"] == "true" for it in out) / len(out)
    assert 0.45 <= rate <= 0.55 and sum(it["gold"] == "false" for it in out) == 20


def test_nota_distractor_keeps_item_valid():
    hits = [M.nota_distractor(_choice(i, "banking77", "a")) for i in range(200)]
    with_nota = [h for h in hits if h["meta"].get("nota_distractor")]
    assert 10 < len(with_nota) < 60
    assert all(validate_item(h) == [] for h in with_nota)
    assert all(h["gold"] == "a" for h in with_nota)


def test_wide_block_relists_with_near_and_random_distractors():
    keys = [f"label_{j}" for j in range(80)]
    train = [_choice(i, "banking77", keys[i % 80], keys=keys[:5] if i % 2 else keys) for i in range(300)]
    out = M.wide_block(train, 40, ks=(24, 64))
    assert len(out) == 40
    assert all(validate_item(it) == [] for it in out)
    assert {len(it["options"]) for it in out} == {24, 64}
    assert all(it["gold"] in [o["key"] for o in it["options"]] for it in out)
    assert {it["meta"]["pool"] for it in out} == {"near", "random"}
    assert len({it["id"] for it in out}) == 40


def test_cap_groups_keeps_whole_groups_deterministically():
    items = [{"id": f"i{g}-{e}", "meta": {"cgroup": f"g{g}"}} for g in range(50) for e in range(4)]
    out = M.cap_groups(items, 30)
    groups = {it["meta"]["cgroup"] for it in out}
    assert len(out) <= 30 and len(out) == 4 * len(groups)  # whole groups only, never split
    assert out == M.cap_groups(items, 30)
    assert M.cap_groups(items, 10**6) == items


def test_wanli_block_is_a_valid_three_way_choice():
    rows = [{"id": i, "premise": f"p{i} premise text", "hypothesis": f"h{i}", "gold": g, "pairID": f"x{i}"}
            for i, g in enumerate(["entailment", "neutral", "contradiction"] * 10)]
    out = M.wanli_block(rows, 12)
    assert len(out) == 12 and all(validate_item(it) == [] for it in out)
    assert {len(it["options"]) for it in out} == {3} and {it["source"] for it in out} == {"wanli"}
    assert out == M.wanli_block(rows, 12)


def test_helpsteer2_block_balances_and_excludes_held_out_prompts():
    rows = [{"prompt": f"prompt {i // 2}", "response": f"response {i}", "helpfulness": h}
            for i, h in enumerate([4, 0, 3, 1, 2, 4, 0, 3, 4, 4, 4, 1] * 5)]
    out = M.helpsteer2_block(rows, 10, exclude_prompts={"prompt 0"})
    assert all(validate_item(it) == [] for it in out) and len(out) == 10
    golds = [it["gold"] for it in out]
    assert golds.count("true") == golds.count("false")
    assert not any("prompt 0\n" in it["state"] for it in out)


def _musique_row(i, gold="Ann Lee", bridge="Bob Ray"):
    texts = [f"{bridge} wrote Song {i}.", f"{bridge} married {gold}.", "Cal Dee and Eve Fox met Gus Hal.",
             "Ida Jo sang with Kim Lu.", "Tess sang."] + [f"Filler paragraph {j}." for j in range(15)]
    paras = [{"idx": j, "title": ("Tess" if j == 4 else f"Title {j}"), "paragraph_text": t, "is_supporting": j < 2}
             for j, t in enumerate(texts)]
    return {"id": f"2hop__{i}", "question": f"Who is the spouse of the writer of Song {i}?", "answer": gold,
            "answerable": True, "paragraphs": paras,
            "question_decomposition": [{"answer": bridge}, {"answer": gold}]}


def _pool_rows():
    return [{"id": f"p{j}", "answer": a, "answerable": True} for j, a in
            enumerate(["Cal Dee", "Eve Fox", "Gus Hal", "Ida Jo", "Kim Lu", "Tess", "Nowhere Man"])]


def test_musique_block_builds_long_choice_items_from_answerable_rows():
    golds = ["Ann Lee", "Cal Dee", "Eve Fox", "Gus Hal", "Ida Jo", "Kim Lu", "Ann Lee", "Cal Dee"]
    rows = [_musique_row(i, gold=g) for i, g in enumerate(golds)]
    out = M.musique_block(rows, 5)
    assert len(out) == 5 and all(validate_item(it) == [] for it in out)
    assert all(len(it["options"]) == 4 and it["source"] == "musique" for it in out)
    assert all("Title 1:" in it["state"] and "Title 19:" in it["state"] for it in out)  # all 20 paragraphs


def test_musique_distractors_are_in_text_spans_never_titles_unless_gold_is_one():
    import random
    pool = M.musique_answer_pool(_pool_rows())
    spans = M.musique_options(_musique_row(0), pool, random.Random(0))
    assert "Ann Lee" in spans and "Bob Ray" in spans  # gold + the bridge (intermediate) answer
    assert "Tess" not in spans and "Nowhere Man" not in spans  # a title / not in this row's text
    assert all(len(s.split()) == 2 for s in spans)  # length-matched to the 2-word gold
    titled = _musique_row(1, gold="Tess")
    spans = M.musique_options(titled, pool, random.Random(0))
    assert spans is None or all(M._norm(s) in {M._norm(p["title"]) for p in titled["paragraphs"]} for s in spans)


def test_musique_row_skipped_when_gold_is_not_in_the_text():
    import random
    assert M.musique_options(_musique_row(0, gold="Zed Zed"), {}, random.Random(0)) is None


def test_nli_yesno_block_is_balanced_noul_and_valid():
    # 32M mix yes/no block (roadmap §1.1): NLI binarised, entailment vs not, 50 / 50
    from mayaz.data.schema import validate_item
    from mayaz.data.v2mix import nli_yesno_block
    golds = ["entailment", "neutral", "contradiction"] * 10
    rows = [{"id": str(i), "premise": f"premise {i}", "hypothesis": f"hypothesis {i}", "gold": g}
            for i, g in enumerate(golds)]
    out = nli_yesno_block(rows, "mnli", 10, "t")
    assert len(out) == 10 and sum(it["gold"] == "true" for it in out) == 5
    assert all(it["type"] == "noul" and not validate_item(it) for it in out)
    assert {it["meta"]["template"] for it in out} == {"mnli_yesno"} and out[0]["id"].startswith("v2/mnli_yn/")
    assert nli_yesno_block(rows, "mnli", 10, "t") == out  # deterministic


def test_helpsteer2_ordinal_block_scores_helpfulness_levels():
    from mayaz.data.schema import validate_item
    from mayaz.data.v2mix import helpsteer2_ordinal_block
    rows = [{"prompt": f"p{i}", "response": f"r{i}", "helpfulness": i % 5} for i in range(50)]
    out = helpsteer2_ordinal_block(rows, 10, exclude_prompts={"p0"})
    assert len(out) == 10 and all(it["type"] == "score" and not validate_item(it) for it in out)
    assert [o["key"] for o in out[0]["options"]] == ["0", "1", "2", "3", "4"]
    assert {it["gold"] for it in out} == {"0", "1", "2", "3", "4"}  # level-balanced
    assert all("p0\n" not in it["state"] for it in out)


def test_rows_block_takes_unused_rows_one_item_each():
    from mayaz.data.sources import Row, _choice_options
    from mayaz.data.v2mix import rows_block
    keys = [f"intent_{j}" for j in range(12)]
    rows = [Row(f"banking77/train/{i}", "banking77", "train", "choice", f"text {i}", "Which?",
                _choice_options(keys), keys[i % 12], f"banking77/train/{i}") for i in range(20)]
    out = rows_block(rows, 5, "t", "intent32", used={"banking77/train/0"})
    assert len(out) == 5 and len({it["meta"]["row_id"] for it in out}) == 5
    assert "banking77/train/0" not in {it["meta"]["row_id"] for it in out}
    assert all(it["meta"]["block"] == "intent32" and it["gold"] in [o["key"] for o in it["options"]] for it in out)
    assert abs(sum(out[0]["target"].values()) - 1) < 1e-6
