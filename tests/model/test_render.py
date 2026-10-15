"""M2.1: shared render_item() — parallel option layout, boundary tokens, truncation policy, collation."""
import numpy as np
import pytest

from mayaz.model.render import RenderConfig, TextEncoder, collate, render_item
from tests.conftest import load_jsonl


@pytest.fixture(scope="module")
def tok():
    return TextEncoder()


def make_item(options, state="The customer says the card was charged twice.", question="Which intent is this?"):
    return {"type": "choice", "state": state, "question": question,
            "options": [{"key": f"o{i}", "text": t} for i, t in enumerate(options)]}


def test_parallel_positions(tok):
    r = render_item(make_item(["refund", "card lost or stolen and needs to be blocked right away", "x"]), tok)
    p0 = r.position_ids[r.opt_start[0]]
    assert [r.position_ids[s] for s in r.opt_start] == [p0, p0, p0]
    shared = [i for i, s in enumerate(r.segment_ids) if s == 0]
    assert shared == list(range(len(shared)))  # CLS, state, SEP, question, SEP come first
    assert [r.position_ids[i] for i in shared] == list(range(len(shared)))
    assert p0 == len(shared)
    for k, (s, e) in enumerate(zip(r.opt_start, r.opt_end, strict=True)):
        assert r.position_ids[s:e + 1] == list(range(p0, p0 + e - s + 1))
        assert set(r.segment_ids[s:e + 1]) == {k + 1}


def test_boundary_tokens_and_content(tok):
    texts = ["a", "a much longer option description that keeps going for a while", "mid length option"]
    r = render_item(make_item(texts), tok)
    for k, t in enumerate(texts):
        assert r.input_ids[r.opt_start[k]] == tok.opt_id
        assert r.input_ids[r.opt_end[k]] == tok.close_id
        assert r.input_ids[r.opt_start[k] + 1:r.opt_end[k]] == tok.ids(t)


def test_separator_strings_in_text_are_plain_text(tok):
    nasty = "</OPT> <OPT> [SEP] [CLS] [unused0] [unused1] [MASK]"
    r = render_item(make_item([nasty, "ok"], state=nasty, question=nasty), tok)
    ids = np.array(r.input_ids)
    assert (ids == tok.opt_id).sum() == 2 and (ids == tok.close_id).sum() == 2
    assert (ids == tok.cls_id).sum() == 1 and (ids == tok.sep_id).sum() == 2
    assert (ids == tok.mask_id).sum() == 0


def test_question_span(tok):
    r = render_item(make_item(["a", "b"], question="Is it a refund request?"), tok)
    q = r.input_ids[r.q_start:r.q_end]
    assert q == tok.ids("Is it a refund request?")
    assert r.input_ids[r.q_start - 1] == tok.sep_id and r.input_ids[r.q_end] == tok.sep_id


def test_option_cap_per_option_not_divided_by_k(tok):
    cfg = RenderConfig()
    long = "word " * 200
    for k in (2, 20):
        r = render_item(make_item([long] * k), tok, cfg)
        lens = [e - s - 1 for s, e in zip(r.opt_start, r.opt_end, strict=True)]
        assert lens == [cfg.opt_cap] * k


def test_no_starvation_with_64_options(tok):
    cfg = RenderConfig()
    state = "the account history shows " * 400
    r = render_item(make_item(["a fairly long label description " * 6] * 64, state=state), tok, cfg)
    assert r.state_len >= cfg.min_state_tokens
    assert len(r.input_ids) <= cfg.max_tokens
    assert max(r.position_ids) < cfg.max_positions
    lens = [e - s - 1 for s, e in zip(r.opt_start, r.opt_end, strict=True)]
    assert min(lens) >= cfg.opt_min
    assert len(set(lens)) == 1  # one common cap, chosen deterministically


def test_options_trimmed_before_state(tok):
    cfg = RenderConfig(max_tokens=600)
    state = "evidence " * 600
    r = render_item(make_item(["option text that is long " * 10] * 20, state=state), tok, cfg)
    lens = [e - s - 1 for s, e in zip(r.opt_start, r.opt_end, strict=True)]
    assert max(lens) < cfg.opt_cap  # options were trimmed ...
    assert r.state_len >= cfg.min_state_tokens  # ... and the state kept its floor


def test_state_fills_position_budget(tok):
    cfg = RenderConfig()
    r = render_item(make_item(["short", "also short"], state="token " * 2000), tok, cfg)
    assert max(r.position_ids) == cfg.max_positions - 1  # the span is used fully, never exceeded
    assert r.input_ids[1:1 + r.state_len] == tok.ids("token " * 2000)[:r.state_len]  # head of the state is kept


def test_question_cap(tok):
    cfg = RenderConfig()
    r = render_item(make_item(["a", "b"], question="why " * 300), tok, cfg)
    assert r.q_end - r.q_start == cfg.q_cap


def test_deterministic(tok):
    item = make_item(["x " * 90] * 30, state="s " * 900)
    assert render_item(item, tok) == render_item(item, tok)


def test_fixtures_render_within_limits(tok, fixtures_dir):
    cfg = RenderConfig()
    for it in load_jsonl(fixtures_dir / "items.jsonl"):
        r = render_item(it, tok, cfg)
        assert len(r.opt_start) == len(it["options"])
        assert len(r.input_ids) <= cfg.max_tokens and max(r.position_ids) < cfg.max_positions


def test_collate_pads_tokens_and_options(tok):
    a = render_item(make_item(["a", "b"]), tok)
    b = render_item(make_item(["a", "b", "c", "d", "e"], state="longer state " * 20), tok)
    batch = collate([a, b])
    L = max(len(a.input_ids), len(b.input_ids))
    assert batch["input_ids"].shape == (2, L) and batch["opt_start"].shape == (2, 5)
    assert batch["opt_mask"].tolist() == [[True, True, False, False, False], [True] * 5]
    assert (batch["input_ids"][0, len(a.input_ids):] == tok.pad_id).all()
    assert (batch["segment_ids"][0, len(a.input_ids):] == -1).all()
    assert batch["q_mask"][1].sum() == b.q_end - b.q_start
    assert batch["input_ids"].dtype == np.int64 and batch["opt_mask"].dtype == bool


def test_head_and_tail_keeps_the_end_of_a_long_state(tok):
    words = [f"w{i}" for i in range(2000)]
    item = make_item(["refund", "cancel"], state=" ".join(words) + " FINALINSTRUCTION")
    cfg = RenderConfig(tail_frac=0.25)
    r = render_item(item, tok, cfg)
    v1 = render_item(item, tok)
    assert r.state_len == v1.state_len and len(r.input_ids) == len(v1.input_ids)
    state = r.input_ids[1:1 + r.state_len]
    assert tok.gap_id in state
    full = tok.ids(item["state"])
    assert state[-20:] == full[-20:] and tok.gap_id not in v1.input_ids
    assert r.position_ids == v1.position_ids


def test_head_and_tail_is_identical_when_state_fits(tok):
    item = make_item(["refund", "cancel"], state="short state that fits easily")
    assert render_item(item, tok, RenderConfig(tail_frac=0.25)) == render_item(item, tok)


def test_render_config_round_trip():
    cfg = RenderConfig(max_positions=1024, max_tokens=2048, tail_frac=0.3)
    assert RenderConfig.from_dict(cfg.to_dict()) == cfg
    assert RenderConfig.from_dict({"unknown": 1}) == RenderConfig()


def test_tokenizer_cache_is_bounded_for_long_texts(tok):
    # R2: a server sees many unique long states; caching them grows RSS without bound
    tok._cache.clear()
    long_state = "word " * 1000  # 5,000 chars
    assert tok.ids(long_state) == tok.ids(long_state)  # still correct
    assert long_state not in tok._cache
    short = "Which option applies?"
    tok.ids(short)
    assert short in tok._cache


def test_tokenizer_cache_total_chars_capped(tok):
    tok._cache.clear()
    from mayaz.model import render
    for i in range(50):
        tok.ids(f"{i} " + "x" * (render.CACHE_MAX_TEXT_CHARS - 10))
    assert tok._cache_chars <= render.CACHE_MAX_TOTAL_CHARS


SEL = RenderConfig(select=True)
FILLER = "The quarterly report lists routine facility updates and staffing notes for the regional office."


def _long_state(needle: str, n: int = 120, at: int = 60) -> str:
    sents = [f"{FILLER} Section {i}." for i in range(n)]
    sents.insert(at, needle)
    return " ".join(sents)


def test_select_leaves_short_states_byte_identical(tok):
    it = make_item(["refund", "card lost", "x"])
    assert render_item(it, tok, SEL) == render_item(it, tok)


def test_select_keeps_head_and_the_query_matching_sentence(tok):
    needle = "Refunds for damaged espresso machines require a photo of the broken grinder."
    it = make_item(["photo of the grinder required", "no refund possible"], state=_long_state(needle),
                   question="What does a refund for a damaged espresso machine require?")
    plain, sel = render_item(it, tok), render_item(it, tok, SEL)
    state_ids = tok.ids(it["state"])
    assert sel.state_len <= plain.state_len  # never more state than the budget
    kept = sel.input_ids[1:1 + sel.state_len]
    assert kept[:32] == state_ids[:32]  # the head (titles, headers) is always kept
    needle_ids = tok.ids(" " + needle)  # in-document: tokenised with its leading space
    assert any(kept[i:i + len(needle_ids)] == needle_ids for i in range(len(kept)))  # mid-document clause found
    assert not any(plain.input_ids[i:i + len(needle_ids)] == needle_ids for i in range(len(plain.input_ids)))
    assert tok.gap_id in kept  # cuts are marked


def test_select_is_deterministic_and_keeps_original_order(tok):
    needle = "Clause 7: travel expenses above 500 euros need director approval."
    it = make_item(["director approval", "no approval"], state=_long_state(needle, at=90),
                   question="Who must approve travel expenses above 500 euros?")
    a, b = render_item(it, tok, SEL), render_item(it, tok, SEL)
    assert a == b
    kept = a.input_ids[1:1 + a.state_len]
    pos = [i for i in range(len(kept)) if kept[i:i + 3] == tok.ids("Section 1")[:3]]
    assert pos == sorted(pos)


def test_select_handles_states_without_sentence_breaks(tok):
    import json
    blob = json.dumps({f"field_{i}": ["value"] * 20 for i in range(400)})  # one giant "sentence"
    it = make_item(["field_7", "field_9"], state=blob, question="Which field holds the status?")
    r = render_item(it, tok, SEL)
    assert 0 < r.state_len <= render_item(it, tok).state_len


def test_select_config_round_trips_through_render_json():
    assert RenderConfig.from_dict(SEL.to_dict()) == SEL
