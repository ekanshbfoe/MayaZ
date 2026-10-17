"""mayaz.teachers.rows / prompts: Phase 1b teacher rows, contamination keys and Qwen prompt pairs."""
from mayaz.teachers import prompts as P
from mayaz.teachers import rows as R


def test_segment_keys_ignore_field_prefixes_case_and_spacing():
    a = R.segment_keys("Premise: The cat sat on the  mat today.\nHypothesis: A cat is sitting somewhere.")
    b = R.segment_keys("Sentence 1: the cat sat on the mat today.")
    assert a & b and len(a) == 2


def test_short_segments_carry_no_key():
    assert R.segment_keys("Hypothesis: Yes.") == set()


def test_external_rows_render_like_mayaz_items():
    nli = R.render_external("mnli", {"premise": "P text here, long enough.", "hypothesis": "H.", "label": 2})
    assert nli["task"] == "nli" and nli["label"] == 2 and nli["state"].startswith("Premise: ")
    w = R.render_external("wanli", {"premise": "p", "hypothesis": "h", "gold": "neutral"})
    assert w["label"] == R.TASK_KEYS["nli"].index("neutral")
    bq = R.render_external("boolq", {"passage": "Some passage.", "question": "is it true", "answer": False})
    assert bq["question"] == "Is it true?" and bq["label"] == R.TASK_KEYS["boolq"].index("false")
    pw = R.render_external("paws", {"sentence1": "a", "sentence2": "b", "label": 1})
    assert pw["label"] == R.TASK_KEYS["paws"].index("true") and pw["question"] == R.PAWS_Q


def test_mnli_unlabelled_rows_are_dropped():
    assert R.render_external("mnli", {"premise": "p", "hypothesis": "h", "label": -1}) is None


def test_contaminated_rows_are_excluded():
    held = R.segment_keys("Sentence 1: The held-out evaluation sentence is here.")
    rows = [R.render_external("paws", {"sentence1": "The held-out evaluation sentence is here.",
                                       "sentence2": "Something else entirely different.", "label": 0}),
            R.render_external("paws", {"sentence1": "A clean training sentence for the teacher.",
                                       "sentence2": "Another clean training sentence here.", "label": 1})]
    kept = [r for r in rows if not R.contaminated(r["state"], held)]
    assert len(kept) == 1 and "clean" in kept[0]["state"]


def test_qwen_prompt_pair_shares_the_context_prefix_and_differs_only_in_the_ask():
    item = {"state": "User request:\nhi\n\nAssistant response:\nhello", "question": "The response is helpful."}
    std, neg = P.prompt_pair(item)
    common = next(i for i, (x, y) in enumerate(zip(std, neg, strict=False)) if x != y)
    assert common > len(item["state"]) and std != neg
    q_std, q_neg = P.prompt_pair({"state": "Passage.", "question": "Is water wet?"})
    assert "answer to the question yes" in q_std and "answer to the question no" in q_neg
