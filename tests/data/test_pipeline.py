from collections import Counter

from mayaz.data.pipeline import ITEMS_PER_ROW, TRAIN_CAPS, remove_contaminated, sample_rows
from mayaz.data.sources import SOURCES, Row


def r(i, text, gold="a", split="train", source="banking77"):
    rid = f"{source}/{split}/{i}"
    return Row(rid, source, split, "choice", text, "q?", [{"key": "a", "text": "a"}, {"key": "b", "text": "b"}],
               gold, rid)


def test_caps_cover_every_train_source():
    train = {n for n, s in SOURCES.items() if s.use == "train"}
    assert set(TRAIN_CAPS) == train and set(ITEMS_PER_ROW) <= train


def test_sample_rows_is_deterministic_and_capped():
    rows = [r(i, f"text {i}") for i in range(1000)]
    a, b = sample_rows(rows, 100, seed=1), sample_rows(rows, 100, seed=1)
    assert [x.row_id for x in a] == [x.row_id for x in b] and len(a) == 100
    assert len(sample_rows(rows, 5000, seed=1)) == 1000


def test_sample_rows_balanced_by_gold():
    rows = [r(i, f"t{i}", gold="a") for i in range(900)] + [r(900 + i, f"u{i}", gold="b") for i in range(100)]
    c = Counter(x.gold for x in sample_rows(rows, 200, seed=0, balanced=True))
    assert c == {"a": 100, "b": 100}


def test_remove_contaminated_drops_train_near_duplicates_of_eval_and_merges_groups():
    train = [r(0, "i am still waiting on my new card to arrive in the mail"),
             r(1, "how do i top up my account with apple pay please"),
             r(2, "how do i top up my account with apple pay please!"),
             r(3, "what is the exchange rate for euros today")]
    evals = [r(9, "i am still waiting on my new card to arrive in the mail!", split="test")]
    kept, stats = remove_contaminated(train, evals)
    ids = [x.row_id for x in kept]
    assert "banking77/train/0" not in ids and stats["contaminated"] == 1
    g = {x.row_id: x.group for x in kept}
    assert g["banking77/train/1"] == g["banking77/train/2"] != g["banking77/train/3"]


def test_remove_contaminated_drops_exact_duplicates_within_train():
    kept, stats = remove_contaminated([r(0, "same text here ok"), r(1, "Same  text here ok")], [])
    assert len(kept) == 1 and stats["exact_dupes"] == 1


def test_assemble_items_splits_by_group_validates_and_counts_missing_teacher():
    from mayaz.data.pipeline import assemble_items
    from mayaz.data.schema import validate_item

    rows = [r(i, f"text {i}") for i in range(300)]
    for x in rows[:50]:
        x.group = "shared-group"
    teacher = {x.row_id: {"a": 0.7, "b": 0.3} for x in rows[:-10]}
    splits, stats = assemble_items({"banking77": rows}, teacher, seed=0)
    assert stats["banking77"]["missing_teacher"] == 10
    all_items = [it for s in splits.values() for it in s]
    assert all(validate_item(it) == [] for it in all_items)
    where = {}
    for name, items in splits.items():
        for it in items:
            assert where.setdefault(it["group"], name) == name, "a group crossed splits"
    assert set(splits) == {"train", "calib", "test"}
