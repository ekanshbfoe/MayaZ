"""Hand-checked items from the 500-row teacher pilot (2026-10-11). Every one must stay valid."""
from collections import Counter

from mayaz.data.schema import validate_item
from tests.conftest import FIXTURES, load_jsonl


def test_fixture_items_are_valid_and_diverse():
    items = load_jsonl(FIXTURES / "items.jsonl")
    assert len(items) >= 20
    for it in items:
        assert validate_item(it) == [], it["id"]
    assert set(Counter(it["type"] for it in items)) == {"choice", "score", "noul"}
    assert set(Counter(it["meta"]["bucket"] for it in items)) == {"2", "3-5", "6-20", "21+"}
    assert any(it["meta"]["disputed"] for it in items)
