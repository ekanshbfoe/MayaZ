"""V2.3: per-source Cleanlab matrices, label-issue flags, confusion pairs and the relabel selection."""
import numpy as np

from mayaz.clean.label_issues import FLOOR, confusion_pairs, find_issues, select_rows, source_matrix


def _rows(n=300, k=4, flip=30, seed=0):
    rng = np.random.default_rng(seed)
    keys = [f"c{i}" for i in range(k)]
    out = []
    for i in range(n):
        true = i % k
        p = np.full(k, 0.02)
        p[true] = 1 - 0.02 * (k - 1)
        p = rng.dirichlet(p * 50)
        gold = (true + 1) % k if i < flip else true  # the first `flip` rows carry a wrong label
        out.append({"row_id": f"s/train/{i}", "source": "s", "fold": i % 5, "keys": keys, "gold": keys[gold],
                    "pred": p.tolist()})
    return out


def test_source_matrix_fills_missing_columns_with_floor_and_renormalises():
    rows = [{"row_id": "a", "source": "s", "keys": ["x", "y"], "gold": "x", "pred": [0.7, 0.3]},
            {"row_id": "b", "source": "s", "keys": ["y", "z"], "gold": "z", "pred": [0.4, 0.6]}]
    keys, labels, P = source_matrix(rows)
    assert keys == ["x", "y", "z"] and labels.tolist() == [0, 2]
    np.testing.assert_allclose(P.sum(1), 1)
    assert P[0, 2] == min(P[0]) and abs(P[0, 2] - FLOOR / (1 + FLOOR)) < 1e-9


def test_find_issues_flags_mostly_the_flipped_rows():
    recs = find_issues(_rows())
    flagged = {r["row_id"] for r in recs if r["issue"]}
    flipped = {f"s/train/{i}" for i in range(30)}
    assert len(flagged & flipped) >= 25 and len(flagged - flipped) <= 10
    r0 = next(r for r in recs if r["row_id"] == "s/train/0")
    assert r0["pred_top"] != r0["gold"] and 0 <= r0["quality"] <= 1 and r0["margin"] >= 0


def test_confusion_pairs_counts_gold_to_pred():
    recs = find_issues(_rows())
    pairs = confusion_pairs(recs)
    assert pairs["s"][0][1] >= 7  # most common (gold, pred) confusion with its count


def test_select_rows_respects_quota_priority_and_source_cap():
    recs = find_issues(_rows())
    teacher = {r["row_id"]: {"disputed": False, "max_p": 0.9} for r in recs}
    sel = select_rows(recs, teacher, quota=40, source_cap=0.5)
    assert len(sel) == 40 and len({s["row_id"] for s in sel}) == 40
    assert sum(s["row_id"] in {f"s/train/{i}" for i in range(30)} for s in sel) >= 25
    assert all("priority" in s and "reasons" in s for s in sel)
