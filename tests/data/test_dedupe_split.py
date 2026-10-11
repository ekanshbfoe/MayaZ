from collections import Counter

import pytest

from mayaz.data.dedupe import cluster_near_duplicates, exact_key, minhash_signature, normalize
from mayaz.data.split import assign_split


def test_normalize_and_exact_key():
    assert normalize("  Hello,   WORLD!! ") == "hello, world!!"
    assert exact_key("Hi  there", "Q?") == exact_key("hi there", "q?")
    assert exact_key("hi there", "q1") != exact_key("hi there", "q2")


def test_minhash_similarity_tracks_jaccard():
    a = minhash_signature("i am still waiting on my new card to arrive in the mail")
    b = minhash_signature("i am still waiting on my new card to arrive in the mail!")
    c = minhash_signature("how do i top up my account with apple pay")
    assert (a == b).mean() > 0.8 and (a == c).mean() < 0.2


def test_cluster_near_duplicates_merges_only_close_texts():
    texts = ["i am still waiting on my new card to arrive in the mail",
             "i am still waiting on my new card to arrive in the mail!",
             "how do i top up my account with apple pay",
             "what is the exchange rate for euros today"]
    labels = cluster_near_duplicates(texts, threshold=0.85)
    assert labels[0] == labels[1] and len({labels[0], labels[2], labels[3]}) == 3


def test_assign_split_is_deterministic_by_group_and_close_to_fractions():
    groups = [f"g{i}" for i in range(20000)]
    s = [assign_split(g, seed=0) for g in groups]
    assert s == [assign_split(g, seed=0) for g in groups]
    c = Counter(s)
    assert c["train"] / 20000 == pytest.approx(0.90, abs=0.01)
    assert c["calib"] / 20000 == pytest.approx(0.05, abs=0.006)
    assert c["test"] / 20000 == pytest.approx(0.05, abs=0.006)


def test_cluster_finds_pairs_not_involving_first_bucket_member():
    base = "please transfer the money from my savings account to checking now"
    texts = ["completely unrelated sentence about the weather and rain", base, base + "!", base + "!!"]
    labels = cluster_near_duplicates(texts, threshold=0.85)
    assert labels[1] == labels[2] == labels[3] != labels[0]


def test_split_calib_is_deterministic_halves_by_group_and_independent_of_split():
    from mayaz.data.split import split_calib
    groups = [f"src/train/{i}" for i in range(4000)]
    s = [split_calib(g) for g in groups]
    assert s == [split_calib(g) for g in groups]
    assert set(s) == {"calib_dev", "calib_holdout"}
    assert 0.45 < s.count("calib_dev") / len(s) < 0.55
    # a distinct salt: the halves are not a function of the 90/5/5 assignment hash
    calib = [g for g in groups if assign_split(g) == "calib"] + [f"x/{i}" for i in range(2000)]
    assert 0.4 < [split_calib(g) for g in calib].count("calib_dev") / len(calib) < 0.6
