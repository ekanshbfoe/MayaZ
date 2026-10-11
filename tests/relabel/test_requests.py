"""V2.4: relabel request lines (candidate sets from the out-of-fold student and Kev-4B) and the pilot sample."""
from mayaz.relabel.requests import build_request, stratified_sample


def _probe(n=30, source="clinc150", rid="clinc150/train/1"):
    return {"id": rid + "#probe", "source": source, "type": "choice", "state": "s", "question": "q",
            "options": [{"key": f"k{i}", "text": f"t{i}"} for i in range(n)], "gold": "k0",
            "meta": {"row_id": rid}}


def test_build_request_restricts_candidates_and_keeps_fields():
    r = build_request(_probe(), student={"k29": 0.9}, kev={"k28": 0.8})
    assert r["row_id"] == "clinc150/train/1" and r["gold"] == "k0" and len(r["cand"]) == 20
    assert {"k0", "k29", "k28"} <= set(r["cand"])
    assert set(r) >= {"row_id", "source", "type", "state", "question", "options", "gold", "cand"}


def test_stratified_sample_is_deterministic_and_spreads_sources():
    probes = [_probe(3, s, f"{s}/train/{i}") for s in ("a", "b", "c") for i in range(100)]
    x = stratified_sample(probes, 30, seed=0)
    assert x == stratified_sample(probes, 30, seed=0)
    assert len(x) == 30 and {p["source"] for p in x} == {"a", "b", "c"}
    assert all(sum(p["source"] == s for p in x) == 10 for s in "abc")
