"""Per-tier locations shared by the V2 stagers and the judge (Fable audit G32-1 G7): a 32M generation must never pick up
the 17M baseline, noise floor or data report by default."""
from __future__ import annotations

RESEARCH_DIRS = {"mayaz-17m": "research/v2-17m", "mayaz-32m": "research/v2-32m"}
DATA_DIR = "data/mayaz_v2_17m"  # where the training files and their report_<stem>.json live (r9 trains 32M Gen 1)


def research_dir(tier: str) -> str:
    if tier not in RESEARCH_DIRS:
        raise ValueError(f"unknown tier {tier!r}; known: {sorted(RESEARCH_DIRS)}")
    return RESEARCH_DIRS[tier]


def check_best_tier(best: dict, tier: str) -> None:
    """Refuse a baseline record from another tier (records without "tier" are 17M ones)."""
    got = best.get("tier", "mayaz-17m")
    if got != tier:
        raise ValueError(f"best.json {best.get('id')!r} is a {got} baseline, but this run's tier is {tier}")


# The proxy dev set each tier selects on (Fable G32-1 G1): 17M on proxy_dev (ids proxy/...), 32M on proxy-dev-32
# (D1; ids proxy32/..., built from the sources reserved eval-only for it). dataset = the private Kaggle input.
PROXY_SETS = {
    # family_train_block (Fable B10): a selection family leaves the selection score when training holds the block
    # its proxy items come from. 17M: multi-hop is MuSiQue. 32M: every proxy-dev-32 source is reserved eval-only
    # (data.sources.RESERVED_SOURCES), but its multi-hop items are rendered by the MuSiQue generator
    # (v2mix.musique_options: K=4, title: paragraph states, in-text span distractors), the layout musique32 trains on,
    # so the family leaves when a mix holds that block (Fable Phase 1 audit P1-2; B10 keys on the generator).
    "mayaz-17m": {"dir": "data/proxy_dev", "prefix": "proxy_dev", "id_prefix": "proxy/", "dataset": None,
                  "name": "the 17M proxy dev set", "family_train_block": {"multi_hop_long": "musique"}},
    "mayaz-32m": {"dir": "data/mayaz_v2_32m", "prefix": "proxy_dev_32", "id_prefix": "proxy32/",
                  "dataset": "mayaz-proxy-dev-32", "name": "proxy-dev-32",
                  "family_train_block": {"multi_hop_long": "musique32"}},
}


def proxy_set(tier: str) -> dict:
    research_dir(tier)  # unknown tiers are loud
    return PROXY_SETS[tier]


def check_proxy_scores(scores: dict, tier: str) -> None:
    """Refuse a proxy_eval.py score file that was not scored on this tier's proxy set (checked by item id)."""
    want = proxy_set(tier)
    ids = list(scores.get("correct") or {})
    if not ids:
        raise ValueError("proxy score file has no per-item correctness")
    if not all(i.startswith(want["id_prefix"]) for i in ids):
        got = next((s["name"] for s in PROXY_SETS.values() if all(i.startswith(s["id_prefix"]) for i in ids)),
                   "an unknown set")
        raise ValueError(f"proxy scores are on {got}, but a {tier} run selects on {want['name']}")
