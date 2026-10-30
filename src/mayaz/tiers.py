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
