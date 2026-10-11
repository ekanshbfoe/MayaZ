"""Dataset statistics for REPORT.md."""
from __future__ import annotations

import math
from collections.abc import Callable


def normalized_entropy(it: dict) -> float:
    p = list(it["target"].values())
    if len(p) < 2:
        return 0.0
    return -sum(v * math.log(v) for v in p if v > 0) / math.log(len(p))


def gold_position(it: dict) -> float:
    keys = [o["key"] for o in it["options"]]
    return keys.index(it["gold"]) / (len(keys) - 1)


def gold_is_longest(it: dict) -> bool:
    lens = {o["key"]: len(o["text"]) for o in it["options"]}
    return lens[it["gold"]] == max(lens.values()) and list(lens.values()).count(lens[it["gold"]]) == 1


def rendered_length(it: dict, count: Callable[[str], int], option_cap: int = 48) -> int:
    """Token count of [CLS] state [SEP] question [SEP] (<OPT> option </OPT>)*, options capped per option."""
    n = 1 + count(it["state"]) + 1 + count(it["question"]) + 1
    return n + sum(2 + min(count(o["text"]), option_cap) for o in it["options"])
