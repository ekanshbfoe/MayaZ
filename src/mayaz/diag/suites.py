"""Self-built diagnostic suites (seeded, rule-based, no model in the loop).

- noise: base items with the state perturbed (mayaz.diag.perturb VARIANTS); question and options stay clean.
- ood: option sets from routing / intent items paired with (a) their own state (control), (b) an unrelated state,
  (c) junk input, (d) the unrelated state plus a "none of these" option.
- order: choice items asked in 5 seeded option orders (order 0 = the original).
Base items are MayaZ items ({"id", "type", "state", "question", "options": [{"key", "text"}], "gold", "source"})
or already-normalised diagnose items ({"options": [{"key", "description"}]}).
"""
from __future__ import annotations

import random
import string

from mayaz.diag.perturb import VARIANTS, variant
from mayaz.text import option_text

OOD_SOURCES = ("banking77", "clinc150", "massive", "typed_decisions")
UNRELATED_SOURCES = ("dbpedia14", "boolq", "snli")
JUNK = ("asdf qwer zxcv hjkl", "Lorem ipsum dolor sit amet, consectetur adipiscing elit.", "hi", "?", "ok thanks",
        "🙂🙂🙂", "...", "test test test", "1234 5678 9012", "blah")
NONE_KEY = "none_of_these"
N_ORDERS = 5


def request_options(it: dict) -> list[dict] | None:
    """[{key, description}] whose option_text reproduces the item's option texts exactly, else None."""
    if "description" in it["options"][0]:
        return [{"key": o["key"], "description": o["description"]} for o in it["options"]]
    out = []
    for o in it["options"]:
        base = option_text(it["type"], o["key"], None)
        d = None if o["text"] == base else (o["text"][len(base) + 2:] if o["text"].startswith(base + ": ")
                                            else o["text"])
        if option_text(it["type"], o["key"], d) != o["text"]:
            return None
        out.append({"key": o["key"], "description": d})
    return out


def _base(it: dict, suite: str, sid: str, state, options: list[dict], gold: str | None, meta: dict) -> dict:
    return {"id": f"{suite}/{sid}", "benchmark": suite, "group": it["id"], "type": it["type"], "state": state,
            "question": it["question"], "options": options, "gold": gold,
            "meta": {"base_id": it["id"], "source": it.get("source", it.get("benchmark")), **meta}}


def stratified(items: list[dict], n: int, seed: str, key=lambda it: it.get("source")) -> list[dict]:
    by: dict[str, list[dict]] = {}
    for it in sorted(items, key=lambda x: x["id"]):
        by.setdefault(key(it), []).append(it)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by.values()):
        out += [v[i] for v in by.values() if i < len(v)]
        i += 1
    return sorted(out[:n], key=lambda x: x["id"])


def noise_suite(test_items: list[dict], n: int = 300) -> list[dict]:
    pool = [it for it in test_items if isinstance(it["state"], str) and len(it["state"].split()) >= 5
            and request_options(it)]
    out = []
    for it in stratified(pool, n, "noise"):
        opts = request_options(it)
        for v in VARIANTS:
            out.append(_base(it, "noise", f"{it['id']}/{v}", variant(it["state"], v, it["id"]), opts, it["gold"],
                             {"variant": v}))
    return out


def ood_suite(test_items: list[dict], n: int = 200) -> list[dict]:
    bases = stratified([it for it in test_items if it.get("source") in OOD_SOURCES and it["type"] == "choice"
                        and len(it["options"]) >= 3 and request_options(it)], n, "ood")
    unrelated = sorted((it for it in test_items if it.get("source") in UNRELATED_SOURCES
                        and isinstance(it["state"], str)), key=lambda x: x["id"])
    if not bases or not unrelated:
        raise ValueError(f"ood suite needs {OOD_SOURCES} items and {UNRELATED_SOURCES} states")
    out = []
    for i, it in enumerate(bases):
        rng = random.Random(f"ood|{it['id']}")
        opts = request_options(it)
        other = unrelated[rng.randrange(len(unrelated))]["state"]
        junk = JUNK[i % len(JUNK)] if i % 3 else "".join(rng.choice(string.ascii_letters + " ") for _ in range(40))
        none = {"key": NONE_KEY, "description": "None of these options applies to the text."}
        out += [_base(it, "ood", f"{it['id']}/control", it["state"], opts, it["gold"], {"kind": "control"}),
                _base(it, "ood", f"{it['id']}/unrelated", other, opts, None, {"kind": "unrelated"}),
                _base(it, "ood", f"{it['id']}/junk", junk, opts, None, {"kind": "junk"}),
                _base(it, "ood", f"{it['id']}/unrelated_none", other, [*opts, none], NONE_KEY,
                      {"kind": "unrelated_none"})]
    return out


def order_suite(items: list[dict], n: int, seed: str) -> list[dict]:
    pool = [it for it in items if it["type"] == "choice" and len(it["options"]) >= 3 and request_options(it)]
    out = []
    for it in stratified(pool, n, f"order|{seed}", key=lambda x: x.get("source", x.get("benchmark"))):
        opts = request_options(it)
        for o in range(N_ORDERS):
            perm = list(opts)
            if o:
                random.Random(f"order|{it['id']}|{o}").shuffle(perm)
            out.append(_base(it, "order", f"{it['id']}/o{o}", it["state"], perm, it["gold"],
                             {"order": o, "gold_position": [p["key"] for p in perm].index(it["gold"])}))
    return out
