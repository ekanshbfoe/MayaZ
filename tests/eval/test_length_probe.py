"""scripts/length_probe.py: identical renders are scored once, long items are the ones cut at the shortest length."""
import importlib.util
from pathlib import Path

import numpy as np

from mayaz.model.render import RenderConfig, TextEncoder, render_item

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("length_probe", ROOT / "scripts/length_probe.py")
LP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LP)


def _item(i, words, depth=None, gate1=False):
    opts = [{"key": "a", "description": None}, {"key": "b", "description": None}] if gate1 else \
        [{"key": "a", "text": "a"}, {"key": "b", "text": "b"}]
    it = {"id": f"x{i}", "type": "choice", "state": " ".join(f"w{j}" for j in range(words)), "question": "Which?",
          "options": opts, "gold": "a"}
    if depth is not None:
        it["meta"] = {"depth": depth}
    return it


def test_probe_reuses_identical_renders_and_marks_long_items():
    tok = TextEncoder()
    cfgs = {L: RenderConfig(max_positions=L) for L in (128, 256)}
    items = [_item(0, 10), _item(1, 400, depth=.9, gate1=True)]
    calls = []

    def logits(r):  # right only when the full long state is visible
        calls.append(r.state_len)
        return np.array([1.0, 0.0]) if r.state_len > 200 or r.state_len < 50 else np.array([0.0, 1.0])

    res = LP.probe(items, tok, cfgs, logits)
    assert len(calls) == 3  # the short item is identical at both lengths: scored once
    assert res[128]["x0"][0] == res[256]["x0"][0] == 1
    assert res[128]["x1"] == (0, res[128]["x1"][1]) and res[256]["x1"][0] == 1
    s = LP.summarize({"t": items}, {"t": res})["t"]
    assert s["n_long"] == 1 and s["by_length"]["128"]["long_accuracy"] == 0.0
    assert s["by_length"]["256"]["long_accuracy"] == 1.0 and s["by_length"]["256"]["accuracy"] == 1.0
    assert s["by_length"]["128"]["accuracy_by_depth"] == {"last_third": 0.0}


def test_aggregate_reports_paired_long_gain():
    run = lambda lo, hi: {"sets": {"t": {"n": 2, "n_long": 1, "by_length": {  # noqa: E731
        "128": {"accuracy": .5, "long_accuracy": lo}, "256": {"accuracy": 1.0, "long_accuracy": hi}}}}}
    m = LP.aggregate([run(0.0, 1.0), run(0.5, 1.0)], [128, 256])["t"]["by_length"]
    assert m["256"]["long_gain_vs_min"] == 0.75 and m["128"]["long_gain_vs_min"] == 0.0
    assert np.isclose(m["256"]["long_gain_se"], 0.25)


def test_render_for_keeps_shipped_lengths_and_widens_max_tokens_above_them():
    base = {"max_positions": 512, "max_tokens": 1536, "opt_cap": 48}
    assert LP.render_for(base, 1024) == {**base, "max_positions": 1024}  # as the CPU probe ran
    assert LP.render_for(base, 1536)["max_tokens"] == 1536
    # above the shipped total, the options keep the same room beside the state as at 512 (1,024 tokens)
    assert LP.render_for(base, 3072) == {**base, "max_positions": 3072, "max_tokens": 4096}
    cfg = RenderConfig.from_dict(LP.render_for(base, 3072))
    tok = TextEncoder()
    r = render_item({"id": "x", "type": "choice", "state": " ".join(f"w{j}" for j in range(5000)),
                        "question": "Which?", "options": [{"key": "a", "text": "a"}, {"key": "b", "text": "b"}],
                        "gold": "a"}, tok, cfg)
    assert 2900 < r.state_len <= 3072


def test_providers_pin_one_gpu_per_worker():
    assert LP.providers("cpu", 0) == ["CPUExecutionProvider"]
    assert LP.providers("cuda", 3) == [("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"]
