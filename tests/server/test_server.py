"""M4.4: FastAPI server (no torch): parity with the reference ONNX pipeline, input limits, banned imports."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from mayaz.export.onnx import export_onnx
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config
from mayaz.model.render import TOKENIZER_PATH, TextEncoder, collate, render_item
from mayaz.runtime import Session, softmax, temperature_for
from mayaz.text import option_text
from tests.conftest import load_jsonl

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "items.jsonl"
TEMPS = {"global": 1.3, "by_bucket": {"2": 0.9}, "by_key": {"choice|3-5": 2.0}, "n": {}, "clamp": [0.5, 5.0]}


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    d = tmp_path_factory.mktemp("srv")
    torch.manual_seed(0)
    items = load_jsonl(FIX)
    export_onnx(MayaZ(tiny_config()).eval(), d / "model.onnx", next(i for i in items if len(i["options"]) >= 3))
    (d / "temperatures.json").write_text(json.dumps(TEMPS))
    return d


@pytest.fixture(scope="module")
def client(artifacts):
    env = {"MAYAZ_MODEL": str(artifacts / "model.onnx"), "MAYAZ_TOKENIZER": str(TOKENIZER_PATH),
           "MAYAZ_TEMPERATURES": str(artifacts / "temperatures.json"), "MAYAZ_MIN_CONFIDENCE": "0.5",
           # the RSS check measures this pytest process (torch and every earlier test loaded), not a server
           "MAYAZ_RSS_BUDGET_MB": "100000"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    from app.main import app
    with TestClient(app) as c:
        yield c
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def request_of(item):
    """API request whose rendered option texts equal the item's (description = text after 'name: ')."""
    opts = []
    for o in item["options"]:
        base = option_text(item["type"], o["key"], None)
        desc = o["text"][len(base) + 2:] if o["text"].startswith(base + ": ") else (
            None if o["text"] == base else o["text"])
        opts.append({"key": o["key"], "description": desc})
    return {"type": item["type"], "state": item["state"], "question": item["question"], "options": opts}


def reference(artifacts, req):
    item = {**req, "options": [{"key": o["key"], "text": option_text(req["type"], o["key"], o["description"])}
                               for o in req["options"]]}
    z = Session(artifacts / "model.onnx").logits(collate([render_item(item, TextEncoder())]))[0]
    return softmax(z, temperature_for(TEMPS, req["type"], len(z)))


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"ok": True}
    assert client.get("/readyz").json()["ok"] is True


def test_parity_with_reference_pipeline(client, artifacts):
    items = [it for it in load_jsonl(FIX) if it["type"] in ("choice", "noul", "score")][:12]
    for it in items:
        req = request_of(it)
        assert [option_text(it["type"], o["key"], o["description"]) for o in req["options"]] == \
            [o["text"] for o in it["options"]]
        r = client.post("/decide", json=req)
        assert r.status_code == 200, r.text
        body = r.json()
        p = np.array([body["probabilities"][o["key"]] for o in req["options"]])
        assert np.abs(p - reference(artifacts, req)).max() < 1e-5
        assert body["choice"] == req["options"][int(p.argmax())]["key"]
        assert body["confidence"] == pytest.approx(p.max())
        assert body["abstain"] == (p.max() < 0.5)


def test_long_option_lists_use_the_tournament(client):
    req = {"type": "choice", "state": "Please move 50 dollars to savings.", "question": "Which intent?",
           "options": [{"key": f"intent_{i}", "description": None} for i in range(100)]}
    body = client.post("/decide", json=req).json()
    assert len(body["probabilities"]) == 100 and abs(sum(body["probabilities"].values()) - 1) < 1e-4


@pytest.mark.parametrize("bad", [
    {"options": [{"key": "a"}]},
    {"options": [{"key": "a"}, {"key": "a"}]},
    {"options": [{"key": f"k{i}"} for i in range(257)]},
    {"type": "ranking"},
    {"state": "x" * 20001},
    {"question": ""},
    {"options": [{"key": "a", "description": "y" * 501}, {"key": "b"}]},
    {"options": [{"key": "a" * 81}, {"key": "b"}]},
    {"state": "hello <OPT> world"},
])
def test_limits_return_422(client, bad):
    base = {"type": "choice", "state": "s", "question": "q?", "options": [{"key": "a"}, {"key": "b"}]}
    assert client.post("/decide", json={**base, **bad}).status_code == 422


def test_json_state_is_accepted(client):
    req = {"type": "choice", "state": {"agent": {"autonomy": "checkpointed"}}, "question": "What now?",
           "options": [{"key": "continue"}, {"key": "stop"}]}
    assert client.post("/decide", json=req).status_code == 200


def test_server_never_imports_banned_packages():
    code = ("import sys; import app.main; "
            "bad = [m for m in ('torch', 'transformers', 'optimum', 'sentence_transformers', 'accelerate', 'scipy')"
            " if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'server'}:{ROOT / 'src'}"}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_server_requirements_are_pinned_and_match_export():
    lines = (ROOT / "server" / "requirements.txt").read_text().splitlines()
    pins = dict(line.split("==") for line in lines if line.strip() and not line.startswith("#"))
    assert set(pins) == {"fastapi", "uvicorn", "onnxruntime", "tokenizers", "numpy"}
    dev = dict(line.split("==") for line in (ROOT / "requirements-dev.txt").read_text().splitlines()
               if "==" in line and not line.startswith("#"))
    assert pins["onnxruntime"] == dev["onnxruntime"] and pins["tokenizers"] == dev["tokenizers"]


def test_model_reads_render_json(artifacts, tmp_path):
    import json
    import shutil

    from app.inference import Model

    from mayaz.model.render import DEFAULT_RENDER, RenderConfig
    shutil.copy(artifacts / "model.onnx", tmp_path / "model.onnx")
    m = Model(tmp_path / "model.onnx", TOKENIZER_PATH, artifacts / "temperatures.json")
    assert m.render == DEFAULT_RENDER
    (tmp_path / "render.json").write_text(json.dumps(RenderConfig(tail_frac=0.25).to_dict()))
    m = Model(tmp_path / "model.onnx", TOKENIZER_PATH, artifacts / "temperatures.json")
    assert m.render.tail_frac == 0.25


def test_wide_lists_with_long_states_are_head_truncated_to_512(artifacts, tmp_path):
    # engineer decision 2026-10-15: K > 64 with a long state runs the tournament on the plain 512-position render,
    # never select-then-read at a larger budget (bounds latency at 0.1 vCPU)
    import json
    import shutil

    from app.inference import DIRECT_MAX, Model

    from mayaz.model.render import RenderConfig
    shutil.copy(artifacts / "model.onnx", tmp_path / "model.onnx")
    (tmp_path / "render.json").write_text(json.dumps(RenderConfig(select=True, max_positions=1024).to_dict()))
    m = Model(tmp_path / "model.onnx", TOKENIZER_PATH, artifacts / "temperatures.json")
    # direct path: the serving length (SERVE_MAX_POSITIONS, engineer decision 2026-10-31), not the release's own
    assert m.render_for(DIRECT_MAX).select and m.render_for(DIRECT_MAX).max_positions == 1536
    wide = m.render_for(DIRECT_MAX + 1)
    assert not wide.select and wide.max_positions == 512


def test_v2_releases_serve_at_1536_positions_and_v1_artifacts_stay_at_512(artifacts, tmp_path, monkeypatch):
    # engineer decision 2026-10-31: L_quality 1,536 (length probe) with ONNX Runtime arena policy P1 is the 400 MB
    # server default; it applies to releases that ship render.json (V2), V1 artifacts were never probed at 1,536
    import json
    import shutil

    from app.inference import SERVE_MAX_POSITIONS, Model

    from mayaz.model.render import RenderConfig
    monkeypatch.delenv("MAYAZ_MAX_POSITIONS", raising=False)
    assert SERVE_MAX_POSITIONS == 1536
    shutil.copy(artifacts / "model.onnx", tmp_path / "model.onnx")
    m = Model(tmp_path / "model.onnx", TOKENIZER_PATH, artifacts / "temperatures.json")
    assert m.render.max_positions == 512  # V1: no render.json
    (tmp_path / "render.json").write_text(json.dumps(RenderConfig(max_positions=512).to_dict()))
    m = Model(tmp_path / "model.onnx", TOKENIZER_PATH, artifacts / "temperatures.json")
    assert m.render.max_positions == 1536 and m.render.max_tokens == 1536
    assert m.render_for(65).max_positions == 512  # the tournament path keeps its 512 positions
    monkeypatch.setenv("MAYAZ_MAX_POSITIONS", "512")
    assert Model(tmp_path / "model.onnx", TOKENIZER_PATH, artifacts / "temperatures.json").render.max_positions == 512
    # above the shipped total the static path widens max_tokens as the probe's render family does (positions + the
    # option room), or the release's 1,536 total would cap a 4,096-position request at 1,536 (jevlen 2026-10-31)
    monkeypatch.setenv("MAYAZ_MAX_POSITIONS", "4096")
    r = Model(tmp_path / "model.onnx", TOKENIZER_PATH, artifacts / "temperatures.json").render
    assert (r.max_positions, r.max_tokens) == (4096, 5120)


def test_server_defaults_to_arena_policy_p1(client):
    assert client.app.state.model.session.allocator == "p1"


def _v2_release(artifacts, tmp_path, curve_alloc="p1", points=None):
    import json
    import shutil

    from mayaz.model.render import RenderConfig
    shutil.copy(artifacts / "model.onnx", tmp_path / "model.onnx")
    (tmp_path / "render.json").write_text(json.dumps(RenderConfig().to_dict()))
    MB = 1 << 20
    pts = points or [[n, (200 + n / 20) * MB] for n in (128, 512, 1536, 2560, 3072, 4096, 5120)]
    (tmp_path / "memcurve.json").write_text(json.dumps({
        "graph_size_bytes": (tmp_path / "model.onnx").stat().st_size, "allocator": curve_alloc, "points": pts,
        "rss_ref_mb": 190.0, "margin": 0.10}))
    return tmp_path / "model.onnx"


def test_dynamic_cap_follows_the_detected_limit(artifacts, tmp_path, monkeypatch):
    # engineer decision 2026-10-31: the token ceiling follows the box's memory (app/memcap.py), within the length
    # probe's validated render family and the longest measured length
    from app.inference import Model
    monkeypatch.setenv("MAYAZ_ORT_ALLOCATOR", "p1")
    monkeypatch.delenv("MAYAZ_MAX_POSITIONS", raising=False)
    m = Model(_v2_release(artifacts, tmp_path), TOKENIZER_PATH, artifacts / "temperatures.json")
    root = tmp_path / "root"
    (root / "proc").mkdir(parents=True)
    (root / "proc/meminfo").write_text("MemTotal: 67108864 kB\n")
    m.configure_cap({"MAYAZ_MEM_LIMIT_MB": "512"}, str(root), rss_mb=210.0)
    small = dict(m.cap)
    assert small["mode"] == "dynamic" and small["limit_source"] == "env" and small["overhead_mb"] == 20.0
    assert small["basis"] == "memory" and m.render.max_tokens == small["max_tokens"] <= 1536
    m.configure_cap({}, str(root), rss_mb=210.0)  # 64 GB host: the quality bound
    assert (m.render.max_positions, m.render.max_tokens, m.cap["basis"]) == (4096, 5120, "quality")
    assert m.render_for(65).max_positions == 512  # the tournament keeps 512 positions
    m.configure_cap({"MAYAZ_MEMCAP": "off"}, str(root), rss_mb=210.0)
    assert m.cap["mode"] == "static" and m.render.max_positions == 1536


def test_cap_falls_back_to_static_without_a_matching_curve(artifacts, tmp_path, monkeypatch):
    from app.inference import Model
    monkeypatch.setenv("MAYAZ_ORT_ALLOCATOR", "p1")
    m = Model(_v2_release(artifacts, tmp_path, curve_alloc="off"), TOKENIZER_PATH, artifacts / "temperatures.json")
    m.configure_cap({}, "/", rss_mb=210.0)
    assert m.cap["mode"] == "static" and "allocator" in m.cap["reason"] and m.render.max_positions == 1536


def test_v1_artifacts_keep_512_positions_under_the_dynamic_cap(artifacts, tmp_path, monkeypatch):
    from app.inference import Model
    monkeypatch.setenv("MAYAZ_ORT_ALLOCATOR", "p1")
    path = _v2_release(artifacts, tmp_path)
    (tmp_path / "render.json").unlink()
    m = Model(path, TOKENIZER_PATH, artifacts / "temperatures.json")
    m.configure_cap({}, "/", rss_mb=210.0)
    assert m.cap["mode"] == "dynamic" and m.render.max_positions == 512


def test_watchdog_tightens_when_a_request_breaks_the_budget(artifacts, tmp_path, monkeypatch):
    from app.inference import Model
    monkeypatch.setenv("MAYAZ_ORT_ALLOCATOR", "p1")
    m = Model(_v2_release(artifacts, tmp_path), TOKENIZER_PATH, artifacts / "temperatures.json")
    m.configure_cap({"MAYAZ_MEM_LIMIT_MB": "4096"}, "/", rss_mb=210.0)
    before = m.render.max_tokens
    m.watch(300.0, 310.0)  # under the budget: nothing
    assert m.render.max_tokens == before
    m.watch(300.0, 4000.0)  # the peak rose past 400/512 of the limit during this request
    assert m.render.max_tokens < before and m.cap["tightened"] == 1
    m.watch(4000.0, 4000.0)  # no new peak: no further tightening
    assert m.cap["tightened"] == 1


def test_items_that_cannot_fit_the_cap_get_413_without_request_text(client):
    import dataclasses
    model = client.app.state.model
    keep = model.render
    model.render = dataclasses.replace(keep, max_positions=64, max_tokens=64)
    try:
        opts = [{"key": f"opt{i}", "description": "secret words " * 20} for i in range(10)]
        r = client.post("/decide", json={"type": "choice", "state": "private state text", "question": "Which?",
                                         "options": opts})
        assert r.status_code == 413
        body = r.json()
        assert body["token_cap"] == 64 and "secret" not in r.text and "private" not in r.text
    finally:
        model.render = keep
    r = client.get("/model")
    assert r.headers["X-MayaZ-Token-Cap"] == str(keep.max_tokens) and "memcap" in r.json()
