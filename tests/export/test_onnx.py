"""M4.1 / M4.2: ONNX export (opset 17) and weight-only INT8, on the tiny random-init model."""
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from mayaz.export.onnx import export_onnx, quantize_embed4, quantize_embed8, quantize_int8
from mayaz.model.decision import MayaZ
from mayaz.model.encoder import tiny_config
from mayaz.model.render import TextEncoder, collate, render_item
from mayaz.runtime import INPUT_NAMES, Session
from mayaz.train.evaluate import MODEL_KEYS
from tests.conftest import load_jsonl

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "items.jsonl"


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MayaZ(tiny_config(num_layers=4)).eval()


@pytest.fixture(scope="module")
def items():
    return load_jsonl(FIX)


@pytest.fixture(scope="module")
def fp32(model, items, tmp_path_factory):
    path = tmp_path_factory.mktemp("onnx") / "m.onnx"
    export_onnx(model, path, items[0])
    return path


def torch_logits(model, batch):
    with torch.no_grad():
        return model(**{k: torch.from_numpy(batch[k]) for k in MODEL_KEYS}).numpy()


def test_input_names_match_model_keys():
    assert tuple(INPUT_NAMES) == tuple(MODEL_KEYS)


def test_opset_17_and_checker(fp32):
    m = onnx.load(str(fp32))
    onnx.checker.check_model(m)
    assert {o.version for o in m.opset_import if o.domain in ("", "ai.onnx")} == {17}


def test_fp32_parity_dynamic_shapes(model, items, fp32):
    sess = Session(fp32)
    tok = TextEncoder()
    ks = set()
    for it in items:  # batch 1, every length and option count in the fixtures
        b = collate([render_item(it, tok)])
        ks.add(b["opt_mask"].shape[1])
        assert np.abs(sess.logits(b) - torch_logits(model, b)).max() < 1e-3
    assert len(ks) >= 3
    b = collate([render_item(it, tok) for it in items[:5]])  # padded batch
    a, t = sess.logits(b), torch_logits(model, b)
    m = b["opt_mask"]
    assert np.abs(a[m] - t[m]).max() < 1e-3 and (a[~m] <= -1e3).all()


def test_int8_quantizes_encoder_matmuls_but_keeps_scorer_fp32(fp32, tmp_path):
    out = tmp_path / "q.onnx"
    info = quantize_int8(fp32, out)
    m = onnx.load(str(out))
    ops = [n.op_type for n in m.graph.node]
    assert ops.count("MatMulNBits") == info["quantized"] > 0
    assert info["excluded"] and all(n in {x.name for x in m.graph.node} for n in info["excluded"])
    assert all(n.attribute and any(a.name == "bits" and a.i == 8 for a in n.attribute)
               for n in m.graph.node if n.op_type == "MatMulNBits")
    assert all(a.i <= 1 for n in m.graph.node if n.op_type == "MatMulNBits"
               for a in n.attribute if a.name == "accuracy_level")


def test_int8_agrees_with_fp32_on_fixtures(model, items, fp32, tmp_path):
    out = tmp_path / "q.onnx"
    quantize_int8(fp32, out)
    q, f = Session(out), Session(fp32)
    tok = TextEncoder()
    agree = [np.argmax(q.logits(b)) == np.argmax(f.logits(b))
             for b in (collate([render_item(it, tok)]) for it in items)]
    assert np.mean(agree) >= 0.9


def test_embed4_quantizes_only_the_token_embedding(fp32, tmp_path):
    i8, e4 = tmp_path / "q.onnx", tmp_path / "e4.onnx"
    quantize_int8(fp32, i8)
    info = quantize_embed4(i8, e4)
    m, before = onnx.load(str(e4)), onnx.load(str(i8))
    ops = [n.op_type for n in m.graph.node]
    gbq = [n for n in m.graph.node if n.op_type == "GatherBlockQuantized"]
    assert len(gbq) == info["embeddings"] == 1
    weights = {t.name: t for t in m.graph.initializer}
    assert weights[gbq[0].input[0]].data_type in (onnx.TensorProto.INT4, onnx.TensorProto.UINT4)
    assert ops.count("MatMulNBits") == [n.op_type for n in before.graph.node].count("MatMulNBits")
    assert "tok_embeddings.weight" not in {t.name.split("encoder.embeddings.")[-1] for t in m.graph.initializer}
    assert e4.stat().st_size < i8.stat().st_size


def test_embed4_agrees_with_int8_on_fixtures(items, fp32, tmp_path):
    i8, e4 = tmp_path / "q.onnx", tmp_path / "e4.onnx"
    quantize_int8(fp32, i8)
    quantize_embed4(i8, e4)
    q, e = Session(i8), Session(e4)
    tok = TextEncoder()
    agree = [np.argmax(q.logits(b)) == np.argmax(e.logits(b))
             for b in (collate([render_item(it, tok)]) for it in items)]
    assert np.mean(agree) >= 0.9


def test_embed8_uses_standard_ops_and_int8_rows(fp32, tmp_path):
    i8, e8 = tmp_path / "q.onnx", tmp_path / "e8.onnx"
    quantize_int8(fp32, i8)
    info = quantize_embed8(i8, e8)
    m = onnx.load(str(e8))
    weights = {t.name: t for t in m.graph.initializer}
    assert info["embeddings"] == 1 and "GatherBlockQuantized" not in {n.op_type for n in m.graph.node}
    q = weights[info["table"] + "_q8"]
    s = weights[info["table"] + "_scale"]
    assert q.data_type == onnx.TensorProto.INT8 and list(s.dims) == [q.dims[0], 1]
    assert info["table"] not in weights
    onnx.checker.check_model(m)


def test_embed8_matches_int8_closely(items, fp32, tmp_path):
    i8, e8 = tmp_path / "q.onnx", tmp_path / "e8.onnx"
    quantize_int8(fp32, i8)
    quantize_embed8(i8, e8)
    q, e = Session(i8), Session(e8)
    tok = TextEncoder()
    for b in (collate([render_item(it, tok)]) for it in items):
        assert np.abs(q.logits(b) - e.logits(b)).max() < 0.05


def test_session_is_single_threaded(fp32):
    s = Session(fp32)
    assert s.options.intra_op_num_threads == 1 and s.options.inter_op_num_threads == 1


def test_runtime_session_disables_arena_and_memory_patterns(fp32, monkeypatch):
    # 0.5 microbenchmark: ORT's memory-pattern planner over-reserves on dynamic shapes (peak 367-381 MB vs 341-343 MB
    # at 1,536 tokens x 64 options); the library default runs with both the arena and memory patterns off (the
    # server sets MAYAZ_ORT_ALLOCATOR=p1 since 2026-10-31; importing it in an earlier test sets the variable)
    from mayaz.runtime import Session
    monkeypatch.delenv("MAYAZ_ORT_ALLOCATOR", raising=False)
    s = Session(fp32)
    assert s.options.enable_cpu_mem_arena is False and s.options.enable_mem_pattern is False


def test_p1_allocator_policy_gives_identical_logits(fp32, items, monkeypatch):
    # 32M roadmap 0.4 policy P1: arena on, kSameAsRequested, shrink every run, initializers outside the arena;
    # chosen per process by MAYAZ_ORT_ALLOCATOR so the replay can A/B it against the deployed policy
    tok = TextEncoder()
    batch = collate([render_item(items[0], tok)], tok.pad_id)
    ref = Session(fp32).logits(batch)
    monkeypatch.setenv("MAYAZ_ORT_ALLOCATOR", "p1")
    s = Session(fp32)
    assert s.allocator == "p1" and s.options.enable_cpu_mem_arena is True
    assert s.options.get_session_config_entry("session.use_env_allocators") == "1"
    assert s.options.get_session_config_entry("session.use_device_allocator_for_initializers") == "1"
    assert s.run_options.get_run_config_entry("memory.enable_memory_arena_shrinkage") == "cpu:0"
    for _ in range(2):  # the arena is shrunk after each run; results must not change
        assert np.array_equal(s.logits(batch), ref)
    monkeypatch.setenv("MAYAZ_ORT_ALLOCATOR", "bogus")
    with pytest.raises(ValueError, match="MAYAZ_ORT_ALLOCATOR"):
        Session(fp32)
