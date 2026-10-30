"""32M roadmap Phase 0.1: the chunked-attention export path equals the dense-mask path exactly, keeps permutation
equivariance past the local window, runs through ONNX Runtime with a dynamic length, and puts no [L, L] tensor in the
graph."""
import numpy as np
import onnx
import pytest
import torch

from mayaz.export.onnx import export_onnx
from mayaz.runtime import INPUT_NAMES, Session
from tests.model.conftest import batch_of, make_item, option_texts

LONG_STATE = "The ledger lists a pending card payment, a reversed transfer and two fee lines. " * 25  # ~450 tokens


def logits(model, tok, item, chunk):
    model.attn_chunk = chunk
    try:
        with torch.no_grad():
            return model(**batch_of(tok, [item]))[0]
    finally:
        model.attn_chunk = None


@pytest.mark.parametrize("k", [2, 5, 20, 64])
@pytest.mark.parametrize("state", ["short", "long"])
@pytest.mark.parametrize("chunk", [(8, 64), (128, 1536), (64, 256)])  # l_max below, at and above the row length
def test_chunked_equals_dense(tiny_model, tok, k, state, chunk):
    item = make_item(option_texts(k), state=LONG_STATE if state == "long" else "Card charged twice.")
    torch.testing.assert_close(logits(tiny_model, tok, item, chunk), logits(tiny_model, tok, item, None),
                               atol=1e-5, rtol=0)


def test_chunked_keeps_permutation_equivariance(tiny_model, tok):
    item = make_item(option_texts(20), state=LONG_STATE)
    base = torch.softmax(logits(tiny_model, tok, item, (32, 512)), -1)
    perm = np.random.default_rng(1).permutation(20).tolist()
    p2 = torch.softmax(logits(tiny_model, tok, {**item, "options": [item["options"][i] for i in perm]}, (32, 512)), -1)
    torch.testing.assert_close(p2, base[perm], atol=1e-5, rtol=0)


def test_chunked_refuses_training(tiny_model, tok):
    tiny_model.train()
    tiny_model.attn_chunk = (8, 64)
    with pytest.raises(RuntimeError):
        tiny_model(**batch_of(tok, [make_item(option_texts(3))]))


def test_chunked_onnx_dynamic_length_and_no_square_tensors(tiny_model, tok, tmp_path):
    path = tmp_path / "chunked.onnx"
    export_onnx(tiny_model, path, make_item(option_texts(4)), chunk=(64, 512))
    assert tiny_model.attn_chunk is None
    sess = Session(path, threads=1)
    for k, state in ((3, "Card charged twice."), (20, LONG_STATE), (64, LONG_STATE)):
        item = make_item(option_texts(k), state=state)
        b = batch_of(tok, [item])
        got = sess.logits({n: b[n].numpy() for n in INPUT_NAMES})[0]
        np.testing.assert_allclose(got, logits(tiny_model, tok, item, None).numpy(), atol=1e-4)
    assert square_tensors(path) == []
    dense = tmp_path / "dense.onnx"  # negative control: the dense graph does carry [.., seq, seq] tensors
    export_onnx(tiny_model, dense, make_item(option_texts(4)))
    assert square_tensors(dense)


def square_tensors(path) -> list[str]:
    m = onnx.shape_inference.infer_shapes(onnx.load(str(path)))
    shapes = {vi.name: [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in m.graph.value_info}
    assert any("seq" in d for d in shapes.values()), "shape inference produced no symbolic seq dims"
    return [n for n, d in shapes.items() if d.count("seq") >= 2]
