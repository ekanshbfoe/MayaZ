"""M2.6 (slow): real ettin-encoder-32m weights. Needs `python scripts/fetch_backbone.py` first."""
from pathlib import Path

import numpy as np
import pytest
import torch

from mayaz.model.decision import MayaZ
from mayaz.model.encoder import attention_masks, load_encoder
from tests.conftest import load_jsonl
from tests.model.conftest import batch_of, make_item, option_texts

pytestmark = pytest.mark.slow
CKPT = Path(__file__).resolve().parents[2] / "data" / "raw" / "ettin-encoder-32m"
LONG_STATE = "The ledger lists a pending card payment, a reversed transfer and two fee lines. " * 25


@pytest.fixture(scope="module")
def real_model():
    assert (CKPT / "config.json").exists(), "run: python scripts/fetch_backbone.py"
    enc = load_encoder(CKPT)
    torch.manual_seed(0)
    return MayaZ(enc.cfg, encoder=enc).eval()


def test_encoder_parity_with_transformers(real_model):
    transformers = pytest.importorskip("transformers")
    ref = transformers.AutoModel.from_pretrained(CKPT, attn_implementation="eager").eval()
    ids = torch.randint(5, 50000, (2, 400))
    pos = torch.arange(400).expand(2, -1)
    with torch.no_grad():
        got = real_model.encoder(ids, pos, *attention_masks(torch.zeros_like(ids), pos, 64))
        want = ref(input_ids=ids).last_hidden_state
    # activations reach ~50 in outlier channels: compare relative to scale
    assert (got - want).abs().max() / want.abs().max() < 1e-4


def test_size_and_parameter_count(real_model):
    enc = sum(p.numel() for p in real_model.encoder.parameters())
    emb = real_model.encoder.embeddings.tok_embeddings.weight.numel()
    head = sum(p.numel() for n, p in real_model.named_parameters() if not n.startswith("encoder."))
    total = enc + head
    fp32_mb = total * 4 / 1e6
    int8_mb = (emb * 4 + (total - emb)) / 1e6  # embeddings stay fp32, every MatMul weight int8
    print(f"\nparams: encoder {enc:,} (embeddings {emb:,}), head {head:,}, total {total:,}; "
          f"fp32 {fp32_mb:.1f} MB, weight-only INT8 est. {int8_mb:.1f} MB")
    assert real_model.enc_cfg.hidden_size == 384 and real_model.enc_cfg.num_layers == 10
    assert fp32_mb < 150 and int8_mb < 150


@pytest.mark.parametrize("k", [2, 5, 20, 40])
def test_equivariance_real_weights_long_rows(real_model, tok, k):
    item = make_item(option_texts(k), state=LONG_STATE)
    with torch.no_grad():
        base = torch.softmax(real_model(**batch_of(tok, [item])), -1)[0]
        rng = np.random.default_rng(k)
        for _ in range(3):
            perm = rng.permutation(k).tolist()
            out = torch.softmax(real_model(**batch_of(tok, [{**item, "options": [item["options"][i] for i in perm]}])),
                                -1)[0]
            torch.testing.assert_close(out, base[perm], atol=1e-5, rtol=0)


def test_equivariance_real_weights_fixtures(real_model, tok, fixtures_dir):
    items = load_jsonl(fixtures_dir / "items.jsonl")
    with torch.no_grad():
        base = torch.softmax(real_model(**batch_of(tok, items)), -1)
        rev = [{**it, "options": it["options"][::-1]} for it in items]
        out = torch.softmax(real_model(**batch_of(tok, rev)), -1)
    for i, it in enumerate(items):
        k = len(it["options"])
        torch.testing.assert_close(out[i, :k], base[i, :k].flip(0), atol=1e-5, rtol=0)


def test_control_sequential_positions_real_weights(real_model, tok):
    """With real weights, ordinary positions produce a large order effect; the parallel layout removes it."""
    item = make_item(option_texts(5), state=LONG_STATE)
    rev = {**item, "options": item["options"][::-1]}

    def run(it, sequential):
        b = batch_of(tok, [it])
        if sequential:
            b["position_ids"] = torch.arange(b["input_ids"].shape[1])[None].clone()
        with torch.no_grad():
            return torch.softmax(real_model(**b), -1)[0]

    seq_gap = (run(rev, True) - run(item, True).flip(0)).abs().max().item()
    par_gap = (run(rev, False) - run(item, False).flip(0)).abs().max().item()
    print(f"\nreversal gap: sequential positions {seq_gap:.2e}, parallel layout {par_gap:.2e}")
    assert seq_gap > 100 * max(par_gap, 1e-7)
