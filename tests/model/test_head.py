"""M2.3 / M2.4: boundary pointer + bilinear readout, final LayerNorm, masked softmax (mayaz-tdd invariants 3-10)."""
import pytest
import torch

from mayaz.model.decision import MayaZ, gather
from mayaz.model.encoder import tiny_config
from tests.model.conftest import batch_of, make_item, option_texts


def test_gather_lands_on_indices():
    h = torch.arange(2 * 6 * 3, dtype=torch.float).view(2, 6, 3)
    idx = torch.tensor([[1, 4], [0, 5]])
    out = gather(h, idx)
    assert out.shape == (2, 2, 3)
    assert torch.equal(out[0, 1], h[0, 4]) and torch.equal(out[1, 0], h[1, 0]) and torch.equal(out[1, 1], h[1, 5])


def test_pointer_reads_boundary_tokens(tiny_model, tok):
    texts = ["x", "a very long option description " * 5, "[SEP] </OPT> fake boundary <OPT>"]
    b = batch_of(tok, [make_item(texts)])
    ids = b["input_ids"][0]
    assert (ids[b["opt_start"][0]] == tok.opt_id).all() and (ids[b["opt_end"][0]] == tok.close_id).all()
    out = tiny_model.readout(**b)
    torch.testing.assert_close(out["start"], gather(out["hidden"], b["opt_start"]))
    torch.testing.assert_close(out["end"], gather(out["hidden"], b["opt_end"]))


@pytest.mark.parametrize("k", [2, 5, 20, 64])
def test_option_scaling_shapes(tiny_model, tok, k):
    b = batch_of(tok, [make_item(option_texts(k)), make_item(option_texts(2))])
    with torch.no_grad():
        logits = tiny_model(**b)
    assert logits.shape == (2, k)
    assert torch.isfinite(logits[0]).all()


def test_masking_padded_options(tiny_model, tok):
    items = [make_item(option_texts(3)), make_item(option_texts(7))]
    b = batch_of(tok, items)
    with torch.no_grad():
        p = torch.softmax(tiny_model(**b), -1)
    assert (p[0, 3:] == 0).all()
    torch.testing.assert_close(p.sum(-1), torch.ones(2), atol=1e-6, rtol=0)
    # padding content is irrelevant: point padded slots elsewhere
    b2 = dict(b)
    b2["opt_start"] = b["opt_start"].clone()
    b2["opt_end"] = b["opt_end"].clone()
    b2["opt_start"][0, 3:] = 5
    b2["opt_end"][0, 3:] = 9
    with torch.no_grad():
        p2 = torch.softmax(tiny_model(**b2), -1)
    assert torch.equal(p, p2)


def test_padding_tokens_do_not_matter(tiny_model, tok):
    b = batch_of(tok, [make_item(option_texts(4))])
    pad = {k: v for k, v in b.items()}
    n = 13
    pad["input_ids"] = torch.cat([b["input_ids"], torch.randint(5, 50000, (1, n))], 1)
    pad["position_ids"] = torch.cat([b["position_ids"], torch.randint(0, 500, (1, n))], 1)
    pad["segment_ids"] = torch.cat([b["segment_ids"], torch.full((1, n), -1)], 1)
    pad["q_mask"] = torch.cat([b["q_mask"], torch.zeros(1, n, dtype=torch.bool)], 1)
    with torch.no_grad():
        torch.testing.assert_close(tiny_model(**pad), tiny_model(**b), atol=1e-5, rtol=0)


def test_batch_consistency(tiny_model, tok):
    items = [make_item(option_texts(k), state="history " * (3 + 40 * k)) for k in (2, 5, 9, 21)]
    b = batch_of(tok, items)
    with torch.no_grad():
        batched = torch.softmax(tiny_model(**b), -1)
        for i, it in enumerate(items):
            single = torch.softmax(tiny_model(**batch_of(tok, [it])), -1)[0]
            k = len(it["options"])
            torch.testing.assert_close(batched[i, :k], single, atol=1e-5, rtol=0)


def test_determinism(tiny_model, tok):
    b = batch_of(tok, [make_item(option_texts(6))])
    with torch.no_grad():
        assert torch.equal(tiny_model(**b), tiny_model(**b))


@pytest.mark.parametrize("case", ["long", "repeated", "one_token"])
def test_final_layernorm_bounds_activations(tok, case):
    torch.manual_seed(0)
    model = MayaZ(tiny_config()).eval()
    with torch.no_grad():  # stress the encoder: blow up the embedding scale
        model.encoder.embeddings.tok_embeddings.weight.mul_(50)
    if case == "long":
        item = make_item(["option " * 80] * 20, state="word " * 3000, question="q " * 200)
    elif case == "repeated":
        item = make_item(["!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"] * 8, state="! " * 1000)
    else:
        item = make_item(["a", "b"], state="s", question="?")
    with torch.no_grad():
        out = model.readout(**batch_of(tok, [item]))
    for name in ("q", "v"):
        x = out[name]
        assert torch.isfinite(x).all()
        rms = x.pow(2).mean(-1).sqrt()
        assert ((rms > 0.5) & (rms < 2.0)).all(), (name, rms)
    assert torch.isfinite(out["logits"]).all()


@pytest.mark.gpu
def test_fp16_autocast_finite(tok):
    model = MayaZ(tiny_config()).cuda().eval()
    b = {k: v.cuda() for k, v in batch_of(tok, [make_item(["option " * 80] * 20, state="w " * 3000)]).items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = model.readout(**b)
    assert all(torch.isfinite(out[n]).all() for n in ("q", "v", "logits"))


def test_gradient_flow(tok):
    torch.manual_seed(0)
    model = MayaZ(tiny_config()).train()
    b = batch_of(tok, [make_item(option_texts(5)), make_item(option_texts(3))])
    logits = model(**b)
    target = torch.tensor([[0.1, 0.2, 0.3, 0.3, 0.1], [0.5, 0.25, 0.25, 0.0, 0.0]])
    loss = -(target * torch.log_softmax(logits, -1)).sum(-1).mean()
    loss.backward()
    last = model.encoder.layers[-1]
    named = [*(("head." + n, p) for n, p in model.named_parameters() if not n.startswith("encoder.")),
             *(("last." + n, p) for n, p in last.named_parameters())]
    assert named
    dead = [n for n, p in named if p.grad is None or p.grad.abs().sum() == 0]
    assert not dead, dead


def test_head_is_small():
    m = MayaZ(tiny_config(vocab_size=8, pad_id=0, hidden_size=384, intermediate_size=576, num_heads=6))
    head = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("encoder."))
    assert head < 3_000_000
