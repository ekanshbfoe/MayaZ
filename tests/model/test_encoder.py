"""M2.2: our ModernBERT-compatible encoder (explicit position ids + masks) and the backbone loader."""
import json

import pytest
import torch

from mayaz.model.encoder import Encoder, EncoderConfig, attention_masks, load_encoder, tiny_config


def hf_reference(cfg: EncoderConfig):
    transformers = pytest.importorskip("transformers")
    hc = transformers.ModernBertConfig(
        vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_layers, num_attention_heads=cfg.num_heads,
        global_attn_every_n_layers=cfg.global_every, local_attention=cfg.local_window,
        global_rope_theta=cfg.global_theta, local_rope_theta=cfg.local_theta, norm_eps=cfg.norm_eps,
        norm_bias=False, attention_bias=False, mlp_bias=False, pad_token_id=cfg.pad_id,
        hidden_activation="gelu", attn_implementation="eager")
    return transformers.ModernBertModel(hc).eval()


def test_config_from_hf_dict():
    d = {"vocab_size": 50368, "hidden_size": 384, "intermediate_size": 576, "num_hidden_layers": 10,
         "num_attention_heads": 6, "global_attn_every_n_layers": 3, "local_attention": 128,
         "global_rope_theta": 160000.0, "local_rope_theta": 160000.0, "norm_eps": 1e-5, "pad_token_id": 50283,
         "norm_bias": False, "attention_bias": False, "mlp_bias": False, "hidden_activation": "gelu"}
    cfg = EncoderConfig.from_hf(d)
    assert (cfg.hidden_size, cfg.num_layers, cfg.num_heads, cfg.local_window) == (384, 10, 6, 128)
    assert [cfg.is_global(i) for i in range(10)] == [i % 3 == 0 for i in range(10)]
    with pytest.raises(ValueError):
        EncoderConfig.from_hf({**d, "norm_bias": True})  # unsupported variants fail loudly


def test_hidden_size_from_config():
    enc = Encoder(tiny_config(hidden_size=96, num_heads=4))
    out = enc(torch.tensor([[1, 2, 3]]), torch.tensor([[0, 1, 2]]), *attention_masks(
        torch.zeros(1, 3, dtype=torch.long), torch.tensor([[0, 1, 2]]), 64))
    assert out.shape == (1, 3, 96)


@pytest.mark.parametrize("seq_len", [17, 300])
def test_parity_with_transformers_on_sequential_input(seq_len):
    cfg = tiny_config()
    ref = hf_reference(cfg)
    enc = Encoder(cfg).eval()
    missing, unexpected = enc.load_state_dict(ref.state_dict(), strict=False)
    assert not missing and all("rotary" in k for k in unexpected)
    ids = torch.randint(5, 50000, (2, seq_len))
    pos = torch.arange(seq_len).expand(2, -1)
    seg = torch.zeros(2, seq_len, dtype=torch.long)
    with torch.no_grad():
        want = ref(input_ids=ids).last_hidden_state
        got = enc(ids, pos, *attention_masks(seg, pos, cfg.local_window // 2))
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_masks_isolate_options_and_follow_positions():
    # [CLS s s SEP q SEP] [OPT a /OPT] [OPT b b /OPT] [pad]
    seg = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, -1]])
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 8, 9, 0]])
    g, loc = attention_masks(seg, pos, half_window=2)
    g, loc = g[0, 0], loc[0, 0]
    assert g[0].tolist() == [True] * 13 + [False]  # shared tokens see every real token
    assert g[7, 10].item() is False and g[10, 7].item() is False  # options never see each other
    assert g[7, 0].item() is True and g[7, 8].item() is True
    assert g[13].tolist() == [False] * 13 + [True]  # padding only sees itself (no all-masked rows)
    assert g[:13, 13].sum().item() == 0
    # local window is measured in position ids: option a's first content token (pos 7) sees shared pos 5,6 ...
    assert loc[7, 5].item() is True and loc[7, 4].item() is False
    # ... exactly like option b's first content token (pos 7), although it sits 3 slots further right
    assert loc[10, 5].item() is True and loc[10, 4].item() is False


def test_dropout_free_eval_is_deterministic():
    torch.manual_seed(0)
    enc = Encoder(tiny_config()).eval()
    ids, pos = torch.randint(5, 50000, (1, 40)), torch.arange(40)[None]
    masks = attention_masks(torch.zeros(1, 40, dtype=torch.long), pos, 64)
    with torch.no_grad():
        assert torch.equal(enc(ids, pos, *masks), enc(ids, pos, *masks))


def test_load_encoder_strips_mlm_prefix_and_ignores_head(tmp_path):
    cfg = tiny_config()
    ref = hf_reference(cfg)
    sd = {f"model.{k}": v for k, v in ref.state_dict().items()}
    sd["head.dense.weight"] = torch.zeros(1)
    sd["decoder.bias"] = torch.zeros(1)
    torch.save(sd, tmp_path / "pytorch_model.bin")
    (tmp_path / "config.json").write_text(json.dumps({
        "vocab_size": cfg.vocab_size, "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_layers, "num_attention_heads": cfg.num_heads, "global_attn_every_n_layers": 3,
        "local_attention": 128, "global_rope_theta": 160000.0, "local_rope_theta": 160000.0, "norm_eps": 1e-5,
        "pad_token_id": cfg.pad_id, "norm_bias": False, "attention_bias": False, "mlp_bias": False,
        "hidden_activation": "gelu"}))
    enc = load_encoder(tmp_path)
    torch.testing.assert_close(enc.embeddings.tok_embeddings.weight, ref.embeddings.tok_embeddings.weight)
