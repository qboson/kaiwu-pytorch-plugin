"""DPLM reports unsupported attention output before entering the ESM encoder."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from transformers import EsmConfig
from transformers.models.esm.modeling_esm import EsmSelfAttention


@pytest.fixture(scope="module")
def esm_patch():
    """Load the example directly without mutating sys.path."""
    path = (Path(__file__).resolve().parents[1] / "example" / "qdiffusion" /
            "dplm" / "models" / "esm_patch.py")
    spec = importlib.util.spec_from_file_location("dplm_attention_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config():
    return EsmConfig(
        vocab_size=12,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        position_embedding_type="absolute",
        pad_token_id=0,
        mask_token_id=1,
    )


def test_attention_rejects_probability_request(esm_patch):
    attention = esm_patch._ModifiedEsmSelfAttention(_config()).eval()
    with pytest.raises(NotImplementedError, match="output_attentions.*not supported"):
        attention(torch.randn(1, 4, 16), output_attentions=True)


@pytest.mark.parametrize("in_config", [False, True])
def test_model_rejects_requested_attentions(esm_patch, in_config):
    config = _config()
    config.output_attentions = in_config
    model = esm_patch._ModifiedEsmModel(config, add_pooling_layer=False).eval()
    kwargs = {} if in_config else {"output_attentions": True}
    with pytest.raises(NotImplementedError, match="output_attentions.*not supported"):
        model(input_ids=torch.tensor([[2, 3, 4, 0]]), **kwargs)


def test_dplm_wrapper_does_not_ignore_explicit_request(esm_patch, monkeypatch):
    tokenizer = SimpleNamespace(
        mask_token_id=1, pad_token_id=0, cls_token_id=2, eos_token_id=3,
        _token_to_id={"X": 4},
    )
    monkeypatch.setattr(esm_patch.AutoTokenizer, "from_pretrained",
                        lambda *_args, **_kwargs: tokenizer)
    model = esm_patch._EsmForDPLM(_config()).eval()
    with pytest.raises(NotImplementedError, match="output_attentions.*not supported"):
        model(input_ids=torch.tensor([[2, 4, 0]]), output_attentions=True)


def test_dplm_wrapper_can_disable_configured_attentions(esm_patch, monkeypatch):
    tokenizer = SimpleNamespace(
        mask_token_id=1, pad_token_id=0, cls_token_id=2, eos_token_id=3,
        _token_to_id={"X": 4},
    )
    monkeypatch.setattr(esm_patch.AutoTokenizer, "from_pretrained",
                        lambda *_args, **_kwargs: tokenizer)
    config = _config()
    config.output_attentions = True
    model = esm_patch._EsmForDPLM(config).eval()
    result = model(input_ids=torch.tensor([[2, 4, 0]]), output_attentions=False)
    assert result["logits"].shape == (1, 3, config.vocab_size)


def test_default_attention_matches_stock_esm(esm_patch):
    config = _config()
    torch.manual_seed(12)
    stock = EsmSelfAttention(config).eval()
    attention = esm_patch._ModifiedEsmSelfAttention(config).eval()
    attention.load_state_dict(stock.state_dict())
    hidden = torch.randn(2, 4, config.hidden_size)
    mask = torch.tensor([[[[0.0, 0.0, 0.0, -10000.0]]]])
    torch.testing.assert_close(attention(hidden, attention_mask=mask)[0],
                               stock(hidden, attention_mask=mask)[0],
                               rtol=1e-5, atol=1e-6)
