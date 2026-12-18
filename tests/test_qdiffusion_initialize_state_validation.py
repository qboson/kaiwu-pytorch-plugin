"""Validation tests for ``QDiffusion.initialize_state`` and ``generate`` inputs."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)

TOKENS = torch.tensor([[1, 5, 6, 2, 0], [1, 6, 5, 2, 0]], dtype=torch.long)


class _DummyTokenizer:
    """Minimal tokenizer stub that never needs to be called here."""

    def tokenize(self, text):
        """Split a whitespace-separated string into token ids."""
        return [int(part) for part in text.split()]

    def batch_decode(self, tokens, skip_special_tokens=True):
        """Decode rows into space-separated strings."""
        del skip_special_tokens
        return [" ".join(str(int(token)) for token in row) for row in tokens]


class _DummyProposalModel(nn.Module):
    """Tiny proposal model returning logits over a small vocabulary."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def hidden_states(self, input_ids):
        """Return the shared embedding activations for each position."""
        return torch.tanh(self.embedding(input_ids))

    def forward(self, input_ids, **kwargs):
        """Return one logit vector per position."""
        del kwargs
        return self.lm_head(self.hidden_states(input_ids))


class _DummyEnergyModel(EnergyModel):
    """Tiny energy model stub; never called by initialize_state."""

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        """Return a deterministic score for each candidate."""
        del attention_mask
        return (
            candidate_tokens.to(torch.float32).sum(dim=1, keepdim=True)
            - noisy_tokens.to(torch.float32).sum(dim=1, keepdim=True)
        )


def _build_model() -> QDiffusion:
    """Construct a small QDiffusion without any pretrained backbone."""
    return QDiffusion(
        proposal_model=_DummyProposalModel(vocab_size=8, hidden_size=12),
        energy_model=_DummyEnergyModel(),
        token_spec=SequenceTokenSpec(
            pad_id=0,
            bos_id=1,
            eos_id=2,
            mask_id=3,
            x_id=4,
            tokenizer=_DummyTokenizer(),
        ),
        config=QDiffusionConfig(
            num_diffusion_timesteps=8,
            num_candidates=2,
            proposal_temperature=0.0,
            disable_resample=True,
        ),
        freeze_proposal=True,
    )


@pytest.mark.parametrize("max_steps", [0, 1, 5, np.int64(3)])
def test_valid_inputs_return_state(max_steps):
    """A 2-D token tensor and non-negative integer budget build a state."""
    model = _build_model()
    state = model.initialize_state(TOKENS, max_steps=max_steps)
    assert state["output_tokens"].shape == TOKENS.shape
    assert state["max_steps"] == max_steps
    assert state["step"] == 0


def test_generate_allows_zero_steps():
    """max_steps=0 is valid and performs no decoding iteration."""
    output = _build_model().generate(TOKENS, max_steps=0)
    assert output.shape == TOKENS.shape


@pytest.mark.parametrize(
    "tokens",
    [torch.tensor([1, 5, 6]), torch.tensor(5), TOKENS.unsqueeze(0)],
)
def test_non_2d_tokens_raise_value_error(tokens):
    """0-D, 1-D and 3-D token tensors are rejected with a clear ValueError."""
    with pytest.raises(ValueError, match="2-D"):
        _build_model().initialize_state(tokens)


def test_non_tensor_tokens_raise_type_error():
    """A plain list is not a token tensor."""
    with pytest.raises(TypeError, match="input_tokens"):
        _build_model().initialize_state([[1, 5, 6]])


@pytest.mark.parametrize("max_steps", [-1, -500])
def test_negative_max_steps_raise_value_error(max_steps):
    """A negative budget can no longer turn generate into a silent no-op."""
    model = _build_model()
    with pytest.raises(ValueError, match="max_steps"):
        model.initialize_state(TOKENS, max_steps=max_steps)
    with pytest.raises(ValueError, match="max_steps"):
        model.generate(TOKENS, max_steps=max_steps)


@pytest.mark.parametrize("max_steps", [1.5, 2.0, True, False, "3", None])
def test_non_integer_max_steps_raise_type_error(max_steps):
    """Floats, bools, strings and None are rejected as step budgets."""
    with pytest.raises(TypeError, match="max_steps"):
        _build_model().initialize_state(TOKENS, max_steps=max_steps)


def test_generate_rejects_non_2d_tokens():
    """generate inherits the token-rank check from initialize_state."""
    with pytest.raises(ValueError, match="2-D"):
        _build_model().generate(torch.tensor([1, 5, 6, 2]), max_steps=1)
