"""Regression tests for step bounds in QDiffusion._reparam_decoding."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _TinyProposal(nn.Module):
    def __init__(self, vocab_size: int = 10, dim: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, noisy_tokens: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        return self.head(self.emb(noisy_tokens))


class _TinyEnergy(nn.Module):
    def score_conditioned(self, **kwargs) -> torch.Tensor:
        return torch.zeros(kwargs["candidate_tokens"].size(0), 1)


def _build_model() -> QDiffusion:
    spec = SequenceTokenSpec(mask_id=0, pad_id=9, bos_id=8, eos_id=7)
    cfg = QDiffusionConfig(num_candidates=1, num_diffusion_timesteps=4)
    return QDiffusion(_TinyProposal(), _TinyEnergy(), spec, cfg)


def test_step_beyond_max_steps_does_not_raise_index_error():
    """Calling step() past max_steps must clamp rate instead of negative topk index."""
    torch.manual_seed(0)
    model = _build_model()
    state = model.initialize_state(torch.tensor([[8, 1, 2, 3, 7]]), max_steps=1)
    state = model.step(state)
    state = model.step(state)
    assert state["output_tokens"].shape == (1, 5)


def test_step_rejects_non_positive_max_steps():
    """max_steps <= 0 must raise a clear ValueError rather than ZeroDivisionError."""
    model = _build_model()
    state = model.initialize_state(torch.tensor([[8, 1, 2, 3, 7]]), max_steps=0)
    with pytest.raises(ValueError, match="max_step must be positive"):
        model.step(state)
