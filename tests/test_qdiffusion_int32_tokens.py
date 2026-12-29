"""Regression tests for int32 token IDs in QDiffusion decoding and resampling."""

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


def test_generate_supports_int32_token_ids():
    """generate() with int32 input_tokens must not fail in masked_scatter_."""
    torch.manual_seed(0)
    spec = SequenceTokenSpec(mask_id=0, pad_id=9, bos_id=8, eos_id=7)
    cfg = QDiffusionConfig(
        num_candidates=1,
        num_diffusion_timesteps=4,
        disable_resample=False,
    )
    model = QDiffusion(_TinyProposal(), _TinyEnergy(), spec, cfg)
    input_tokens = torch.tensor([[8, 1, 2, 3, 7]], dtype=torch.int32)

    out = model.generate(input_tokens, max_steps=2)
    assert out.dtype == torch.int32
    assert out.shape == input_tokens.shape
