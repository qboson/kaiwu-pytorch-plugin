"""Regression tests for triggering PyTorch forward hooks in QDiffusion.forward."""

import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _DummyProposal(nn.Module):
    def forward(self, noisy_tokens: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        return noisy_tokens.float()


class _DummyEnergy(nn.Module):
    def score_conditioned(self, **kwargs) -> torch.Tensor:
        return torch.zeros(kwargs["candidate_tokens"].size(0), 1)


def test_qdiffusion_forward_triggers_proposal_forward_hooks():
    """Calling QDiffusion(tokens) must invoke proposal_model's forward hooks."""
    proposal = _DummyProposal()
    called = []
    proposal.register_forward_hook(lambda mod, inp, out: called.append(True))

    spec = SequenceTokenSpec(mask_id=0, pad_id=9, bos_id=8, eos_id=7)
    model = QDiffusion(proposal, _DummyEnergy(), spec, QDiffusionConfig())
    model(torch.tensor([[1, 2, 3]]))

    assert len(called) == 1
