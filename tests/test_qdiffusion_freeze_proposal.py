"""Regression tests for keeping frozen proposal_model in eval mode."""

import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _DropoutProposal(nn.Module):
    def __init__(self, vocab_size: int = 10, dim: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, noisy_tokens: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        return self.head(self.drop(self.emb(noisy_tokens)))


class _DummyEnergy(nn.Module):
    def score_conditioned(self, **kwargs) -> torch.Tensor:
        return torch.zeros(kwargs["candidate_tokens"].size(0), 1)


def _build_model(freeze_proposal: bool) -> QDiffusion:
    spec = SequenceTokenSpec(mask_id=0, pad_id=9, bos_id=8, eos_id=7)
    return QDiffusion(
        _DropoutProposal(),
        _DummyEnergy(),
        spec,
        QDiffusionConfig(),
        freeze_proposal=freeze_proposal,
    )


def test_freeze_proposal_survives_train_eval_toggles():
    """Calling train() on QDiffusion must not unfreeze proposal_model mode."""
    model = _build_model(freeze_proposal=True)
    assert not model.proposal_model.training

    model.train()
    assert model.training
    assert not model.proposal_model.training
    assert all(not p.requires_grad for p in model.proposal_model.parameters())

    tokens = torch.tensor([[1, 2, 3, 4]])
    out1 = model(tokens)
    out2 = model(tokens)
    assert torch.equal(out1, out2)

    model.eval()
    assert not model.proposal_model.training
    model.train(True)
    assert not model.proposal_model.training


def test_unfrozen_proposal_follows_train_mode():
    """When freeze_proposal=False, proposal_model follows train()/eval() normally."""
    model = _build_model(freeze_proposal=False)
    model.eval()
    assert not model.proposal_model.training
    model.train()
    assert model.proposal_model.training
