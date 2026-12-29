"""Regression tests for trainable proposal_model in QDiffusion.objective."""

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


def _build_model(freeze_proposal: bool) -> QDiffusion:
    spec = SequenceTokenSpec(mask_id=0, pad_id=9, bos_id=8, eos_id=7)
    cfg = QDiffusionConfig(num_candidates=1, num_diffusion_timesteps=4)
    return QDiffusion(
        _TinyProposal(),
        _TinyEnergy(),
        spec,
        cfg,
        freeze_proposal=freeze_proposal,
    )


def test_objective_preserves_proposal_grad_when_unfrozen():
    """With freeze_proposal=False, objective()['logits'] must allow backprop."""
    torch.manual_seed(0)
    model = _build_model(freeze_proposal=False)
    target = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])

    out = model.objective({"targets": target})
    logits = out["logits"]
    assert logits.requires_grad
    assert logits.grad_fn is not None

    logits.sum().backward()
    assert model.proposal_model.head.weight.grad is not None
    assert torch.isfinite(model.proposal_model.head.weight.grad).all()


def test_objective_detaches_proposal_when_frozen():
    """With freeze_proposal=True, objective()['logits'] stays detached."""
    torch.manual_seed(0)
    model = _build_model(freeze_proposal=True)
    target = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])

    out = model.objective({"targets": target})
    assert not out["logits"].requires_grad
