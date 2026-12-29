# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for proposal gradient flow in QDiffusion.objective()."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _TinyProposalModel(nn.Module):
    """Minimal trainable token-logit backbone for offline gradient tests."""

    def __init__(self, vocab_size: int = 8, hidden_size: int = 12) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        return self.proj(torch.tanh(self.embedding(input_ids)))


class _TrainableEnergyModel(EnergyModel):
    """Minimal trainable energy scorer with differentiable scalar output."""

    def __init__(self, vocab_size: int = 8, hidden_size: int = 6) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, 1)

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.to(torch.float32).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        cand_repr = (self.embedding(candidate_tokens) * mask).sum(dim=1) / denom
        noisy_repr = (self.embedding(noisy_tokens) * mask).sum(dim=1) / denom
        return self.head(cand_repr - noisy_repr)


def _build_qdiffusion(
    *,
    freeze_proposal: bool,
    use_coupled_sampling: bool = False,
) -> QDiffusion:
    token_spec = SequenceTokenSpec(
        pad_id=0,
        bos_id=1,
        eos_id=2,
        mask_id=3,
        x_id=4,
    )
    config = QDiffusionConfig(
        num_diffusion_timesteps=8,
        use_coupled_sampling=use_coupled_sampling,
        num_candidates=2,
        proposal_temperature=0.0,
        disable_resample=True,
    )
    return QDiffusion(
        proposal_model=_TinyProposalModel(),
        energy_model=_TrainableEnergyModel(),
        token_spec=token_spec,
        config=config,
        freeze_proposal=freeze_proposal,
    )


def _sample_targets() -> torch.Tensor:
    return torch.tensor(
        [
            [1, 5, 6, 7, 2, 0],
            [1, 7, 5, 6, 2, 0],
        ],
        dtype=torch.long,
    )


def test_objective_preserves_proposal_gradients_when_unfrozen() -> None:
    """When freeze_proposal=False, objective() logits must stay differentiable."""
    torch.manual_seed(0)
    model = _build_qdiffusion(freeze_proposal=False)
    assert model.freeze_proposal is False
    assert all(param.requires_grad for param in model.proposal_model.parameters())

    outputs = model.objective({"targets": _sample_targets()})
    logits = outputs["logits"]
    assert logits.requires_grad is True
    assert logits.grad_fn is not None

    ce_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        outputs["targets"].reshape(-1),
    )
    total_loss = ce_loss + outputs["energy_objective"].mean()
    total_loss.backward()

    proposal_grads = [param.grad for param in model.proposal_model.parameters()]
    energy_grads = [param.grad for param in model.energy_model.parameters()]
    assert all(grad is not None and torch.isfinite(grad).all() for grad in proposal_grads)
    assert any(grad.abs().sum().item() > 0.0 for grad in proposal_grads if grad is not None)
    assert all(grad is not None and torch.isfinite(grad).all() for grad in energy_grads)
    assert any(grad.abs().sum().item() > 0.0 for grad in energy_grads if grad is not None)


def test_objective_keeps_proposal_detached_when_frozen_by_default() -> None:
    """Default freeze_proposal=True preserves detached no-grad proposal logits."""
    torch.manual_seed(1)
    model = _build_qdiffusion(freeze_proposal=True)
    assert model.freeze_proposal is True
    assert all(not param.requires_grad for param in model.proposal_model.parameters())

    outputs = model.objective({"targets": _sample_targets()})
    logits = outputs["logits"]
    assert logits.requires_grad is False
    assert logits.grad_fn is None

    outputs["energy_objective"].mean().backward()
    assert all(param.grad is None for param in model.proposal_model.parameters())
    assert any(
        param.grad is not None and param.grad.abs().sum().item() > 0.0
        for param in model.energy_model.parameters()
    )


def test_energy_objective_alone_does_not_leak_gradients_into_unfrozen_proposal() -> None:
    """Candidate sampling uses detached logits so EBM backward isolates proposal params."""
    torch.manual_seed(2)
    model = _build_qdiffusion(freeze_proposal=False)

    outputs = model.objective({"targets": _sample_targets()})
    assert outputs["logits"].requires_grad is True

    outputs["energy_objective"].mean().backward()
    assert all(param.grad is None for param in model.proposal_model.parameters())
    assert any(
        param.grad is not None and param.grad.abs().sum().item() > 0.0
        for param in model.energy_model.parameters()
    )


def test_objective_preserves_proposal_gradients_with_coupled_sampling() -> None:
    """Coupled sampling branch also preserves proposal gradients when unfrozen."""
    torch.manual_seed(3)
    model = _build_qdiffusion(freeze_proposal=False, use_coupled_sampling=True)

    outputs = model.objective({"targets": _sample_targets()})
    logits = outputs["logits"]
    assert logits.shape[0] == 4
    assert logits.requires_grad is True
    assert logits.grad_fn is not None

    ce_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        outputs["targets"].reshape(-1),
    )
    ce_loss.backward()
    assert any(
        param.grad is not None and param.grad.abs().sum().item() > 0.0
        for param in model.proposal_model.parameters()
    )


def test_objective_respects_outer_no_grad_context_when_unfrozen() -> None:
    """Validation under torch.no_grad() still produces non-grad logits cleanly."""
    torch.manual_seed(4)
    model = _build_qdiffusion(freeze_proposal=False)

    with torch.no_grad():
        outputs = model.objective({"targets": _sample_targets()})

    assert outputs["logits"].requires_grad is False
    assert outputs["logits"].grad_fn is None


def test_objective_tracks_proposal_unfrozen_after_init() -> None:
    """Explicitly unfreezing proposal parameters after init restores gradient flow."""
    torch.manual_seed(5)
    model = _build_qdiffusion(freeze_proposal=True)
    for param in model.proposal_model.parameters():
        param.requires_grad_(True)

    outputs = model.objective({"targets": _sample_targets()})
    logits = outputs["logits"]
    assert logits.requires_grad is True
    assert logits.grad_fn is not None

    F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        outputs["targets"].reshape(-1),
    ).backward()
    assert any(
        param.grad is not None and param.grad.abs().sum().item() > 0.0
        for param in model.proposal_model.parameters()
    )
