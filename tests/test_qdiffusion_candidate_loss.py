# SPDX-License-Identifier: Apache-2.0
"""Compare multi-candidate energy training with independent binary classification."""

import json
from unittest import mock

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel, QDiffusion, QDiffusionConfig, SequenceTokenSpec,
)


class TwoTokenProposal(nn.Module):
    """Draw negative examples from two tokens with opposing energy features."""

    def __init__(self, dtype):
        super().__init__()
        logits = torch.full((8,), -1000.0, dtype=dtype)
        logits[4] = logits[6] = 0.0
        self.logits = nn.Parameter(logits)

    def forward(self, tokens):
        """Return frozen proposal logits for every sequence position."""
        return self.logits.expand(*tokens.shape, 8)


class ScalarEnergy(EnergyModel):
    """An affine energy with an exactly known derivative for each candidate."""

    def __init__(self, dtype):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0, dtype=dtype))
        self.features = []

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        """Score the middle token while keeping BOS/EOS as fixed context."""
        del noisy_tokens, attention_mask
        features = candidate_tokens[:, 1:2].to(self.scale.dtype) - 5
        self.features.append(features.detach())
        return self.scale * features


def make_model(dtype=torch.float64, num_candidates=2, coupled=False):
    """Build the public QDiffusion pipeline without downloads or external solvers."""
    return QDiffusion(
        TwoTokenProposal(dtype), ScalarEnergy(dtype),
        SequenceTokenSpec(pad_id=0, bos_id=1, eos_id=2, mask_id=3),
        QDiffusionConfig(
            num_diffusion_timesteps=1, num_candidates=num_candidates,
            use_coupled_sampling=coupled, proposal_noise_scale=0.0,
            proposal_temperature=1.0,
        ),
        dtype=dtype, device="cpu",
    )


@pytest.fixture(autouse=True)
def preserve_rng():
    """Keep the actual corruption and candidate draws local to this module."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        yield


def classification_reference(scale, positive_features, negative_features):
    """Treat positive data and each negative candidate as separate BCE examples."""
    positive_logits = -scale * positive_features
    negative_logits = -scale * negative_features
    positive_loss = F.binary_cross_entropy_with_logits(
        positive_logits, torch.ones_like(positive_logits), reduction="none",
    )
    negative_loss = F.binary_cross_entropy_with_logits(
        negative_logits, torch.zeros_like(negative_logits), reduction="none",
    )
    return positive_loss + negative_loss.mean(dim=1, keepdim=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("negative_ids", [(4, 6), (4, 4), (6,)])
def test_objective_matches_per_candidate_binary_classification(dtype, coupled, negative_ids):
    """Check loss and parameter gradients, including single/repeated-candidate controls."""
    model = make_model(dtype, len(negative_ids), coupled)
    targets = torch.tensor([[1, 5, 2], [1, 7, 2]])
    candidates = targets[:, None, :].repeat(1, len(negative_ids), 1)
    candidates[:, :, 1] = torch.tensor(negative_ids)
    effective_targets = targets.repeat(2, 1) if coupled else targets
    if coupled:
        candidates = candidates.repeat(2, 1, 1)
    scores = torch.zeros_like(candidates, dtype=dtype)
    with mock.patch.object(model, "_sample_candidates", return_value=(candidates, scores)):
        outputs = model.objective({"targets": targets})

    reference_scale = model.energy_model.scale.detach().clone().requires_grad_()
    positive_features = effective_targets[:, 1:2].to(dtype) - 5
    negative_features = candidates[:, :, 1].to(dtype) - 5
    expected = classification_reference(reference_scale, positive_features, negative_features)
    torch.testing.assert_close(outputs["energy_objective"], expected)
    actual_gradient = torch.autograd.grad(
        outputs["energy_objective"].mean(), model.energy_model.scale,
    )[0]
    expected_gradient = torch.autograd.grad(expected.mean(), reference_scale)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
    torch.testing.assert_close(
        outputs["positive_energy_mean"], (reference_scale * positive_features).mean(),
    )
    torch.testing.assert_close(
        outputs["negative_energy_mean"], (reference_scale * negative_features).mean(),
    )
    assert not outputs["logits"].requires_grad


def test_opposing_negative_energies_keep_a_nonzero_training_gradient():
    """The negative [-2, 2] classification losses must not cancel before differentiation."""
    model = make_model()
    targets = torch.tensor([[1, 5, 2]])
    candidates = torch.tensor([[[1, 4, 2], [1, 6, 2]]])
    with mock.patch.object(
        model, "_sample_candidates",
        return_value=(candidates, torch.zeros_like(candidates, dtype=torch.float64)),
    ):
        outputs = model.objective({"targets": targets})
    outputs["energy_objective"].mean().backward()
    # d/d scale of mean BCE at features [-1, 1] is sigmoid(scale) - 1/2.
    expected_gradient = model.energy_model.scale.detach().sigmoid() - 0.5
    torch.testing.assert_close(model.energy_model.scale.grad, expected_gradient)
    assert model.energy_model.scale.grad.item() > 0.3


def test_actual_candidate_sampling_and_sgd_match_classification_reference():
    """Run real corruption, categorical proposals, conditioned scores and SGD."""
    model = make_model(num_candidates=16)
    targets = torch.tensor([[1, 5, 2]])
    optimizer = torch.optim.SGD(model.energy_model.parameters(), lr=0.1)
    previous_loss = float("inf")
    for step in range(3):
        # Replay the actual proposal draws to compare updates on the same examples.
        torch.manual_seed(23)
        optimizer.zero_grad()
        model.energy_model.features.clear()
        scale_before = model.energy_model.scale.item()
        outputs = model.objective({"targets": targets})
        positive, negative = model.energy_model.features
        assert torch.unique(negative).numel() == 2
        reference_scale = torch.tensor(scale_before, dtype=torch.float64, requires_grad=True)
        expected = classification_reference(reference_scale, positive, negative.reshape(1, -1))
        loss = outputs["energy_objective"].mean()
        torch.testing.assert_close(loss, expected.mean())
        loss.backward()
        expected_gradient = torch.autograd.grad(expected.mean(), reference_scale)[0]
        torch.testing.assert_close(model.energy_model.scale.grad, expected_gradient)
        assert torch.isfinite(loss)
        assert loss.item() < previous_loss
        optimizer.step()
        expected_scale = scale_before - 0.1 * expected_gradient.item()
        assert model.energy_model.scale.item() == pytest.approx(expected_scale)
        print(json.dumps({
            "step": step + 1, "loss": loss.item(), "scale_before": scale_before,
            "scale_after": model.energy_model.scale.item(),
            "scale_gradient": expected_gradient.item(),
            "negative_feature_mean": negative.mean().item(),
        }))
        previous_loss = loss.item()
