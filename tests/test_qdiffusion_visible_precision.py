"""Mixed-precision gradients at the QDiffusion visible-logit boundary."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import EnergyModel


def sample_both(matrix):
    """Return both possible hidden states with a positive auxiliary spin."""
    assert matrix.shape == (2, 2)
    return np.array([[1, 1], [-1, 1]])


def make_energy():
    """Both hidden states have energy -sigmoid(logit)."""
    model = EnergyModel(1, 1, SimpleNamespace(solve=sample_both)).cpu()
    with torch.no_grad():
        model.energy_bm.quadratic_coef.zero_()
        model.energy_bm.linear_bias.copy_(torch.tensor([1.0, 0.0]))
    return model


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_logits_outside_autocast(dtype):
    """Stored logits must be usable after leaving the projection's AMP scope."""
    model = make_energy()
    logits = torch.tensor([[9.0], [0.0], [-9.0]], dtype=dtype, requires_grad=True)
    scores = model.score_visible_logits(logits)
    probabilities = logits.detach().double().sigmoid()
    torch.testing.assert_close(scores, -probabilities.float())
    scores.sum().backward()
    expected = -probabilities * (1 - probabilities)
    torch.testing.assert_close(logits.grad, expected.to(dtype), atol=0, rtol=0.01)
    torch.testing.assert_close(model.energy_bm.linear_bias.grad, torch.tensor([-1.5, -1.5]))
    assert model.discretize_visible_state(logits).dtype == dtype


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_projection_receives_tail_gradient(dtype):
    """Check a real projection and optimizer step against an analytic derivative."""
    model = make_energy()
    projection = nn.Linear(1, 1, bias=False)
    nn.init.constant_(projection.weight, 9.0)
    optimizer = torch.optim.SGD(projection.parameters(), lr=1.0)
    with torch.autocast("cpu", dtype=dtype):
        logits = projection(torch.ones(1, 1))
        assert logits.dtype == dtype
        loss = model.score_visible_logits(logits).sum()
        assert torch.is_autocast_enabled("cpu")
    loss.backward()

    probability = 1 / (1 + math.exp(-9))
    slope = probability * (1 - probability)
    assert projection.weight.grad.item() == pytest.approx(-slope, rel=0.01)
    optimizer.step()
    assert projection.weight.item() == pytest.approx(9 + slope, abs=2e-6)
    assert model.get_last_stats()["visible_on_ratio"].item() == pytest.approx(probability)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_explicit_bm_precision_is_preserved(dtype):
    """The scoring path must not force explicitly typed models to FP32."""
    model = make_energy().to(dtype=dtype)
    logits = torch.tensor([[0.0]], dtype=dtype)
    scores = model.score_visible_logits(logits)
    torch.testing.assert_close(scores, torch.tensor([[-0.5]], dtype=dtype))
