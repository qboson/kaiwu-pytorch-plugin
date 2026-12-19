"""RBM training after positive-phase inference in one autocast region."""

import math

import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_positive_phase_preserves_contrastive_update(dtype):
    """Weight decay alone would move both weights in the opposite direction."""
    model = RestrictedBoltzmannMachine(
        2, 1, torch.full((2, 1), 0.25), torch.full((3,), -1.0), device="cpu"
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.autocast("cpu", dtype=dtype, cache_enabled=True):
        positive = model.get_hidden(torch.ones(4, 2))
        assert not positive.requires_grad
        loss = model.objective(positive, torch.zeros_like(positive))
        total = loss + 0.02 * model.quadratic_coef.square().sum()
    total.backward()
    optimizer.step()

    probability = 1 / (1 + math.exp(0.5))
    expected = 0.25 - 0.1 * (0.04 * 0.25 - probability)
    torch.testing.assert_close(
        model.quadratic_coef, torch.full((2, 1), expected), atol=2e-4, rtol=0
    )


@pytest.mark.parametrize("cached", [True, False])
def test_differentiable_hidden_after_sampling(cached):
    """A sampled positive phase must not detach a later differentiable call."""
    model = RestrictedBoltzmannMachine(
        2, 1, torch.tensor([[1.0], [-1.0]]), torch.zeros(3), device="cpu"
    )
    inputs = torch.ones(4, 2, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cached):
        sampled = model.get_hidden(inputs, bernoulli=True)
        assert not sampled.requires_grad
        assert torch.is_autocast_cache_enabled() == cached
        hidden = model.get_hidden(inputs, requires_grad=True)
    hidden[:, -1].sum().backward()
    # Four unit inputs times sigmoid'(0) give one per weight.
    torch.testing.assert_close(model.quadratic_coef.grad, torch.ones(2, 1))
    torch.testing.assert_close(model.linear_bias.grad, torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(inputs.grad, torch.tensor([[0.25, -0.25]]).expand_as(inputs))


def test_hidden_preserves_forward_mode_derivative():
    """No-grad inference still propagates forward-mode tangents."""
    model = RestrictedBoltzmannMachine(
        1, 1, torch.ones(1, 1), torch.zeros(2), device="cpu"
    )
    inputs = torch.zeros(1, 1)
    _, tangent = torch.func.jvp(model.get_hidden, (inputs,), (torch.ones_like(inputs),))
    torch.testing.assert_close(tangent, torch.tensor([[1.0, 0.25]]))


def test_visible_sampling_preserves_hidden_input_gradient():
    """Reconstruction must not detach a hidden input reused for training."""
    model = RestrictedBoltzmannMachine(2, 2, torch.eye(2), torch.zeros(4), device="cpu")
    hidden = torch.ones(1, 2, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        assert not model.get_visible(hidden).requires_grad
        joint = model.get_hidden(hidden, requires_grad=True)
        assert torch.is_autocast_cache_enabled()
    joint[:, 2:].sum().backward()
    expected = torch.sigmoid(hidden.detach())
    torch.testing.assert_close(hidden.grad, expected * (1 - expected), atol=0.001, rtol=0)
