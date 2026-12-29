"""Regression coverage for GBRBM energy gradients in shared autocast contexts."""

import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("visible_gaussian", [True, False])
@pytest.mark.parametrize("path", ["energy", "marginal", "inference", "positive"])
def test_energy_gradients_after_inference(visible_gaussian, path):
    """A no-grad cast must not disconnect a later energy from its parameters."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, is_visible_gaussian=visible_gaussian, device="cpu"
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    state = torch.tensor([[2.0, 1.0]], requires_grad=True)
    gaussian = state[:, :1]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        if path == "energy":
            assert not model.energy(state).requires_grad
        elif path == "marginal":
            assert not model.marginal_energy(gaussian).requires_grad
        elif path == "inference":
            assert not model.infer_from_gaussian(gaussian, binarize=False).requires_grad

        if path == "positive":
            loss = model.positive_phase_energy_expectation(gaussian)
        else:
            loss = model(state)
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == torch.bfloat16
        assert torch.is_autocast_cache_enabled()

    # At unit variance and zero parameters the Bernoulli posterior is 1/2.
    # The observed state instead has its Bernoulli bit set to one.
    bernoulli = 0.5 if path == "positive" else 1.0
    torch.testing.assert_close(loss, torch.tensor([2.0]))
    loss.sum().backward()
    torch.testing.assert_close(model.quadratic_coef.grad, torch.tensor([[-2 * bernoulli]]))
    torch.testing.assert_close(model.linear_bias.grad, torch.tensor([-bernoulli]))
    torch.testing.assert_close(model.mu.grad, torch.tensor([-2.0]))
    torch.testing.assert_close(model.log_var.grad, torch.tensor([-2.0]))
    torch.testing.assert_close(state.grad, torch.tensor([[2.0, 0.0]]))

    optimizer.step()
    torch.testing.assert_close(model.quadratic_coef, torch.tensor([[0.25 * bernoulli]]))
    torch.testing.assert_close(model.linear_bias, torch.tensor([0.125 * bernoulli]))


def test_energy_preserves_autocast_precision_and_cache_setting():
    """Disabling the cast cache must not disable BF16 arithmetic."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(1, 1, device="cpu")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.quadratic_coef.fill_(1.001)
    state = torch.ones(1, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        torch.testing.assert_close(model(state), torch.tensor([-0.5]))
        assert not model.positive_phase_energy_expectation(
            state[:, :1], enable_grad=False
        ).requires_grad
        assert not torch.is_autocast_cache_enabled()
    torch.testing.assert_close(model(state), torch.tensor([-0.501]))
