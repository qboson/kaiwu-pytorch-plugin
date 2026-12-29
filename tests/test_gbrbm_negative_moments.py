"""Check the conditional negative phase independently from the mean-only sampler."""
import itertools

import pytest
import torch

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine as GBRBM


@pytest.mark.parametrize("visible", [True, False])
def test_negative_phase_matches_exact_moment_points(visible):
    model = GBRBM(2 if visible else 3, 3 if visible else 2, visible,
                  device="cpu", dtype=torch.float64,
                  quadratic_coef=torch.tensor([[0.3, -0.6, 0.8], [1., 0.1, -0.2]]))
    with torch.no_grad():
        model.mu.copy_(torch.tensor([0.4, -0.6]))
        model.log_var.copy_(torch.tensor([-0.4, 0.2]))
    bits = torch.tensor([[0., 1., 1.], [1., 1., 0.]], dtype=torch.double, requires_grad=True)
    # Equal weights at +/- one standard deviation integrate every quadratic.
    with torch.no_grad():
        signs = bits.new_tensor(list(itertools.product([-1, 1], repeat=2)))
        center = bits @ model.quadratic_coef.T + model.mu
        values = center[:, None, :] + signs * model.std
        states = torch.cat([values, bits[:, None, :].expand(-1, 4, -1)], dim=2)
    expected = model(states.reshape(-1, 5)).reshape(2, 4).mean(dim=1)
    before = torch.get_rng_state()
    actual = model.negative_phase_energy_expectation(bits)
    assert torch.equal(before, torch.get_rng_state())
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert bits.grad is None
    params = tuple(model.parameters())
    torch.testing.assert_close(tuple(p.grad for p in params), torch.autograd.grad(expected.sum(), params))
    with torch.no_grad():
        assert not model.negative_phase_energy_expectation(bits).requires_grad


def test_variance_gradient_survives_at_the_mean():
    model = GBRBM(1, 1, quadratic_coef=torch.zeros(1, 1), device="cpu")
    energy = model.negative_phase_energy_expectation(torch.zeros(2, 1))
    energy.mean().backward()
    torch.testing.assert_close(model.log_var.grad, torch.tensor([-0.5]))
    with pytest.raises(ValueError, match="binary"):
        model.negative_phase_energy_expectation(torch.tensor([[0.5]]))
    with pytest.raises(ValueError, match="width"):
        model.negative_phase_energy_expectation(torch.zeros(2, 2))
