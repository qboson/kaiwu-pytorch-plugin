"""Compare deterministic conditional moments with the GBRBM sampling paths."""

import pytest
import torch

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def test_gaussian_visible_moments_match_conditional_mean():
    model = GaussianBernoulliRestrictedBoltzmannMachine(2, 1, device="cpu")
    with torch.no_grad():
        model.mu.copy_(torch.tensor([1., 2.]))
        model.log_var.copy_(torch.tensor([2., 4.]).log())
        model.quadratic_coef.copy_(torch.tensor([[2.], [-3.]]))
    hidden = torch.tensor([[0.], [1.]])
    before = torch.random.get_rng_state()
    mean, variance = model.visible_conditional_moments(hidden)
    torch.testing.assert_close(mean, torch.tensor([[1., 2.], [3., -1.]]))
    torch.testing.assert_close(variance, torch.tensor([[2., 4.], [2., 4.]]))
    torch.testing.assert_close(mean, model.infer_from_bernoulli(hidden, no_random=True)[:, :2])
    assert torch.equal(torch.random.get_rng_state(), before)


def test_bernoulli_visible_moments_match_probabilities():
    model = GaussianBernoulliRestrictedBoltzmannMachine(2, 1, False, device="cpu")
    hidden = torch.tensor([[0.], [2.]])
    mean, variance = model.visible_conditional_moments(hidden)
    expected = model.infer_from_gaussian(hidden, binarize=False)[:, 1:]
    torch.testing.assert_close(mean, expected)
    torch.testing.assert_close(variance, expected * (1 - expected))
    with pytest.raises(ValueError, match="hidden axis of size 1"):
        model.visible_conditional_moments(torch.zeros(2, 3))
