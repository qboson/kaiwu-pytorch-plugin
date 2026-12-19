"""Caller-owned randomness for initialization and both Gibbs conditionals."""

import pytest
import torch

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("start", ["random", "bernoulli", "gaussian"])
def test_gibbs_caller_generator_is_reproducible_and_isolated(start):
    model = GaussianBernoulliRestrictedBoltzmannMachine(2, 3, device="cpu")
    settings = {"n_sample": 4}
    if start == "bernoulli":
        settings["s_bernoulli"] = torch.zeros(4, 3)
    if start == "gaussian":
        settings["s_gaussian"] = torch.zeros(4, 2)
    original_state = torch.random.get_rng_state()

    def draw(seed):
        stream = torch.Generator(device="cpu").manual_seed(seed)
        return model.gibbs_sample(6, n_burnin=2, generator=stream, **settings)

    samples = draw(100)
    torch.testing.assert_close(samples, draw(100))
    assert not torch.equal(samples, draw(200))
    assert torch.equal(torch.random.get_rng_state(), original_state)


def test_none_preserves_default_gibbs_draws():
    model = GaussianBernoulliRestrictedBoltzmannMachine(2, 1, device="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        expected = model.gibbs_sample(3, n_sample=3)
        torch.manual_seed(7)
        actual = model.gibbs_sample(3, n_sample=3, generator=None)
    torch.testing.assert_close(actual, expected)
