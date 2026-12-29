"""Check hard Gaussian-to-Bernoulli decisions independently of rounded probabilities."""

import math

import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@torch.random.fork_rng(devices=[])
def _machine(dtype, bias, gaussian_visible=True):
    """Zero coupling gives a known conditional distribution in either orientation."""
    size = len(bias)
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=1 if gaussian_visible else size,
        num_hidden=size if gaussian_visible else 1,
        is_visible_gaussian=gaussian_visible,
        dtype=dtype,
        device="cpu",
        quadratic_coef=torch.zeros(1, size, dtype=dtype),
        linear_bias=torch.tensor(bias, dtype=dtype),
    )
    with torch.no_grad():
        model.mu.zero_()
    return model


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_deterministic_decision_minimizes_energy_near_a_tie(dtype):
    """Only an actual zero field should use the positive tie break."""
    gap = torch.finfo(dtype).eps / 8
    model = _machine(dtype, [-gap, 0.0, gap])
    inputs = torch.zeros(1, 1, dtype=dtype)
    actual = model.infer_from_gaussian(inputs, no_random=True)
    expected = torch.tensor([[0, 0, 1, 1]], dtype=dtype)
    assert model.energy(actual).item() == -gap
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    soft = model.infer_from_gaussian(inputs, binarize=False, no_random=True)
    torch.testing.assert_close(soft[:, 1:], model.linear_bias.detach().sigmoid()[None])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gibbs_transition_samples_both_rare_outcomes(dtype):
    """Independent Bernoulli biases give analytically known binomial counts."""
    model = _machine(dtype, [-9.0, 9.0], gaussian_visible=False)
    count = 1 << 19
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        states = model.gibbs_sample(n_step=1, s_gaussian=torch.zeros(count, 1, dtype=dtype))
    assert states.dtype == dtype
    assert states.shape == (count, 3)
    probability = 1 / (1 + math.exp(9))
    expected = count * probability
    tolerance = 6 * math.sqrt(expected * (1 - probability))
    for rare in (states[:, 1] == 1, states[:, 2] == 0):
        assert abs(rare.sum().item() - expected) < tolerance


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_precision_preserves_seeded_draws(dtype):
    """Keep the original RNG stream and Gaussian prefix for full precision."""
    model = _machine(dtype, [-1.0, 0.5])
    inputs = torch.arange(64, dtype=dtype)[:, None]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        expected = torch.rand((64, 2), dtype=dtype) < model.linear_bias.detach().sigmoid()
        torch.random.default_generator.manual_seed(123)
        result = model.infer_from_gaussian(inputs)
    torch.testing.assert_close(result[:, :1], inputs, rtol=0, atol=0)
    torch.testing.assert_close(result[:, 1:], expected.to(dtype), rtol=0, atol=0)


def test_decision_uses_the_variance_scaled_input_field():
    """The data term crosses a negative bias only at the last input."""
    gap = torch.finfo(torch.float32).eps / 8
    model = _machine(torch.float32, [-3 * gap])
    with torch.no_grad():
        model.log_var.fill_(math.log(2))
        model.quadratic_coef.fill_(4 * gap)
    inputs = torch.tensor([[1.0], [2.0]])
    actual = model.infer_from_gaussian(inputs, no_random=True)
    torch.testing.assert_close(actual, torch.tensor([[1., 0.], [2., 1.]]))
