"""Check Bernoulli posterior draws against analytic tail probabilities."""

import math

import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import (
    FactorialBernoulliUtil,
    MixtureGeneric,
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rare_outcomes_in_both_logit_tails(dtype):
    """A negative logit and its reflection have equally rare opposite outcomes."""
    count = 1 << 20
    logits = torch.tensor([-9.0, 9.0], dtype=dtype).expand(count, 2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        draws = FactorialBernoulliUtil(logits).reparameterize(False)
    probability = 1 / (1 + math.exp(9))
    expected = count * probability
    tolerance = 6 * math.sqrt(expected * (1 - probability))
    for rare in (draws[:, 0], 1 - draws[:, 1]):
        assert abs(rare.sum().item() - expected) < tolerance
    assert draws.dtype == torch.float32
    assert torch.all((draws == 0) | (draws == 1))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixture_uses_same_components_as_float32(dtype):
    """Match the component choices and smoothing noise for identical logits."""
    logits = torch.tensor([-7.0, 0.0, 7.0], dtype=dtype).repeat(4096, 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        expected = MixtureGeneric(logits.float(), 4.0).reparameterize(True)
        torch.random.default_generator.manual_seed(42)
        actual = MixtureGeneric(logits.requires_grad_(), 4.0).reparameterize(True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.autograd.grad(actual.sum(), logits)[0]
    assert torch.isfinite(gradient).all()
    assert (gradient[:, 1] > 0).any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_full_precision_draws_keep_native_rng_sequence(dtype):
    """Existing full-precision streams and the hard-sampling API stay intact."""
    logits = torch.linspace(-5, 5, 256, dtype=dtype)
    posterior = FactorialBernoulliUtil(logits)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        expected = (torch.rand_like(logits) < torch.sigmoid(logits)).float()
        torch.random.default_generator.manual_seed(7)
        actual = posterior.reparameterize(False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(NotImplementedError):
        posterior.reparameterize(True)
