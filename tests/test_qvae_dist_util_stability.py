"""Numerical stability tests for Exponential and MixtureGeneric in qvae_dist_util."""

import math
import pytest
import torch

from kaiwu.torch_plugin.qvae_dist_util import Exponential, MixtureGeneric


@pytest.mark.parametrize("beta", [1e-12, 1e-8, 1e-4, 1.0, 10.0, 100.0])
def test_exponential_pdf_cdf_log_pdf_and_sample_are_finite(beta):
    """Exponential smoothing stays finite and well-normalized across beta scales."""
    torch.manual_seed(0)
    dist = Exponential(beta)
    zeta = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)

    pdf = dist.pdf(zeta)
    cdf = dist.cdf(zeta)
    log_pdf = dist.log_pdf(zeta)
    samples = dist.sample((64,))

    assert torch.isfinite(pdf).all()
    assert torch.isfinite(cdf).all()
    assert torch.isfinite(log_pdf).all()
    assert torch.isfinite(samples).all()
    assert torch.all((cdf >= 0.0) & (cdf <= 1.0))
    assert torch.all((samples >= 0.0) & (samples <= 1.0))
    torch.testing.assert_close(torch.exp(log_pdf), pdf, rtol=1e-4, atol=1e-6)


def test_exponential_small_beta_converges_to_uniform():
    """As beta approaches zero, Exponential(beta) approaches Uniform(0, 1)."""
    torch.manual_seed(42)
    dist = Exponential(1e-8)
    zeta = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)

    torch.testing.assert_close(dist.pdf(zeta), torch.ones_like(zeta), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dist.cdf(zeta), zeta, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dist.log_pdf(zeta), torch.zeros_like(zeta), rtol=1e-5, atol=1e-5)

    samples = dist.sample((1000,))
    assert samples.std().item() > 0.2


def test_exponential_large_beta_sample_stays_finite_near_upper_quantile():
    """Large beta does not produce Inf when uniform draws lie near 1.0."""
    dist = Exponential(50.0)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        # Monkeypatch torch.rand locally via a deterministic high quantile check
        orig_rand = torch.rand
        try:
            torch.rand = lambda shape, *a, **kw: torch.full(shape, 1.0 - 1e-7)
            samples = dist.sample((8,))
        finally:
            torch.rand = orig_rand
    assert torch.isfinite(samples).all()
    assert torch.all((samples >= 0.0) & (samples <= 1.0))


@pytest.mark.parametrize("beta", [1e-12, 1e-8, 1.0, 20.0, 100.0, 200.0])
def test_mixture_generic_reparameterize_and_grad_stay_finite(beta):
    """MixtureGeneric forward samples and logit gradients remain finite across beta."""
    torch.manual_seed(0)
    logits = torch.tensor([[0.0, 20.0, -20.0], [1.5, -1.5, 0.25]], requires_grad=True)
    post = MixtureGeneric(logits, beta)

    sample = post.reparameterize(is_training=True)
    assert torch.isfinite(sample).all()
    assert torch.all((sample >= 0.0) & (sample <= 1.0))

    sample.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_mixture_generic_ordinary_beta_gradient_matches_analytical_formula():
    """Ordinary beta regimes preserve the exact DVAE# implicit gradient."""
    torch.manual_seed(7)
    logits = torch.tensor([[0.3, -0.7, 1.2]], requires_grad=True)
    post = MixtureGeneric(logits, 2.5)
    sample = post.reparameterize(is_training=True)
    sample.sum().backward()

    with torch.no_grad():
        q = torch.sigmoid(logits)
        zeta = sample.detach()
        exp_dist = Exponential(2.5)
        pdf_0 = exp_dist.pdf(zeta)
        pdf_1 = exp_dist.pdf(1.0 - zeta)
        cdf_0 = exp_dist.cdf(zeta)
        cdf_1 = 1.0 - exp_dist.cdf(1.0 - zeta)
        expected_dq = (cdf_0 - cdf_1) / (q * pdf_1 + (1.0 - q) * pdf_0)
        expected_grad = expected_dq * q * (1.0 - q)

    assert not math.isnan(logits.grad.sum().item())
    torch.testing.assert_close(logits.grad, expected_grad, rtol=1e-5, atol=1e-6)
