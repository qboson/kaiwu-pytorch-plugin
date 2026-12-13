"""Numerical regression tests for QVAE smoothing distributions."""

import importlib.util
from pathlib import Path

import torch


_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "kaiwu"
    / "torch_plugin"
    / "quantum_ai"
    / "qvae_dist_util.py"
)
_SPEC = importlib.util.spec_from_file_location("qvae_dist_util", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
Exponential = _MODULE.Exponential
MixtureGeneric = _MODULE.MixtureGeneric


def test_exponential_is_stable_as_beta_approaches_zero():
    """Small beta behaves like the uniform distribution without cancellation."""
    dist = Exponential(1e-8)
    zeta = torch.tensor([0.1, 0.5, 0.9])

    torch.testing.assert_close(dist.pdf(zeta), torch.ones_like(zeta))
    torch.testing.assert_close(dist.cdf(zeta), zeta)
    torch.testing.assert_close(dist.log_pdf(zeta), torch.zeros_like(zeta))
    samples = dist.sample((256,))
    assert torch.isfinite(samples).all()
    assert ((samples >= 0.0) & (samples <= 1.0)).all()
    assert samples.std() > 0.2


def test_exponential_large_beta_samples_stay_finite_and_in_support():
    """Inverse CDF sampling remains finite when exp(-beta) underflows."""
    samples = Exponential(1000.0).sample((256,))

    assert torch.isfinite(samples).all()
    assert ((samples >= 0.0) & (samples <= 1.0)).all()


def test_mixture_reparameterization_keeps_samples_and_gradients_finite():
    """Small-beta mixture gradients remain finite for extreme logits."""
    logits = torch.tensor([[0.0, 20.0, -20.0]], requires_grad=True)
    posterior = MixtureGeneric(logits, 1e-8)

    samples = posterior.reparameterize(is_training=True)
    assert torch.isfinite(samples).all()
    assert ((samples >= 0.0) & (samples <= 1.0)).all()

    samples.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
