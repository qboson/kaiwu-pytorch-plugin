"""Sampling without gradients need not evaluate the implicit derivative."""

from unittest.mock import Mock

import pytest
import torch
from torch.autograd import forward_ad

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import MixtureGeneric


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_inference_preserves_draws_without_density_work(monkeypatch, dtype, context):
    logits = torch.linspace(-2, 2, 24, dtype=dtype, requires_grad=True)
    posterior = MixtureGeneric(logits, 4.0)
    dist = posterior.smoothing_dist
    with torch.random.fork_rng(devices=[]):
        start = torch.get_rng_state()
        expected = posterior.reparameterize(False)
        end = torch.get_rng_state()
        expected.sum().backward()
        assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
        torch.set_rng_state(start)
        for name in ("pdf", "cdf"):
            monkeypatch.setattr(dist, name, Mock(wraps=getattr(dist, name)))
        with context():
            actual = posterior.reparameterize(False)
        torch.testing.assert_close(actual, expected.detach(), rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), end)
        dist.pdf.assert_not_called()
        dist.cdf.assert_not_called()


def test_forward_ad_still_works_inside_no_grad():
    logits = torch.tensor([-0.5, 0.5], requires_grad=True)
    with torch.random.fork_rng(devices=[]):
        start = torch.get_rng_state()
        MixtureGeneric(logits, 2.0).reparameterize(False).sum().backward()
        torch.set_rng_state(start)
        with torch.no_grad(), forward_ad.dual_level():
            dual = forward_ad.make_dual(logits, torch.ones_like(logits))
            draw = MixtureGeneric(dual, 2.0).reparameterize(False)
            torch.testing.assert_close(forward_ad.unpack_dual(draw).tangent, logits.grad)
