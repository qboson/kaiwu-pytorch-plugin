"""Regression tests for dtype preservation in QVAE distribution utilities."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine, QVAE
from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import (
    FactorialBernoulliUtil,
    MixtureGeneric,
)


class DummySampler:
    """Minimal sampler stub for QVAE forward tests."""

    def solve(self, ising_matrix):
        return np.ones((2, ising_matrix.shape[0]), dtype=np.float32)


class ConcreteQVAE(QVAE):
    """Concrete QVAE using supplied nn.Linear encoder and decoder."""

    def _create_encoder(self):
        return self.encoder

    def _create_decoder(self):
        return self.decoder

    def _create_bm(self):
        return self.bm

    def _create_sampler(self, sampler_type):
        del sampler_type
        return self.sampler


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_distribution_utilities_preserve_logit_dtype_and_gradients(dtype):
    """FactorialBernoulliUtil and MixtureGeneric must preserve input dtype."""
    torch.manual_seed(0)
    logits = torch.tensor([[0.4, -0.6], [-0.2, 0.8]], dtype=dtype, requires_grad=True)

    bernoulli = FactorialBernoulliUtil(logits)
    z = bernoulli.reparameterize(is_training=False)
    assert z.dtype == dtype

    mixture = MixtureGeneric(logits, smoothing_dist_beta=1.5)
    zeta = mixture.reparameterize(is_training=True)
    assert zeta.dtype == dtype
    assert torch.isfinite(zeta).all()

    zeta.sum().backward()
    assert logits.grad is not None
    assert logits.grad.dtype == dtype
    assert torch.isfinite(logits.grad).all()

    samples = torch.tensor([[0.25, 0.75], [0.6, 0.4]], dtype=dtype)
    assert mixture.log_prob_per_var(samples).dtype == dtype
    assert mixture.log_ratio(samples).dtype == dtype


@pytest.mark.parametrize(
    "method,dtype",
    [
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("double", torch.float64),
    ],
)
def test_qvae_forward_succeeds_under_non_float32_dtypes(method, dtype):
    """QVAE.forward() with real nn.Linear decoder must work in half/bfloat16/double."""
    config = SimpleNamespace(
        num_latent_units=2,
        loss_type="bernoulli",
        dist_beta=1.5,
        kl_beta=0.1,
        weight_decay=0.0,
    )
    model = ConcreteQVAE(
        input_dimension=4,
        activation_fct=nn.ReLU(),
        config=config,
        encoder=nn.Linear(4, 2),
        decoder=nn.Linear(2, 4),
        bm=BoltzmannMachine(2, device=torch.device("cpu")),
        sampler=DummySampler(),
    )
    assert getattr(model, method)() is model

    x = torch.rand(3, 4, dtype=dtype)
    recon_x, _, q, zeta = model(x)
    assert q.dtype == dtype
    assert zeta.dtype == dtype
    assert recon_x.dtype == dtype
    assert torch.isfinite(recon_x).all()
