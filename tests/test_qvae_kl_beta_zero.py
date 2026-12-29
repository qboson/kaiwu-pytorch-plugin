"""Regression tests for skipping KL/BM sampling in QVAE.loss when kl_beta == 0."""

from types import SimpleNamespace

import torch
from torch import nn

from kaiwu.torch_plugin.bm.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)
from kaiwu.torch_plugin.quantum_ai.qvae import QVAE


class _CountingSampler:
    def __init__(self) -> None:
        self.calls = 0

    def solve(self, ising_matrix):
        del ising_matrix
        self.calls += 1
        raise AssertionError("Sampler should not be called when kl_beta == 0")


class _ConcreteQVAE(QVAE):
    def _create_encoder(self):
        return self.encoder

    def _create_decoder(self):
        return self.decoder

    def _create_bm(self):
        return self.bm

    def _create_sampler(self, sampler_type):
        del sampler_type
        return self.sampler


def test_qvae_loss_skips_bm_sampling_when_kl_beta_is_zero():
    """When kl_beta == 0, QVAE.loss must not invoke the BM sampler."""
    torch.manual_seed(0)
    encoder = nn.Linear(4, 4)
    decoder = nn.Linear(4, 4)
    bm = RestrictedBoltzmannMachine(num_visible=2, num_hidden=2)
    sampler = _CountingSampler()
    cfg = SimpleNamespace(
        num_latent_units=4,
        kl_beta=0.0,
        loss_type="mse",
        dist_beta=10.0,
        weight_decay=0.0,
    )
    model = _ConcreteQVAE(
        input_dimension=4,
        activation_fct=nn.ReLU(),
        encoder=encoder,
        decoder=decoder,
        bm=bm,
        sampler=sampler,
        config=cfg,
    )

    x = torch.randn(3, 4)
    recon_x, posterior, _, _ = model(x)
    loss = model.loss(x, recon_x, posterior)
    assert torch.isfinite(loss)
    assert sampler.calls == 0
    assert model.last_kl_loss.item() == 0.0
