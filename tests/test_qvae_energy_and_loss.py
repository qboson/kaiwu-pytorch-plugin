"""Regression tests for QVAE Bernoulli energy and multidimensional loss inputs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.full_boltzmann_machine import BoltzmannMachine
from kaiwu.torch_plugin.qvae import QVAE
from kaiwu.torch_plugin.qvae_dist_util import MixtureGeneric


class EnumeratingSampler:
    """Deterministic sampler returning all spin assignments for two latent units."""

    def solve(self, ising_matrix):
        del ising_matrix
        return np.array(
            [
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )


class ConcreteQVAE(QVAE):
    """Concrete QVAE subclass using caller-supplied components."""

    def _create_encoder(self):
        return self.encoder

    def _create_decoder(self):
        return self.decoder

    def _create_bm(self):
        return self.bm

    def _create_sampler(self, sampler_type):
        del sampler_type
        return self.sampler


def _make_qvae(loss_type="bernoulli", input_dim=8, latent_dim=2):
    config = SimpleNamespace(
        num_latent_units=latent_dim,
        loss_type=loss_type,
        dist_beta=1.5,
        kl_beta=0.3,
        weight_decay=0.02,
    )
    encoder = nn.Linear(input_dim, latent_dim)
    decoder = nn.Linear(latent_dim, input_dim)
    with torch.no_grad():
        encoder.weight.copy_(
            torch.linspace(-0.4, 0.5, input_dim * latent_dim).reshape(latent_dim, input_dim)
        )
        encoder.bias.copy_(torch.tensor([0.1, -0.2]))
        decoder.weight.copy_(
            torch.linspace(0.3, -0.3, input_dim * latent_dim).reshape(input_dim, latent_dim)
        )
        decoder.bias.copy_(torch.linspace(-0.2, 0.2, input_dim))
    bm = BoltzmannMachine(
        latent_dim,
        quadratic_coef=torch.tensor([[0.0, 0.3], [0.0, 0.0]]),
        linear_bias=torch.tensor([0.2, -0.1]),
        device=torch.device("cpu"),
    )
    return ConcreteQVAE(
        input_dimension=input_dim,
        activation_fct=nn.ReLU(),
        config=config,
        encoder=encoder,
        decoder=decoder,
        bm=bm,
        sampler=EnumeratingSampler(),
    )


def test_bernoulli_energy_works_without_dataset_mean():
    """Bernoulli QVAE.energy() must not fail when _dataset_mean is None."""
    model = _make_qvae(loss_type="bernoulli")
    assert model._dataset_mean is None
    x = torch.tensor(
        [
            [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6],
            [0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.5],
        ]
    )

    energy = model.energy(x)
    expected_q = model.encoder(x)
    expected_energy = model.bm((expected_q > 0).to(dtype=expected_q.dtype))

    torch.testing.assert_close(energy, expected_energy)
    torch.testing.assert_close(model.energy(x, loss_type="bernoulli"), expected_energy)
    with pytest.raises(ValueError, match="loss_type must match"):
        model.energy(x, loss_type="mse")

    # Clearing an existing dataset mean must also keep energy() working.
    model.set_dataset_mean(0.5)
    model.set_dataset_mean(None)
    torch.testing.assert_close(model.energy(x), expected_energy)


@pytest.mark.parametrize("loss_type", ["bernoulli", "mse"])
@pytest.mark.parametrize("dataset_mean", [None, 0.25])
def test_energy_preserves_float64_dtype(loss_type, dataset_mean):
    """QVAE.energy() must match the parameter dtype instead of casting to float32."""
    model = _make_qvae(loss_type=loss_type).double()
    model.set_dataset_mean(dataset_mean)
    x = torch.linspace(0.1, 0.9, 16, dtype=torch.float64).reshape(2, 2, 4)

    energy = model.energy(x)

    assert energy.dtype == torch.float64
    assert energy.shape == (2,)
    x_flat = x.reshape(-1, 8)
    if loss_type == "bernoulli" and dataset_mean is not None:
        x_flat = x_flat - dataset_mean
    expected_q = model.encoder(x_flat)
    expected = model.bm((expected_q > 0).to(dtype=torch.float64))
    torch.testing.assert_close(energy, expected)


def test_energy_still_rejects_unsupported_loss_type():
    """Unsupported configured loss_type must still raise ValueError."""
    model = _make_qvae(loss_type="bernoulli")
    model.config.loss_type = "unsupported"
    with pytest.raises(ValueError, match="Unsupported loss type"):
        model.energy(torch.zeros(2, 8))


@pytest.mark.parametrize("loss_type", ["bernoulli", "mse"])
@pytest.mark.parametrize(
    "input_shape",
    [
        (3, 2, 4),
        (3, 1, 2, 4),
        (3, 1, 8),
    ],
)
def test_loss_matches_flattened_inputs_and_gradients(loss_type, input_shape):
    """Multidimensional inputs must match flattened loss and gradients without broadcasting."""
    model = _make_qvae(loss_type=loss_type, input_dim=8, latent_dim=2)
    x_nd = torch.linspace(0.05, 0.95, 24).reshape(input_shape)
    x_flat = x_nd.reshape(3, 8)

    # Use identical reconstruction logits and posterior logits for exact comparison.
    recon_flat = torch.linspace(-0.6, 0.6, 24, requires_grad=True).reshape(3, 8)
    logits_flat = torch.tensor(
        [[-0.4, 0.5], [0.2, -0.3], [0.7, 0.1]], requires_grad=True
    )
    loss_flat = model.loss(x_flat, recon_flat, MixtureGeneric(logits_flat, 1.5))
    expected_recon = model.last_recon_loss.clone()
    expected_kl = model.last_kl_loss.clone()
    grads_flat = torch.autograd.grad(
        loss_flat, (recon_flat, logits_flat, *model.bm.parameters())
    )

    recon_nd = recon_flat.detach().clone().requires_grad_(True)
    logits_nd = logits_flat.detach().clone().requires_grad_(True)
    loss_nd = model.loss(x_nd, recon_nd, MixtureGeneric(logits_nd, 1.5))
    grads_nd = torch.autograd.grad(
        loss_nd, (recon_nd, logits_nd, *model.bm.parameters())
    )

    torch.testing.assert_close(loss_nd, loss_flat)
    torch.testing.assert_close(model.last_recon_loss, expected_recon)
    torch.testing.assert_close(model.last_kl_loss, expected_kl)
    for actual_grad, expected_grad in zip(grads_nd, grads_flat):
        torch.testing.assert_close(actual_grad, expected_grad)
