"""Shape and flattening consistency tests for QVAE Bernoulli and MSE losses."""

import types
import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine
from kaiwu.torch_plugin.qvae import QVAE


class _LinearEncoder(torch.nn.Module):
    """Differentiable linear encoder for gradient parity checks."""

    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.proj = torch.nn.Linear(input_dim, latent_dim)

    def forward(self, x):
        return self.proj(x)


class _LinearDecoder(torch.nn.Module):
    """Differentiable linear decoder for gradient parity checks."""

    def __init__(self, latent_dim, input_dim):
        super().__init__()
        self.proj = torch.nn.Linear(latent_dim, input_dim)

    def forward(self, z):
        return self.proj(z)


class _DummySampler:
    """Return deterministic binary samples for BM negative phase."""

    def solve(self, ising_matrix):
        return np.zeros((2, ising_matrix.shape[0]), dtype=np.float32)


class _ConcreteQVAE(QVAE):
    """Minimal concrete QVAE subclass for unit testing."""

    def _create_encoder(self):
        return self.encoder

    def _create_decoder(self):
        return self.decoder

    def _create_bm(self):
        return self.bm

    def _create_sampler(self, sampler_type):
        del sampler_type
        return self.sampler


def _make_model(loss_type="bernoulli", input_dim=8, latent_dim=4):
    cfg = types.SimpleNamespace(
        num_latent_units=latent_dim,
        loss_type=loss_type,
        dist_beta=1.0,
        kl_beta=0.0,
        weight_decay=0.0,
    )
    return _ConcreteQVAE(
        input_dimension=input_dim,
        activation_fct=None,
        config=cfg,
        encoder=_LinearEncoder(input_dim, latent_dim),
        decoder=_LinearDecoder(latent_dim, input_dim),
        bm=RestrictedBoltzmannMachine(latent_dim // 2, latent_dim - latent_dim // 2),
        sampler=_DummySampler(),
    )


@pytest.mark.parametrize("shape", [(4, 1, 8), (4, 1, 2, 4), (4, 2, 4)])
def test_bernoulli_loss_and_grads_match_flattened_2d_reference(shape):
    """Multi-dimensional inputs must produce the exact same loss and grads as 2D."""
    torch.manual_seed(0)
    x_flat = torch.rand(4, 8)
    x_multi = x_flat.reshape(shape)

    model_ref = _make_model(loss_type="bernoulli")
    model_test = _make_model(loss_type="bernoulli")
    model_test.load_state_dict(model_ref.state_dict())
    model_ref.eval()
    model_test.eval()

    with torch.random.fork_rng():
        torch.manual_seed(123)
        recon_ref, post_ref, _, _ = model_ref(x_flat)
        loss_ref = model_ref.loss(x_flat, recon_ref, post_ref)
        loss_ref.backward()

    with torch.random.fork_rng():
        torch.manual_seed(123)
        recon_test, post_test, _, _ = model_test(x_multi)
        loss_test = model_test.loss(x_multi, recon_test, post_test)
        loss_test.backward()

    torch.testing.assert_close(loss_test, loss_ref)
    for p_test, p_ref in zip(model_test.parameters(), model_ref.parameters()):
        if p_ref.grad is not None:
            torch.testing.assert_close(p_test.grad, p_ref.grad)


def test_non_contiguous_input_works_for_forward_energy_and_loss():
    """Non-contiguous inputs work across forward, energy, and loss."""
    torch.manual_seed(0)
    x_base = torch.rand(8, 4).t()  # (4, 8), non-contiguous
    assert not x_base.is_contiguous()
    x_contig = x_base.contiguous()

    for loss_type in ("bernoulli", "mse"):
        model_ref = _make_model(loss_type=loss_type)
        model_test = _make_model(loss_type=loss_type)
        model_test.load_state_dict(model_ref.state_dict())
        model_ref.set_dataset_mean(0.0)
        model_test.set_dataset_mean(0.0)
        model_ref.eval()
        model_test.eval()

        torch.testing.assert_close(model_test.energy(x_base), model_ref.energy(x_contig))

        with torch.random.fork_rng():
            torch.manual_seed(7)
            r_ref, p_ref, _, _ = model_ref(x_contig)
            l_ref = model_ref.loss(x_contig, r_ref, p_ref)

        with torch.random.fork_rng():
            torch.manual_seed(7)
            r_test, p_test, _, _ = model_test(x_base)
            l_test = model_test.loss(x_base, r_test, p_test)

        torch.testing.assert_close(l_test, l_ref)


def test_single_unbatched_1d_input_mse_and_bernoulli():
    """Unbatched 1D input (D,) normalizes by batch size 1, not feature dim D."""
    torch.manual_seed(0)
    x_1d = torch.rand(8)
    x_2d = x_1d.unsqueeze(0)

    for loss_type in ("bernoulli", "mse"):
        model_ref = _make_model(loss_type=loss_type)
        model_test = _make_model(loss_type=loss_type)
        model_test.load_state_dict(model_ref.state_dict())
        model_ref.set_dataset_mean(0.0)
        model_test.set_dataset_mean(0.0)
        model_ref.eval()
        model_test.eval()

        with torch.random.fork_rng():
            torch.manual_seed(9)
            r_ref, p_ref, _, _ = model_ref(x_2d)
            l_ref = model_ref.loss(x_2d, r_ref, p_ref)

        with torch.random.fork_rng():
            torch.manual_seed(9)
            r_test, p_test, _, _ = model_test(x_1d)
            l_test = model_test.loss(x_1d, r_test, p_test)

        torch.testing.assert_close(l_test, l_ref)
