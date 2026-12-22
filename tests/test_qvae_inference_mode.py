"""Tests for training QVAE from torch.inference_mode() inputs."""

from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine
from kaiwu.torch_plugin.quantum_ai.qvae import QVAE


class _DummySampler:
    def solve(self, matrix):
        return np.ones((4, matrix.shape[0]), dtype=np.float32)


@dataclass
class _QVAEConfig:
    num_latent_units: int = 4
    loss_type: str = "bernoulli"
    dist_beta: float = 1.0
    kl_beta: float = 1.0
    weight_decay: float = 0.01


class _ToyQVAE(QVAE):
    def _create_encoder(self):
        return nn.Linear(self._input_dimension, self._latent_dimensions)

    def _create_decoder(self):
        return nn.Linear(self._latent_dimensions, self._input_dimension)

    def _create_bm(self):
        return BoltzmannMachine(self._latent_dimensions, device="cpu")

    def _create_sampler(self, sampler_type):
        del sampler_type
        return _DummySampler()


def _clone_qvae(model: _ToyQVAE, cfg: _QVAEConfig) -> _ToyQVAE:
    cloned = _ToyQVAE(model._input_dimension, None, cfg)
    cloned.load_state_dict(model.state_dict())
    return cloned


@pytest.mark.parametrize("loss_type", ["bernoulli", "mse"])
def test_qvae_forward_and_loss_train_from_inference_mode_inputs(loss_type):
    """Inference-mode x must backprop identically to a regular tensor for both loss types."""
    torch.manual_seed(0)
    cfg = _QVAEConfig(loss_type=loss_type)
    model_ref = _ToyQVAE(6, None, cfg)
    model_inf = _clone_qvae(model_ref, cfg)

    with torch.inference_mode():
        x_inf = torch.rand(4, 6)
    x_ref = x_inf.clone()

    torch.manual_seed(42)
    recon_ref, post_ref, q_ref, _ = model_ref(x_ref)
    loss_ref = model_ref.loss(x_ref, recon_ref, post_ref)
    loss_ref.backward()

    torch.manual_seed(42)
    recon_inf, post_inf, q_inf, _ = model_inf(x_inf)
    loss_inf = model_inf.loss(x_inf, recon_inf, post_inf)
    loss_inf.backward()

    torch.testing.assert_close(recon_inf, recon_ref)
    torch.testing.assert_close(q_inf, q_ref)
    torch.testing.assert_close(loss_inf, loss_ref)
    for (name, p_inf), (_, p_ref) in zip(
        model_inf.named_parameters(), model_ref.named_parameters()
    ):
        assert p_inf.grad is not None, f"Missing gradient for {name}"
        torch.testing.assert_close(p_inf.grad, p_ref.grad)


def test_qvae_dataset_mean_and_bm_loss_with_inference_mode_tensors():
    """Centered Bernoulli QVAE and bm_loss should backprop cleanly from inference tensors."""
    torch.manual_seed(7)
    cfg = _QVAEConfig(loss_type="bernoulli")
    model = _ToyQVAE(6, None, cfg)

    with torch.inference_mode():
        x_inf = torch.rand(4, 6)
        mean_inf = x_inf.mean(dim=0)
        model.set_dataset_mean(mean_inf)
        model.set_train_bias(mean_inf)

    recon, post, q, _ = model(x_inf)
    loss = model.loss(x_inf, recon, post)
    loss.backward()
    assert model.encoder.weight.grad is not None
    assert model.decoder.weight.grad is not None

    model.zero_grad()
    with torch.inference_mode():
        q_inf = model.encoder(x_inf)
    bm_loss = model.bm_loss(q_inf, bm_weight_decay=0.01)
    bm_loss.backward()
    assert model.bm.quadratic_coef.grad is not None

    # Regular requires_grad=True inputs retain input gradients without copying.
    x_grad = torch.rand(4, 6, requires_grad=True)
    recon_grad, post_grad, _, _ = model(x_grad)
    model.loss(x_grad, recon_grad, post_grad).backward()
    assert x_grad.grad is not None

    # Calling inside inference_mode() preserves no-grad execution.
    with torch.inference_mode():
        recon_eval, _, _, _ = model(x_inf)
    assert not recon_eval.requires_grad
