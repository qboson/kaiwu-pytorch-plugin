"""Soft posterior probabilities used by the separate QVAE prior update."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine, QVAE, RestrictedBoltzmannMachine


def _balanced_spins(matrix):
    """Decode to a fixed negative phase containing 00 and 11."""
    assert matrix.shape == (3, 3)
    return np.array([[-1, -1, 1], [1, 1, 1]], dtype=np.float32)


def _model(prior):
    config = SimpleNamespace(
        num_latent_units=2, loss_type="mse", dist_beta=1.0, kl_beta=1.0, weight_decay=0.0
    )
    return QVAE(
        2,
        None,
        config,
        encoder=nn.Identity(),
        decoder=nn.Identity(),
        bm=prior,
        sampler=SimpleNamespace(solve=_balanced_spins),
    )


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize(
    "dtype,autocast",
    [
        (torch.bfloat16, True),
        (torch.float32, True),
        (torch.bfloat16, False),
        (torch.float16, False),
        (torch.float32, False),
    ],
)
def test_bm_loss_preserves_soft_phase_gradients(restricted, dtype, autocast):
    """Rounding the probabilities to BF16 reverses the bias update here."""
    if restricted:
        prior = RestrictedBoltzmannMachine(1, 1, torch.zeros(1, 1), torch.ones(2), device="cpu")
    else:
        prior = BoltzmannMachine(2, torch.zeros(2, 2), torch.ones(2), device="cpu")
    model = _model(prior)
    logits = torch.tensor(
        [[-0.2890625] * 2] + [[0.0546875] * 2] * 6, dtype=dtype, requires_grad=True
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        loss = model.bm_loss(logits)
    loss.backward()

    # Differentiate the two-state energy directly in double precision.
    probs = logits.detach().double().sigmoid()
    bias_grad = 0.5 - probs.mean(0)
    pair_grad = 0.5 - probs.prod(1).mean()
    assert logits.grad is None
    torch.testing.assert_close(prior.linear_bias.grad, bias_grad.float(), rtol=0, atol=2e-7)
    torch.testing.assert_close(
        prior.quadratic_coef.grad[0, -1], pair_grad.float(), rtol=0, atol=2e-7
    )
    torch.testing.assert_close(loss, bias_grad.sum().float(), rtol=0, atol=5e-7)


def test_custom_prior_keeps_its_input_precision():
    """A subclass can rely on receiving the original soft-state dtype."""

    class CustomPrior(BoltzmannMachine):
        """A user-defined contrastive objective."""

        def objective(self, s_positive, s_negative):
            assert s_positive.dtype == torch.bfloat16
            return s_positive.mean() - s_negative.mean()

    prior = CustomPrior(2, torch.zeros(2, 2), torch.ones(2), device="cpu")
    model = _model(prior)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model.bm_loss(torch.zeros(1, 2, dtype=torch.bfloat16))
    assert loss.item() == 0
