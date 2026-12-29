"""Encoder updates from the QVAE KL term when only the prior matmul rounds."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine, QVAE
from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import FactorialBernoulliUtil


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("linear", [False, True])
def test_kl_moves_encoder_toward_independent_prior(restricted, linear):
    """With no couplings, each logit should move toward its prior field."""
    fields = torch.tensor([1.003, -1.003])
    if restricted:
        prior = RestrictedBoltzmannMachine(1, 1, torch.zeros(1, 1), fields, device="cpu")
    else:
        prior = BoltzmannMachine(2, torch.zeros(2, 2), fields, device="cpu")
    prior.requires_grad_(False)
    calls = []

    def solve(matrix):
        calls.append(torch.is_autocast_enabled("cpu"))
        assert matrix.shape == (3, 3)
        return np.array([[-1, -1, 1], [1, 1, 1]], dtype=np.float32)

    config = SimpleNamespace(
        num_latent_units=2, loss_type="mse", dist_beta=1.0, kl_beta=1.0, weight_decay=0.0
    )
    encoder = nn.Linear(2, 2) if linear else nn.LayerNorm(2)
    decoder = nn.Linear(2, 2)
    with torch.no_grad():
        encoder.bias.copy_(torch.tensor([1.002, -1.002]))
        decoder.weight.zero_()
        decoder.bias.zero_()
    model = QVAE(
        2, None, config, encoder=encoder, decoder=decoder,
        bm=prior, sampler=SimpleNamespace(solve=solve),
    )
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.0005)
    inputs = torch.zeros(1, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        reconstruction, posterior, logits, _ = model(inputs)
        loss = model.loss(inputs, reconstruction, posterior)
    assert calls == [True]
    assert model.last_recon_loss.item() == 0
    loss.backward()

    # The derivative of KL(Bernoulli(sigmoid(l)) || Bernoulli(sigmoid(b))).
    values = logits.detach()[0].double()
    expected = (values - fields.double()) * values.sigmoid() * (-values).sigmoid()
    torch.testing.assert_close(
        encoder.bias.grad, expected.to(logits.dtype).float(), rtol=0.004, atol=1e-7
    )
    before = (encoder.bias - fields).abs().detach()
    optimizer.step()
    assert torch.all((encoder.bias - fields).abs() < before)
    assert all(parameter.grad is None for parameter in prior.parameters())


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("batch", [8, 23])
def test_matching_prior_does_not_move_encoder(restricted, batch):
    """With zero reconstruction error the matching posterior is stationary."""
    fields = torch.tensor([0.5, -0.5])
    if restricted:
        prior = RestrictedBoltzmannMachine(1, 1, torch.zeros(1, 1), fields, device="cpu")
    else:
        prior = BoltzmannMachine(2, torch.zeros(2, 2), fields, device="cpu")
    prior.requires_grad_(False)
    encoder = nn.Linear(2, 2)
    decoder = nn.Linear(2, 2)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(2))
        encoder.bias.copy_(fields)
        decoder.weight.zero_()
        decoder.bias.zero_()
    config = SimpleNamespace(
        num_latent_units=2, loss_type="mse", dist_beta=1.0, kl_beta=1.0, weight_decay=0.0
    )
    spins = np.array([[-1, -1, 1], [1, 1, 1]], dtype=np.float32)
    model = QVAE(
        2, None, config, encoder=encoder, decoder=decoder,
        bm=prior, sampler=SimpleNamespace(solve=lambda _: spins),
    )
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.001)
    inputs = torch.zeros(batch, 2)
    probe = torch.tensor([[-0.499755859375, 0.0]])
    assert model.energy(probe).item() == -0.5
    reconstruction, posterior, _, _ = model(inputs)
    model.loss(inputs, reconstruction, posterior).backward()
    # Each derivative is (logit - prior field) * p * (1 - p).
    assert torch.count_nonzero(encoder.bias.grad) == 0
    optimizer.step()
    assert torch.equal(encoder.bias, fields)
    assert model.energy(probe).item() == -0.5


def _fixed_prior_model(restricted, field, coupling):
    """Isolate the encoder derivative from reconstruction and prior updates."""
    fields = torch.tensor([field, 0.0])
    if restricted:
        prior = RestrictedBoltzmannMachine(1, 1, torch.tensor([[coupling]]), fields, device="cpu")
    else:
        weights = torch.tensor([[0.0, coupling], [0.0, 0.0]])
        prior = BoltzmannMachine(2, weights, fields, device="cpu")
    config = SimpleNamespace(
        num_latent_units=2, loss_type="mse", dist_beta=1.0, kl_beta=1.0, weight_decay=0.0
    )
    return QVAE(
        2, None, config, encoder=nn.Identity(), decoder=nn.Identity(),
        bm=prior.requires_grad_(False),
        sampler=SimpleNamespace(solve=lambda _: np.array([[-1, -1, 1]], dtype=np.float32)),
    )


@pytest.mark.parametrize("restricted", [False, True])
def test_confident_encoder_bias_keeps_both_energy_derivatives(restricted):
    """Mirrored logits cancel the entropy gradient but not the interaction."""
    model = _fixed_prior_model(restricted, field=-3.0, coupling=4.0)
    bias = torch.zeros(2, requires_grad=True)
    logits = torch.tensor([[17.0, -2.0], [-17.0, 2.0]]) + bias
    inputs = torch.zeros_like(logits)
    loss = model.loss(inputs, inputs, FactorialBernoulliUtil(logits))
    (gradient,) = torch.autograd.grad(loss, bias, create_graph=True)
    (curvature,) = torch.autograd.grad(gradient[0], bias)

    # dL/dl = (l + 3 - 4p2) * sigmoid'(l). The two p2 values sum to 1.
    values = torch.tensor([17.0, 2.0], dtype=torch.float64)
    first, second = values.sigmoid() * (-values).sigmoid()
    torch.testing.assert_close(gradient[0], first.float(), atol=0, rtol=2e-6)
    torch.testing.assert_close(curvature[1], (-4 * first * second).float(), atol=0, rtol=2e-6)


@pytest.mark.parametrize("magnitude", [0.0, 17.0, 30.0])
def test_confident_kl_value_gradient_and_curvature(magnitude):
    """The zero prior energy leaves only negative entropy in the surrogate."""
    model = _fixed_prior_model(False, field=0.0, coupling=0.0)
    logits = torch.tensor([[magnitude, -magnitude]], requires_grad=True)
    inputs = torch.zeros_like(logits)
    loss = model.loss(inputs, inputs, FactorialBernoulliUtil(logits))
    (gradient,) = torch.autograd.grad(loss, logits, create_graph=True)
    (curvature,) = torch.autograd.grad(gradient.sum(), logits)

    values = logits.detach().double()
    tail = (-values.abs()).sigmoid()
    entropy = torch.log1p((-values.abs()).exp()) + values.abs() * tail
    slope = tail * (1 - tail)
    second = slope * (1 + values * (1 - 2 * values.sigmoid()))
    torch.testing.assert_close(loss, -entropy.sum().float(), atol=0, rtol=2e-6)
    torch.testing.assert_close(gradient, (values * slope).float(), atol=0, rtol=2e-6)
    torch.testing.assert_close(curvature, second.float(), atol=0, rtol=2e-6)
