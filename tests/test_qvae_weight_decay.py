# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Original weighted-L2 values, gradients, and real QVAE update regressions."""

from decimal import Decimal, localcontext
from types import SimpleNamespace

import pytest
import torch

import kaiwu as kw
from kaiwu.torch_plugin import QVAE, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.qvae_dist_util import MixtureGeneric


class FixedNegativeRBM(RestrictedBoltzmannMachine):
    """Isolate regularization with fixed binary negative states.

    The sampler dtype contract has separate pending fixes. Native-optimizer
    integration below uses the unchanged real RBM and its actual sampler.
    """

    def sample(self, sampler):
        del sampler
        return self.quadratic_coef.new_zeros((2, self.num_visible + self.num_hidden))


class TrackedBruteForce:
    """Count actual native solves without changing their inputs or results."""

    def __init__(self):
        self.optimizer = kw.classical.BruteForceOptimizer()
        self._calls = 0

    @property
    def calls(self):
        """Return the number of native solve calls performed by this tracker."""
        return self._calls

    def solve(self, matrix):
        """Forward the input unchanged and count the actual native execution."""
        self._calls += 1
        return self.optimizer.solve(matrix)


def make_model(dtype, coupling, weight_decay, bias=(0.0, 0.0), native=False):
    """Construct a public QVAE with a two-unit, explicitly weighted prior."""
    prior_class = RestrictedBoltzmannMachine if native else FixedNegativeRBM
    prior = prior_class(
        1,
        1,
        device="cpu",
        quadratic_coef=torch.tensor([[coupling]], dtype=torch.float64),
        linear_bias=torch.tensor(bias, dtype=torch.float64),
    ).to(dtype=dtype)
    encoder = torch.nn.Linear(2, 2)
    decoder = torch.nn.Linear(2, 2)
    with torch.no_grad():
        encoder.weight.zero_()
        encoder.bias.zero_()
        decoder.weight.fill_(0.1)
        decoder.bias.fill_(0.2)
    config = SimpleNamespace(
        num_latent_units=2,
        loss_type="mse",
        dist_beta=1.0,
        kl_beta=1e-20 if native else 0.0,
        weight_decay=weight_decay,
    )
    return QVAE(
        2,
        None,
        config,
        encoder=encoder,
        decoder=decoder,
        bm=prior,
        sampler=TrackedBruteForce() if native else None,
    )


def original_l2_reference(prior, coefficient):
    """Evaluate the original equation directly in Decimal, before conversion."""
    with localcontext() as context:
        context.prec = 100
        weight = Decimal.from_float(coefficient)
        coupling = Decimal.from_float(prior.quadratic_coef.item())
        biases = [Decimal.from_float(value) for value in prior.linear_bias.tolist()]
        penalty = weight * (coupling**2 + sum(value**2 for value in biases) / 2)
        coupling_gradient = float(2 * weight * coupling)
        bias_gradient = [float(weight * value) for value in biases]
    return (
        float(penalty),
        prior.quadratic_coef.new_tensor([[coupling_gradient]]),
        prior.linear_bias.new_tensor(bias_gradient),
    )


def gradient_tolerances(dtype):
    """Account for gradients stored in the original parameter precision."""
    if dtype == torch.float16:
        return {"rtol": 2e-3, "atol": 1e-5}
    if dtype == torch.bfloat16:
        return {"rtol": 2e-2, "atol": 1e-4}
    return {"rtol": 2e-6 if dtype == torch.float32 else 1e-12, "atol": 1e-12}


OVERFLOW_CASES = [
    (torch.float16, 300.0, 1e-5),
    (torch.bfloat16, 1e20, 1e-4),
    (torch.float32, 1e20, 1e-4),
    (torch.float64, 1e160, 1e-20),
]


@pytest.mark.parametrize("dtype,coupling,coefficient", OVERFLOW_CASES)
def test_loss_keeps_representable_weighted_l2_and_original_gradients(
    dtype, coupling, coefficient
):
    """An overflowing unweighted square must not poison a finite weighted loss."""
    model = make_model(dtype, coupling, coefficient)
    inputs = torch.zeros(2, 2, dtype=torch.float64)
    reconstruction = torch.full_like(inputs, 0.25, requires_grad=True)
    posterior = MixtureGeneric(torch.zeros(2, 2, dtype=dtype), 1.0)
    expected, coupling_gradient, bias_gradient = original_l2_reference(
        model.bm, coefficient
    )

    loss = model.loss(inputs, reconstruction, posterior)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.125 + expected, rel=2e-6)
    gradients = torch.autograd.grad(
        loss, (model.bm.quadratic_coef, model.bm.linear_bias, reconstruction)
    )
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    torch.testing.assert_close(gradients[0], coupling_gradient, **gradient_tolerances(dtype))
    torch.testing.assert_close(gradients[1], bias_gradient, **gradient_tolerances(dtype))
    torch.testing.assert_close(gradients[2], torch.full_like(reconstruction, 0.25))


def test_loss_keeps_dense_half_precision_norm_reduction_finite():
    """Unit-sized weights can overflow a half norm although energies stay finite."""
    prior = FixedNegativeRBM(
        256,
        256,
        device="cpu",
        quadratic_coef=torch.ones(256, 256, dtype=torch.float16),
        linear_bias=torch.zeros(512, dtype=torch.float16),
    )
    config = SimpleNamespace(
        num_latent_units=512,
        loss_type="mse",
        dist_beta=1.0,
        kl_beta=0.0,
        weight_decay=1e-5,
    )
    model = QVAE(
        2, None, config,
        encoder=torch.nn.Linear(2, 512),
        decoder=torch.nn.Linear(512, 2),
        bm=prior,
    )
    inputs = torch.zeros(2, 2)
    reconstruction = torch.zeros_like(inputs, requires_grad=True)
    posterior = MixtureGeneric(torch.zeros(2, 512, dtype=torch.float16), 1.0)

    loss = model.loss(inputs, reconstruction, posterior)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(65536 * 1e-5, rel=2e-6)
    loss.backward()
    torch.testing.assert_close(
        prior.quadratic_coef.grad, torch.full_like(prior.quadratic_coef, 2e-5)
    )
    torch.testing.assert_close(prior.linear_bias.grad, torch.zeros_like(prior.linear_bias))


@pytest.mark.parametrize("dtype,bias", [(torch.float16, 300.0), (torch.float32, 1e20)])
def test_loss_keeps_weighted_bias_squares_finite(dtype, bias):
    """Overflow protection also retains the original half-weighted bias term."""
    coefficient = 1e-5 if dtype == torch.float16 else 1e-4
    model = make_model(dtype, 0.0, coefficient, bias=(bias, bias))
    inputs = torch.zeros(2, 2, dtype=torch.float64)
    reconstruction = torch.zeros_like(inputs, requires_grad=True)
    posterior = MixtureGeneric(torch.zeros(2, 2, dtype=dtype), 1.0)
    expected, coupling_gradient, bias_gradient = original_l2_reference(
        model.bm, coefficient
    )

    loss = model.loss(inputs, reconstruction, posterior)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(expected, rel=2e-6)
    loss.backward()
    torch.testing.assert_close(
        model.bm.quadratic_coef.grad, coupling_gradient, **gradient_tolerances(dtype)
    )
    torch.testing.assert_close(
        model.bm.linear_bias.grad, bias_gradient, **gradient_tolerances(dtype)
    )


@pytest.mark.parametrize(
    "dtype,coupling",
    [(torch.float16, 300.0), (torch.float32, 1e20), (torch.float64, 1e160)],
)
def test_disabled_l2_does_not_square_parameters(dtype, coupling):
    """A zero coefficient leaves the finite reconstruction loss and gradients."""
    model = make_model(dtype, coupling, 0.0)
    inputs = torch.zeros(2, 2, dtype=torch.float64)
    reconstruction = torch.full_like(inputs, 0.25, requires_grad=True)
    posterior = MixtureGeneric(torch.zeros(2, 2, dtype=dtype), 1.0)

    loss = model.loss(inputs, reconstruction, posterior)

    torch.testing.assert_close(loss, inputs.new_tensor(0.125))
    gradients = torch.autograd.grad(
        loss, (model.bm.quadratic_coef, model.bm.linear_bias, reconstruction)
    )
    torch.testing.assert_close(gradients[0], torch.zeros_like(model.bm.quadratic_coef))
    torch.testing.assert_close(gradients[1], torch.zeros_like(model.bm.linear_bias))
    torch.testing.assert_close(gradients[2], torch.full_like(reconstruction, 0.25))


@pytest.mark.parametrize("dtype,coupling,coefficient", OVERFLOW_CASES)
def test_bm_loss_keeps_representable_weighted_l2(dtype, coupling, coefficient):
    """The detached positive phase receives the same original L2 penalty."""
    model = make_model(dtype, coupling, 0.0)
    logits = torch.zeros(2, 2, dtype=dtype, requires_grad=True)
    penalty, coupling_gradient, bias_gradient = original_l2_reference(
        model.bm, coefficient
    )

    loss = model.bm_loss(logits, bm_weight_decay=coefficient)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(-0.25 * model.bm.quadratic_coef.item() + penalty, rel=2e-6)
    loss.backward()
    assert logits.grad is None
    torch.testing.assert_close(
        model.bm.quadratic_coef.grad,
        coupling_gradient - 0.25,
        **gradient_tolerances(dtype),
    )
    torch.testing.assert_close(
        model.bm.linear_bias.grad, bias_gradient - 0.5, **gradient_tolerances(dtype)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_bm_loss_retains_bias_factor_original_gradients_and_precision(dtype):
    """Finite controls retain lambda/2 on biases and detach encoder logits."""
    model = make_model(dtype, 2.5, 0.0, bias=(0.75, -1.25))
    logits = torch.zeros(2, 2, dtype=dtype, requires_grad=True)
    penalty, coupling_gradient, bias_gradient = original_l2_reference(model.bm, 0.2)

    loss = model.bm_loss(logits, bm_weight_decay=0.2)

    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert loss.dtype == expected_dtype
    assert loss.item() == pytest.approx(-0.375 + penalty, rel=2e-6)
    loss.backward()
    assert logits.grad is None
    torch.testing.assert_close(
        model.bm.quadratic_coef.grad, coupling_gradient - 0.25, **gradient_tolerances(dtype)
    )
    torch.testing.assert_close(
        model.bm.linear_bias.grad, bias_gradient - 0.5, **gradient_tolerances(dtype)
    )


def test_real_qvae_sgd_with_disabled_l2_and_native_bruteforce():
    """Real encoder/decoder updates remain finite when L2 is disabled."""
    torch.manual_seed(23)
    model = make_model(torch.float32, 1e20, 0.0, native=True)
    optimizer = torch.optim.SGD(
        list(model.encoder.parameters()) + list(model.decoder.parameters()), lr=1e-3
    )
    inputs = torch.tensor([[0.2, 0.4], [0.4, 0.2]])
    before = [parameter.detach().clone() for parameter in model.encoder.parameters()]

    for _ in range(3):
        model.zero_grad(set_to_none=True)
        reconstruction, posterior, _, _ = model(inputs)
        loss = model.loss(inputs, reconstruction, posterior)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        optimizer.step()
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())

    assert model.sampler.calls == 3
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.encoder.parameters())
    )


def test_real_regularized_bm_sgd_with_native_bruteforce():
    """Native negative phases and weighted L2 drive finite actual BM updates."""
    model = make_model(torch.float32, 1e20, 0.0, native=True)
    optimizer = torch.optim.SGD(model.bm.parameters(), lr=0.1)
    logits = torch.zeros(2, 2, requires_grad=True)
    before = model.bm.quadratic_coef.detach().clone()

    for _ in range(3):
        model.zero_grad(set_to_none=True)
        loss = model.bm_loss(logits, bm_weight_decay=1e-4)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is None
        assert all(torch.isfinite(parameter.grad).all() for parameter in model.bm.parameters())
        optimizer.step()
        assert all(torch.isfinite(parameter).all() for parameter in model.bm.parameters())

    assert model.sampler.calls == 3
    assert not torch.equal(before, model.bm.quadratic_coef)
