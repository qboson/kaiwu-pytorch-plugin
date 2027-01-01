# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the [0, 1] support of Exponential smoothing (Issue #725)."""

import math

import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import Exponential, MixtureGeneric


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.5, 10.0])
def test_exponential_cdf_respects_unit_interval_support(beta):
    """CDF must equal 0 for zeta < 0, 1 for zeta > 1, and match closed form on [0, 1]."""
    dist = Exponential(beta)
    zeta = torch.tensor([-100.0, -0.5, -1e-6, 0.0, 0.25, 0.5, 1.0, 1.0 + 1e-6, 1.5, 100.0])
    actual = dist.cdf(zeta)

    assert torch.all(actual[:4] == 0.0)
    assert torch.all(actual[6:] == 1.0)
    assert torch.all((actual >= 0.0) & (actual <= 1.0))

    in_support = torch.tensor([0.0, 0.25, 0.5, 1.0])
    expected_in = (1.0 - torch.exp(-beta * in_support)) / (1.0 - math.exp(-beta))
    torch.testing.assert_close(actual[3:7], expected_in)


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.5, 10.0])
def test_exponential_pdf_is_zero_outside_unit_interval(beta):
    """PDF must vanish outside [0, 1] and remain exact on [0, 1] including endpoints."""
    dist = Exponential(beta)
    zeta = torch.tensor([-100.0, -0.5, -1e-6, 0.0, 0.25, 0.5, 1.0, 1.0 + 1e-6, 1.5, 100.0])
    actual = dist.pdf(zeta)

    assert torch.all(actual[:3] == 0.0)
    assert torch.all(actual[7:] == 0.0)
    assert torch.isfinite(actual).all()

    in_support = torch.tensor([0.0, 0.25, 0.5, 1.0])
    expected_in = beta * torch.exp(-beta * in_support) / (1.0 - math.exp(-beta))
    torch.testing.assert_close(actual[3:7], expected_in)


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.5, 10.0])
def test_exponential_log_pdf_is_neg_inf_outside_unit_interval(beta):
    """log_pdf must be -inf outside [0, 1] and match log(pdf) everywhere."""
    dist = Exponential(beta)
    zeta = torch.tensor([-100.0, -0.5, -1e-6, 0.0, 0.25, 0.5, 1.0, 1.0 + 1e-6, 1.5, 100.0])
    actual = dist.log_pdf(zeta)

    assert torch.all(actual[:3] == float("-inf"))
    assert torch.all(actual[7:] == float("-inf"))

    in_support = torch.tensor([0.0, 0.25, 0.5, 1.0])
    expected_in = math.log(beta) - beta * in_support - math.log(1.0 - math.exp(-beta))
    torch.testing.assert_close(actual[3:7], expected_in)
    torch.testing.assert_close(torch.exp(actual), dist.pdf(zeta))


def test_exponential_handles_infinities_and_preserves_nan():
    """+/-inf inputs follow support semantics while NaN inputs remain NaN."""
    dist = Exponential(2.0)
    zeta = torch.tensor([float("-inf"), float("inf"), float("nan")])

    cdf_vals = dist.cdf(zeta)
    pdf_vals = dist.pdf(zeta)
    log_pdf_vals = dist.log_pdf(zeta)

    assert cdf_vals[0].item() == 0.0
    assert cdf_vals[1].item() == 1.0
    assert torch.isnan(cdf_vals[2])

    assert pdf_vals[0].item() == 0.0
    assert pdf_vals[1].item() == 0.0
    assert torch.isnan(pdf_vals[2])

    assert log_pdf_vals[0].item() == float("-inf")
    assert log_pdf_vals[1].item() == float("-inf")
    assert torch.isnan(log_pdf_vals[2])


def test_exponential_out_of_support_gradients_are_finite_zero():
    """Extreme out-of-support values must not overflow or produce NaN gradients."""
    dist = Exponential(2.0)
    zeta = torch.tensor([-1e6, -0.5, 0.5, 1.5, 1e6], requires_grad=True)

    pdf_loss = dist.pdf(zeta).sum()
    pdf_grad = torch.autograd.grad(pdf_loss, zeta)[0]
    assert torch.isfinite(pdf_grad).all()
    assert pdf_grad[0].item() == 0.0
    assert pdf_grad[1].item() == 0.0
    assert pdf_grad[3].item() == 0.0
    assert pdf_grad[4].item() == 0.0
    assert pdf_grad[2].item() < 0.0

    cdf_loss = dist.cdf(zeta).sum()
    cdf_grad = torch.autograd.grad(cdf_loss, zeta)[0]
    assert torch.isfinite(cdf_grad).all()
    assert cdf_grad[0].item() == 0.0
    assert cdf_grad[1].item() == 0.0
    assert cdf_grad[3].item() == 0.0
    assert cdf_grad[4].item() == 0.0
    assert cdf_grad[2].item() > 0.0


def test_exponential_preserves_shape_and_float64_dtype():
    """Support clamping must preserve multi-dimensional tensor shapes and float64 dtype."""
    dist = Exponential(1.5)
    zeta = torch.tensor([[-0.2, 0.0, 0.4], [0.8, 1.0, 1.3]], dtype=torch.float64)

    cdf_vals = dist.cdf(zeta)
    pdf_vals = dist.pdf(zeta)
    log_pdf_vals = dist.log_pdf(zeta)

    assert cdf_vals.shape == zeta.shape and cdf_vals.dtype == torch.float64
    assert pdf_vals.shape == zeta.shape and pdf_vals.dtype == torch.float64
    assert log_pdf_vals.shape == zeta.shape and log_pdf_vals.dtype == torch.float64
    assert cdf_vals[0, 0].item() == 0.0
    assert cdf_vals[1, 2].item() == 1.0
    assert pdf_vals[0, 0].item() == 0.0
    assert pdf_vals[1, 2].item() == 0.0
    assert log_pdf_vals[0, 0].item() == float("-inf")
    assert log_pdf_vals[1, 2].item() == float("-inf")


def test_mixture_log_prob_and_reparameterize_with_unit_support():
    """Out-of-support samples have -inf mixture log-prob; reparameterize stays in [0, 1]."""
    logits = torch.tensor([[0.2, -0.4], [0.5, 0.1]], requires_grad=True)
    mixture = MixtureGeneric(logits, smoothing_dist_beta=2.0)

    out_of_support = torch.tensor([[-0.5, 1.5], [-10.0, 2.0]])
    log_probs = mixture.log_prob_per_var(out_of_support)
    assert torch.all(log_probs == float("-inf"))

    torch.manual_seed(0)
    zeta = mixture.reparameterize(is_training=True)
    assert torch.all((zeta >= 0.0) & (zeta <= 1.0))
    assert torch.isfinite(zeta).all()
    zeta.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_exponential_accepts_scalar_and_integer_inputs():
    """Python floats and integer tensors outside [0, 1] follow unit-interval support."""
    dist = Exponential(1.0)
    assert dist.cdf(-0.5).item() == 0.0
    assert dist.cdf(1.5).item() == 1.0
    assert dist.pdf(-0.5).item() == 0.0
    assert dist.pdf(1.5).item() == 0.0
    assert dist.log_pdf(-0.5).item() == float("-inf")
    assert dist.log_pdf(1.5).item() == float("-inf")

    int_zeta = torch.tensor([-1, 0, 1, 2])
    torch.testing.assert_close(dist.cdf(int_zeta), torch.tensor([0.0, 0.0, 1.0, 1.0]))
    pdf_vals = dist.pdf(int_zeta)
    assert pdf_vals[0].item() == 0.0 and pdf_vals[3].item() == 0.0
    assert pdf_vals[1].item() > 0.0 and pdf_vals[2].item() > 0.0
    log_pdf_vals = dist.log_pdf(int_zeta)
    assert log_pdf_vals[0].item() == float("-inf")
    assert log_pdf_vals[3].item() == float("-inf")
    assert torch.isfinite(log_pdf_vals[1:3]).all()
