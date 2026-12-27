# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``kaiwu.torch_plugin.quantum_ai.qvae_dist_util``."""

import math

import pytest
import torch
import torch.nn.functional as F

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import (
    DistUtil,
    Exponential,
    FactorialBernoulliUtil,
    MixtureGeneric,
    SmoothingDist,
    sigmoid_cross_entropy_with_logits,
)


class TestBaseInterfaces:
    """Verify abstract base classes raise NotImplementedError."""

    def test_smoothing_dist_methods_raise_not_implemented(self):
        dist = SmoothingDist()
        zeta = torch.tensor([0.2, 0.8])
        with pytest.raises(NotImplementedError):
            dist.pdf(zeta)
        with pytest.raises(NotImplementedError):
            dist.cdf(zeta)
        with pytest.raises(NotImplementedError):
            dist.sample((2, 3))
        with pytest.raises(NotImplementedError):
            dist.log_pdf(zeta)

    def test_dist_util_methods_raise_not_implemented(self):
        util = DistUtil()
        with pytest.raises(NotImplementedError):
            util.reparameterize(is_training=True)
        with pytest.raises(NotImplementedError):
            util.reparameterize(is_training=False)
        with pytest.raises(NotImplementedError):
            util.entropy()


class TestExponential:
    """Mathematical identities, bounds, and shape contracts for Exponential."""

    @pytest.mark.parametrize("beta", [0.5, 1.5, 5.0, 10.0])
    def test_pdf_integrates_to_one_and_matches_log_pdf(self, beta):
        dist = Exponential(beta)
        zeta = torch.linspace(0.0, 1.0, 2001)
        pdf = dist.pdf(zeta)
        log_pdf = dist.log_pdf(zeta)

        assert pdf.shape == zeta.shape
        assert log_pdf.shape == zeta.shape
        assert torch.all(pdf > 0.0)
        assert torch.all(torch.isfinite(pdf))
        assert torch.all(torch.isfinite(log_pdf))

        integral = torch.trapezoid(pdf, zeta)
        torch.testing.assert_close(integral, torch.tensor(1.0), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(log_pdf, torch.log(pdf), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("beta", [0.5, 2.0, 8.0])
    def test_cdf_bounds_endpoints_and_monotonicity(self, beta):
        dist = Exponential(beta)
        zeta = torch.linspace(0.0, 1.0, 101)
        cdf = dist.cdf(zeta)

        assert cdf.shape == zeta.shape
        assert torch.all(cdf >= 0.0)
        assert torch.all(cdf <= 1.0 + 1e-6)
        torch.testing.assert_close(cdf[0], torch.tensor(0.0), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(cdf[-1], torch.tensor(1.0), atol=1e-6, rtol=0.0)
        assert torch.all(cdf[1:] >= cdf[:-1])

    def test_cdf_derivative_matches_pdf(self):
        dist = Exponential(2.5)
        zeta = torch.linspace(0.05, 0.95, 20, requires_grad=True)
        cdf = dist.cdf(zeta)
        (grad,) = torch.autograd.grad(cdf.sum(), zeta)
        torch.testing.assert_close(grad, dist.pdf(zeta.detach()), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("shape", [(10,), (3, 4), (2, 3, 2)])
    def test_sample_shape_dtype_and_support(self, shape):
        torch.manual_seed(42)
        dist = Exponential(3.0)
        samples = dist.sample(shape)

        assert samples.shape == shape
        assert samples.dtype == torch.float32
        assert torch.all(torch.isfinite(samples))
        assert torch.all(samples >= 0.0)
        assert torch.all(samples <= 1.0 + 1e-6)

    def test_sample_empirical_mean_matches_analytical_mean(self):
        torch.manual_seed(1234)
        beta = 2.0
        dist = Exponential(beta)
        samples = dist.sample((50000,))

        # Analytical mean of truncated exponential on [0, 1]:
        # E[zeta] = 1 / beta - 1 / (exp(beta) - 1)
        expected_mean = (1.0 / beta) - 1.0 / (math.exp(beta) - 1.0)
        assert abs(samples.mean().item() - expected_mean) < 0.01

    def test_preserves_multidimensional_shapes(self):
        dist = Exponential(1.25)
        zeta = torch.rand(4, 5, 2)
        assert dist.pdf(zeta).shape == zeta.shape
        assert dist.cdf(zeta).shape == zeta.shape
        assert dist.log_pdf(zeta).shape == zeta.shape


class TestSigmoidCrossEntropyWithLogits:
    """Numerical accuracy checks including extreme logits."""

    def test_matches_torch_functional_on_extreme_logits(self):
        logits_vals = [-50.0, -20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0, 50.0]
        labels_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
        logits = torch.tensor(logits_vals, dtype=torch.float32).unsqueeze(1).expand(-1, len(labels_vals))
        labels = torch.tensor(labels_vals, dtype=torch.float32).unsqueeze(0).expand(len(logits_vals), -1)

        actual = sigmoid_cross_entropy_with_logits(logits, labels)
        expected = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")

        assert actual.shape == expected.shape
        assert torch.all(torch.isfinite(actual))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_gradient_matches_sigmoid_minus_labels(self):
        logits = torch.tensor([-50.0, -3.0, 0.0, 3.0, 50.0], dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([1.0, 0.2, 0.5, 0.8, 0.0], dtype=torch.float64)

        loss = sigmoid_cross_entropy_with_logits(logits, labels).sum()
        loss.backward()

        expected_grad = torch.sigmoid(logits.detach()) - labels
        torch.testing.assert_close(logits.grad, expected_grad, atol=1e-12, rtol=1e-12)


class TestFactorialBernoulliUtil:
    """Contract and analytical checks for FactorialBernoulliUtil."""

    def test_reparameterize_training_raises_not_implemented(self):
        util = FactorialBernoulliUtil(torch.zeros(2, 3))
        with pytest.raises(NotImplementedError):
            util.reparameterize(is_training=True)

    def test_reparameterize_eval_returns_binary_tensor_on_same_device(self):
        torch.manual_seed(7)
        logits = torch.tensor([[0.0, 1.0, -1.0], [50.0, -50.0, 0.5]])
        util = FactorialBernoulliUtil(logits)
        samples = util.reparameterize(is_training=False)

        assert samples.shape == logits.shape
        assert samples.device == logits.device
        assert samples.dtype == torch.float32
        assert torch.all((samples == 0.0) | (samples == 1.0))
        assert samples[1, 0].item() == 1.0
        assert samples[1, 1].item() == 0.0

    def test_reparameterize_eval_empirical_mean(self):
        torch.manual_seed(99)
        logits = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0]).expand(20000, -1)
        util = FactorialBernoulliUtil(logits)
        samples = util.reparameterize(is_training=False)
        expected_probs = torch.sigmoid(logits[0])
        torch.testing.assert_close(samples.mean(dim=0), expected_probs, atol=0.02, rtol=0.0)

    def test_entropy_matches_analytical_formula_and_is_non_negative(self):
        logits = torch.tensor([-50.0, -10.0, -2.0, 0.0, 2.0, 10.0, 50.0], dtype=torch.float64)
        util = FactorialBernoulliUtil(logits)
        ent = util.entropy()

        probs = torch.sigmoid(logits)
        eps = 1e-30
        analytical = -(
            probs * torch.log(probs.clamp_min(eps))
            + (1.0 - probs) * torch.log((1.0 - probs).clamp_min(eps))
        )

        assert ent.shape == logits.shape
        assert torch.all(torch.isfinite(ent))
        assert torch.all(ent >= -1e-12)
        torch.testing.assert_close(ent, analytical, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(ent[3], torch.tensor(math.log(2.0), dtype=torch.float64), atol=1e-12, rtol=0.0)
        assert ent[0].item() < 1e-10
        assert ent[-1].item() < 1e-10

    def test_log_prob_per_var_exact_values(self):
        logits = torch.tensor([[-50.0, 0.0, 2.0, 50.0], [1.5, -1.5, 0.0, -3.0]], dtype=torch.float64)
        samples = torch.tensor([[0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
        util = FactorialBernoulliUtil(logits)
        log_prob = util.log_prob_per_var(samples)

        expected = torch.where(samples == 1.0, F.logsigmoid(logits), F.logsigmoid(-logits))
        assert log_prob.shape == samples.shape
        assert torch.all(torch.isfinite(log_prob))
        assert torch.all(log_prob <= 0.0)
        torch.testing.assert_close(log_prob, expected, atol=1e-12, rtol=1e-12)


class TestMixtureGeneric:
    """Checks for MixtureGeneric reparameterization, gradients, log_prob, and log_ratio."""

    def test_class_attribute_and_smoothing_dist(self):
        dist = MixtureGeneric(torch.zeros(2, 3), smoothing_dist_beta=4.0)
        assert dist.num_param == 1
        assert isinstance(dist.smoothing_dist, Exponential)
        torch.testing.assert_close(dist.smoothing_dist.beta, torch.tensor(4.0))

    @pytest.mark.parametrize("is_training", [True, False])
    def test_reparameterize_bounds_shape_and_nonzero_gradients(self, is_training):
        torch.manual_seed(2025)
        logits = torch.tensor([[-1.5, 0.0, 1.5], [0.3, -0.7, 2.0]], requires_grad=True)
        dist = MixtureGeneric(logits, smoothing_dist_beta=3.0)

        samples = dist.reparameterize(is_training=is_training)
        assert samples.shape == logits.shape
        assert samples.device == logits.device
        assert torch.all(torch.isfinite(samples))
        assert torch.all(samples >= 0.0)
        assert torch.all(samples <= 1.0 + 1e-6)

        loss = samples.sum()
        loss.backward()

        assert logits.grad is not None
        assert logits.grad.shape == logits.shape
        assert torch.all(torch.isfinite(logits.grad))
        assert torch.all(logits.grad.abs() > 0.0)

    def test_reparameterize_gradient_matches_implicit_derivative(self):
        torch.manual_seed(11)
        logits = torch.tensor([0.2, -0.4, 1.1], requires_grad=True)
        beta = 2.5
        dist = MixtureGeneric(logits, smoothing_dist_beta=beta)

        zeta = dist.reparameterize(is_training=True)
        zeta.sum().backward()

        with torch.no_grad():
            q = torch.sigmoid(logits)
            sd = dist.smoothing_dist
            z_det = zeta.detach()
            pdf_0 = sd.pdf(z_det)
            pdf_1 = sd.pdf(1.0 - z_det)
            cdf_0 = sd.cdf(z_det)
            cdf_1 = 1.0 - sd.cdf(1.0 - z_det)
            expected_grad_q = (cdf_0 - cdf_1) / (q * pdf_1 + (1.0 - q) * pdf_0)
            expected_grad_logit = expected_grad_q * q * (1.0 - q)

        torch.testing.assert_close(logits.grad, expected_grad_logit, atol=1e-5, rtol=1e-5)

    def test_log_prob_per_var_exact_and_normalized(self):
        beta = 2.0
        logits = torch.tensor([-1.0, 0.0, 1.5])
        grid = torch.linspace(0.0, 1.0, 2001).unsqueeze(1).expand(-1, logits.numel())
        dist = MixtureGeneric(logits, smoothing_dist_beta=beta)

        log_prob = dist.log_prob_per_var(grid)
        assert log_prob.shape == grid.shape
        assert torch.all(torch.isfinite(log_prob))

        q = torch.sigmoid(logits)
        sd = Exponential(beta)
        expected = torch.log(q * sd.pdf(1.0 - grid) + (1.0 - q) * sd.pdf(grid))
        torch.testing.assert_close(log_prob, expected, atol=1e-5, rtol=1e-5)

        integral = torch.trapezoid(torch.exp(log_prob), grid, dim=0)
        torch.testing.assert_close(integral, torch.ones_like(logits), atol=1e-4, rtol=1e-4)

    def test_log_ratio_identity_and_antisymmetry(self):
        beta = 3.5
        dist = MixtureGeneric(torch.zeros(4), smoothing_dist_beta=beta)
        zeta = torch.tensor([0.1, 0.25, 0.5, 0.85])

        ratio = dist.log_ratio(zeta)
        ratio_flipped = dist.log_ratio(1.0 - zeta)

        # For Exponential(beta): log r(1 - zeta) - log r(zeta) = beta * (2 * zeta - 1)
        expected = beta * (2.0 * zeta - 1.0)
        torch.testing.assert_close(ratio, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ratio_flipped, -ratio, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dist.log_ratio(torch.tensor([0.5])), torch.tensor([0.0]), atol=1e-6, rtol=0.0)
