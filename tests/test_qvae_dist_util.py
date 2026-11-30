# -*- coding: utf-8 -*-
"""Unit tests for QVAE distribution utilities in kaiwu.torch_plugin.qvae_dist_util."""

import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F

src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
sys.path.insert(0, src_root)

import kaiwu

# Extend namespace package __path__ so that local src is preferred
kaiwu.__path__ = list(kaiwu.__path__) + [os.path.join(src_root, "kaiwu")]

for module_name in list(sys.modules):
    if module_name == "kaiwu.torch_plugin" or module_name.startswith(
        "kaiwu.torch_plugin."
    ):
        del sys.modules[module_name]
if hasattr(kaiwu, "torch_plugin"):
    delattr(kaiwu, "torch_plugin")

from kaiwu.torch_plugin.qvae_dist_util import (
    DistUtil,
    Exponential,
    FactorialBernoulliUtil,
    MixtureGeneric,
    SmoothingDist,
    sigmoid_cross_entropy_with_logits,
)


class TestBaseInterfaces(unittest.TestCase):
    """Abstract base distribution interfaces should raise NotImplementedError."""

    def test_smoothing_dist_methods_raise(self):
        """SmoothingDist base methods must raise NotImplementedError."""
        base = SmoothingDist()
        zeta = torch.tensor([0.5])
        with self.assertRaises(NotImplementedError):
            base.pdf(zeta)
        with self.assertRaises(NotImplementedError):
            base.cdf(zeta)
        with self.assertRaises(NotImplementedError):
            base.sample((2,))
        with self.assertRaises(NotImplementedError):
            base.log_pdf(zeta)

    def test_dist_util_methods_raise(self):
        """DistUtil base methods must raise NotImplementedError."""
        base = DistUtil()
        with self.assertRaises(NotImplementedError):
            base.reparameterize(is_training=False)
        with self.assertRaises(NotImplementedError):
            base.entropy()


class TestExponentialSmoothingDist(unittest.TestCase):
    """Formula and sampling tests for Exponential smoothing distribution."""

    def setUp(self) -> None:
        self.beta = 2.5
        self.dist = Exponential(beta=self.beta)

    def test_pdf_log_pdf_and_normalization(self):
        """PDF should match exp(log_pdf) and integrate to 1 on [0, 1]."""
        grid = torch.linspace(0.0, 1.0, steps=2001)
        pdf_vals = self.dist.pdf(grid)
        log_pdf_vals = self.dist.log_pdf(grid)

        torch.testing.assert_close(torch.log(pdf_vals), log_pdf_vals, atol=1e-5, rtol=1e-5)
        integral = torch.trapz(pdf_vals, grid)
        torch.testing.assert_close(integral, torch.tensor(1.0), atol=1e-3, rtol=1e-3)

    def test_cdf_boundaries_and_monotonicity(self):
        """CDF should map 0 -> 0, 1 -> 1 and increase monotonically."""
        grid = torch.linspace(0.0, 1.0, steps=101)
        cdf_vals = self.dist.cdf(grid)

        torch.testing.assert_close(cdf_vals[0], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(cdf_vals[-1], torch.tensor(1.0), atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.all(cdf_vals[1:] >= cdf_vals[:-1]))

    def test_sample_range_shape_and_mean(self):
        """Samples should lie in [0, 1] and match the analytical mean."""
        torch.manual_seed(42)
        samples = self.dist.sample((50000,))

        self.assertEqual(samples.shape, (50000,))
        self.assertTrue(torch.all((samples >= 0.0) & (samples <= 1.0)))

        expected_mean = 1.0 / self.beta - 1.0 / (math.exp(self.beta) - 1.0)
        self.assertAlmostEqual(samples.mean().item(), expected_mean, delta=0.01)


class TestFactorialBernoulliAndCrossEntropy(unittest.TestCase):
    """Tests for sigmoid cross-entropy and FactorialBernoulliUtil."""

    def test_sigmoid_cross_entropy_matches_pytorch(self):
        """Helper should match PyTorch binary_cross_entropy_with_logits."""
        logits = torch.tensor([-5.0, -0.5, 0.0, 0.7, 6.0])
        labels = torch.tensor([0.0, 1.0, 0.5, 1.0, 0.0])

        actual = sigmoid_cross_entropy_with_logits(logits, labels)
        expected = F.binary_cross_entropy_with_logits(
            logits, labels, reduction="none"
        )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_bernoulli_reparameterize_modes(self):
        """Training mode raises NotImplementedError; eval mode returns binary samples."""
        logits = torch.tensor([[-20.0, 20.0], [20.0, -20.0]])
        util = FactorialBernoulliUtil(logits)

        with self.assertRaises(NotImplementedError):
            util.reparameterize(is_training=True)

        samples = util.reparameterize(is_training=False)
        expected = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        torch.testing.assert_close(samples, expected)

    def test_bernoulli_entropy_and_log_prob(self):
        """Entropy and log_prob_per_var should match analytical Bernoulli formulas."""
        logits = torch.tensor([[0.0, 1.2], [-0.8, 0.5]])
        util = FactorialBernoulliUtil(logits)

        probs = torch.sigmoid(logits)
        expected_entropy = -(
            probs * torch.log(probs) + (1.0 - probs) * torch.log(1.0 - probs)
        )
        torch.testing.assert_close(util.entropy(), expected_entropy, atol=1e-5, rtol=1e-5)
        self.assertAlmostEqual(util.entropy()[0, 0].item(), math.log(2.0), places=5)

        samples = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        expected_log_prob = (
            samples * torch.log(probs) + (1.0 - samples) * torch.log(1.0 - probs)
        )
        torch.testing.assert_close(
            util.log_prob_per_var(samples), expected_log_prob, atol=1e-5, rtol=1e-5
        )


class TestMixtureGeneric(unittest.TestCase):
    """Tests for MixtureGeneric sampling, implicit gradients, log_prob, and log_ratio."""

    def test_reparameterize_bounds_and_implicit_gradient_flow(self):
        """Reparameterized samples should lie in [0, 1] and backprop to logits."""
        torch.manual_seed(0)
        logits = torch.tensor([[0.2, -0.5, 1.1]], requires_grad=True)
        mixture = MixtureGeneric(logits, smoothing_dist_beta=3.0)

        zeta = mixture.reparameterize(is_training=True)
        self.assertEqual(zeta.shape, logits.shape)
        self.assertTrue(torch.all((zeta >= 0.0) & (zeta <= 1.0)))

        zeta.sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.all(torch.isfinite(logits.grad)))
        self.assertTrue(torch.all(logits.grad > 0.0))

    def test_log_prob_per_var_normalizes_over_unit_interval(self):
        """Mixture density exp(log_prob_per_var) should integrate to 1 on [0, 1]."""
        logits = torch.tensor([[0.7]])
        mixture = MixtureGeneric(logits, smoothing_dist_beta=4.0)
        grid = torch.linspace(0.0, 1.0, steps=2001).unsqueeze(1)

        log_probs = mixture.log_prob_per_var(grid).squeeze(1)
        integral = torch.trapz(torch.exp(log_probs), grid.squeeze(1))
        torch.testing.assert_close(integral, torch.tensor(1.0), atol=1e-3, rtol=1e-3)

    def test_log_ratio_antisymmetry_and_midpoint(self):
        """log_ratio(1 - zeta) should equal -log_ratio(zeta) and vanish at 0.5."""
        logits = torch.zeros((1, 3))
        mixture = MixtureGeneric(logits, smoothing_dist_beta=5.0)
        zeta = torch.tensor([[0.1, 0.5, 0.8]])

        ratio = mixture.log_ratio(zeta)
        ratio_flipped = mixture.log_ratio(1.0 - zeta)

        torch.testing.assert_close(ratio, -ratio_flipped, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ratio[0, 1], torch.tensor(0.0), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()