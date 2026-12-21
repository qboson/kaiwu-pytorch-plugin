"""Tests for dtype preservation and numerical stability in qvae_dist_util."""

import math
import unittest

import torch

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import (
    Exponential,
    FactorialBernoulliUtil,
    MixtureGeneric,
)


class TestQVAEDistUtil(unittest.TestCase):
    """Verify Exponential, FactorialBernoulliUtil, and MixtureGeneric behavior."""

    def test_reparameterize_preserves_dtype_and_gradients(self):
        """Bernoulli and mixture reparameterization match the input logit dtype."""
        torch.manual_seed(0)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            logits = torch.linspace(-1.0, 1.0, 8, dtype=dtype).view(2, 4)
            logits.requires_grad_()

            bernoulli_sample = FactorialBernoulliUtil(logits).reparameterize(
                is_training=False
            )
            self.assertEqual(bernoulli_sample.dtype, dtype)

            mixture = MixtureGeneric(logits, smoothing_dist_beta=2.0)
            zeta = mixture.reparameterize(is_training=True)
            self.assertEqual(zeta.dtype, dtype)
            self.assertTrue(torch.isfinite(zeta).all())

            # Simulate downstream decoder linear layer matching the model dtype.
            decoder = torch.nn.Linear(4, 3, dtype=dtype)
            out = decoder(zeta)
            self.assertEqual(out.dtype, dtype)
            out.sum().backward()
            self.assertIsNotNone(logits.grad)
            self.assertEqual(logits.grad.dtype, dtype)
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_small_beta_exponential_and_mixture_remain_finite(self):
        """Small beta avoids 1 - exp(-beta) cancellation and approaches Uniform(0, 1)."""
        torch.manual_seed(42)
        beta = 1e-8
        dist = Exponential(beta)
        zeta = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32)

        pdf = dist.pdf(zeta)
        cdf = dist.cdf(zeta)
        log_pdf = dist.log_pdf(zeta)
        samples = dist.sample((16,))

        self.assertTrue(torch.isfinite(pdf).all())
        self.assertTrue(torch.isfinite(cdf).all())
        self.assertTrue(torch.isfinite(log_pdf).all())
        self.assertTrue(torch.isfinite(samples).all())
        torch.testing.assert_close(pdf, torch.ones_like(zeta), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(cdf, zeta, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            log_pdf, torch.zeros_like(zeta), rtol=1e-5, atol=1e-5
        )
        self.assertTrue(((samples >= 0.0) & (samples <= 1.0)).all())

        logits = torch.zeros(4, 4, dtype=torch.float32, requires_grad=True)
        mixture = MixtureGeneric(logits, smoothing_dist_beta=beta)
        mixed = mixture.reparameterize(is_training=True)
        self.assertTrue(torch.isfinite(mixed).all())
        mixed.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_log_prob_per_var_avoids_underflow_in_log_domain(self):
        """Large beta and extreme logits remain finite and match exact log-domain math."""
        logit_val = -100.0
        beta_val = 120.0
        sample_val = 0.95

        logits = torch.tensor([[logit_val]], dtype=torch.float32, requires_grad=True)
        samples = torch.tensor([[sample_val]], dtype=torch.float32)
        mixture = MixtureGeneric(logits, smoothing_dist_beta=beta_val)

        log_prob = mixture.log_prob_per_var(samples)
        self.assertTrue(torch.isfinite(log_prob).all())

        # Reference calculation in Python float64 log domain.
        log_norm = math.log(-math.expm1(-beta_val))
        log_p0 = math.log(beta_val) - beta_val * sample_val - log_norm
        log_p1 = math.log(beta_val) - beta_val * (1.0 - sample_val) - log_norm
        log_q = -math.log1p(math.exp(-logit_val))
        log_1mq = -math.log1p(math.exp(logit_val))
        a = log_q + log_p1
        b = log_1mq + log_p0
        m = max(a, b)
        expected = m + math.log(math.exp(a - m) + math.exp(b - m))

        self.assertAlmostEqual(log_prob.item(), expected, places=4)
        log_prob.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
