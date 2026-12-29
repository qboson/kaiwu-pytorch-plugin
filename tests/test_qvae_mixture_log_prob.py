"""Regression tests for log-space stability in MixtureGeneric.log_prob_per_var."""

import math
import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import MixtureGeneric


@pytest.mark.parametrize("beta", [200.0, 300.0, 500.0])
@pytest.mark.parametrize("sample_val", [0.1, 0.5, 0.9])
def test_mixture_log_prob_per_var_large_beta_finite_value_and_grad(beta, sample_val):
    """Large beta must not underflow to -inf or produce NaN gradients."""
    logits = torch.tensor([-1.5, 0.0, 1.5], dtype=torch.float32, requires_grad=True)
    samples = torch.full((2, 3), sample_val, dtype=torch.float32)

    lp = MixtureGeneric(logits, beta).log_prob_per_var(samples)
    assert torch.isfinite(lp).all()

    grad = torch.autograd.grad(lp.sum(), logits)[0]
    assert torch.isfinite(grad).all()

    # Exact closed-form check at logits == 0 and sample == 0.5
    if sample_val == 0.5:
        exact = math.log(beta) - beta * 0.5 - math.log1p(-math.exp(-beta))
        assert torch.allclose(
            lp[:, 1],
            torch.full((2,), exact, dtype=torch.float32),
            rtol=1e-4,
            atol=1e-4,
        )


def test_mixture_log_prob_per_var_matches_float64_reference():
    """float32 log_prob_per_var and its gradient match float64 reference."""
    logits32 = torch.tensor([-2.0, 0.5, 2.0], dtype=torch.float32, requires_grad=True)
    samples32 = torch.tensor([[0.2, 0.5, 0.8]], dtype=torch.float32)
    lp32 = MixtureGeneric(logits32, 100.0).log_prob_per_var(samples32)
    g32 = torch.autograd.grad(lp32.sum(), logits32)[0]

    logits64 = logits32.detach().double().requires_grad_(True)
    samples64 = samples32.double()
    lp64 = MixtureGeneric(logits64, 100.0).log_prob_per_var(samples64)
    g64 = torch.autograd.grad(lp64.sum(), logits64)[0]

    assert torch.allclose(lp32.double(), lp64, rtol=1e-5, atol=1e-5)
    assert torch.allclose(g32.double(), g64, rtol=1e-5, atol=1e-5)
