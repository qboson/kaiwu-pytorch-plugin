"""Regression tests for cancellation-free Bernoulli entropy in FactorialBernoulliUtil."""

import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import FactorialBernoulliUtil


@pytest.mark.parametrize("logit_val", [10.0, 20.0, 40.0])
def test_bernoulli_entropy_symmetry_and_accuracy_high_confidence(logit_val):
    """High-confidence +/- logits must yield symmetric, non-cancelled entropy and grads."""
    z32 = torch.tensor([-logit_val, logit_val], dtype=torch.float32, requires_grad=True)
    ent32 = FactorialBernoulliUtil(z32).entropy()
    g32 = torch.autograd.grad(ent32.sum(), z32)[0]

    z64 = z32.detach().double().requires_grad_(True)
    ent64 = FactorialBernoulliUtil(z64).entropy()
    g64 = torch.autograd.grad(ent64.sum(), z64)[0]

    assert torch.allclose(ent32[0], ent32[1], rtol=1e-5, atol=0.0)
    assert torch.allclose(ent32.double(), ent64, rtol=1e-5, atol=0.0)
    assert torch.allclose(g32[0], -g32[1], rtol=1e-5, atol=0.0)
    assert torch.allclose(g32.double(), g64, rtol=1e-5, atol=0.0)


def test_bernoulli_entropy_gradcheck():
    """Analytical/autograd derivative matches finite differences in float64."""
    z64 = torch.tensor([-5.0, -1.0, 0.0, 1.0, 5.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: FactorialBernoulliUtil(x).entropy(), (z64,)
    )
