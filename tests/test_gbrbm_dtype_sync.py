"""Regression tests for GBRBM dtype synchronization across module conversions."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine as GBRBM


class DummySampler:
    """Deterministic Ising sampler for GBRBM sampling checks."""

    def solve(self, ising_mat):
        return np.ones((2, ising_mat.shape[0]), dtype=np.float32)


def _model(dtype=torch.float32):
    return GBRBM(
        num_visible=2,
        num_hidden=2,
        dtype=dtype,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize(
    "method,dtype",
    [
        ("double", torch.float64),
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_dtype_convenience_methods_sync_metadata_and_sampling(method, dtype):
    """Convenience dtype casts must keep GBRBM.dtype synced with parameters."""
    bm = _model(dtype=torch.float32)
    assert getattr(bm, method)() is bm
    assert bm.dtype == dtype
    assert bm.device == torch.device("cpu")
    assert all(param.dtype == dtype for param in bm.parameters())

    s_gaussian = torch.randn(3, 2, dtype=dtype)
    inferred_g = bm.infer_from_gaussian(s_gaussian, binarize=False)
    assert inferred_g.dtype == dtype
    assert bm(inferred_g).dtype == dtype

    s_bernoulli = torch.ones(3, 2, dtype=dtype)
    inferred_b = bm.infer_from_bernoulli(s_bernoulli, no_random=True)
    assert inferred_b.dtype == dtype
    assert bm(inferred_b).dtype == dtype

    sampled = bm.sample(DummySampler())
    assert sampled.dtype == dtype
    assert bm(sampled).dtype == dtype

    gibbs = bm.gibbs_sample(n_step=2, n_sample=2)
    assert gibbs.dtype == dtype
    assert bm(gibbs).dtype == dtype


def test_float_downgrade_from_float64_keeps_sampling_usable():
    """Converting a float64 GBRBM down to float32 must not crash sampling."""
    bm = _model(dtype=torch.float64)
    assert bm.float() is bm
    assert bm.dtype == torch.float32
    assert all(param.dtype == torch.float32 for param in bm.parameters())

    gibbs = bm.gibbs_sample(n_step=2, n_sample=2)
    sampled = bm.sample(DummySampler())
    assert gibbs.dtype == torch.float32
    assert sampled.dtype == torch.float32
    assert bm(gibbs).dtype == torch.float32
    assert bm(sampled).dtype == torch.float32


@pytest.mark.parametrize("target_dtype", [torch.float64, torch.float32])
def test_parent_module_conversion_syncs_child_gbrbm_dtype(target_dtype):
    """Parent nn.Module.to(dtype=...) must synchronize a nested GBRBM's dtype."""
    initial_dtype = torch.float32 if target_dtype == torch.float64 else torch.float64
    bm = _model(dtype=initial_dtype)
    parent = nn.ModuleList([bm])

    assert parent.to(dtype=target_dtype) is parent
    assert bm.dtype == target_dtype
    assert bm.mu.dtype == target_dtype

    sampled = bm.sample(DummySampler())
    assert sampled.dtype == target_dtype
    assert bm(sampled).dtype == target_dtype


def test_double_conversion_preserves_float64_ising_matrix_precision():
    """get_ising_matrix() must emit float64 values after .double() conversion."""
    bm = _model(dtype=torch.float32).double()
    with torch.no_grad():
        bm.mu.copy_(torch.tensor([0.1234567890123, -0.9876543210987], dtype=torch.float64))
        bm.log_var.zero_()
        bm.quadratic_coef.copy_(
            torch.tensor([[0.1111111111111, -0.2222222222222], [0.3333333333333, 0.4444444444444]], dtype=torch.float64)
        )
        bm.linear_bias.copy_(torch.tensor([0.5555555555555, -0.6666666666666], dtype=torch.float64))

    ising_mat = bm.get_ising_matrix()
    assert ising_mat.dtype == np.float64

    linear_term = bm.quadratic_coef.t() @ (bm.mu / bm.var) + bm.linear_bias
    quadratic_term = bm.quadratic_coef.t() @ bm.diag_precision @ bm.quadratic_coef
    expected_linear = (linear_term * 0.25 + quadratic_term.sum(dim=0) * 0.125).detach().numpy()
    np.testing.assert_allclose(ising_mat[:-1, -1], expected_linear, rtol=0.0, atol=1e-14)
