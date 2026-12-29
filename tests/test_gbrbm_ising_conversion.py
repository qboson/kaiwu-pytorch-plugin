"""Regression tests for GBRBM Ising conversion without dense diag allocation."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def _reference_gbrbm_ising(bm: GaussianBernoulliRestrictedBoltzmannMachine):
    """Original dense diag_precision formula used as numerical reference."""
    with torch.no_grad():
        linear_term = bm.quadratic_coef.t() @ (bm.mu / bm.var) + bm.linear_bias
        quadratic_term = (
            bm.quadratic_coef.t() @ torch.diag(1 / bm.var) @ bm.quadratic_coef
        )
        column_sums = torch.sum(quadratic_term, dim=0)
        num_nodes = bm.num_bernoulli
        ising_mat = torch.zeros(
            (num_nodes + 1, num_nodes + 1), device=bm.device, dtype=bm.dtype
        )
        ising_mat[:-1, :-1] = quadratic_term * 0.125
        ising_mat.fill_diagonal_(0)
        ising_linear = linear_term * 0.25 + column_sums * 0.125
        ising_mat[:num_nodes, -1] = ising_linear
        ising_mat[-1, :num_nodes] = ising_linear
        if ising_mat.dtype == torch.bfloat16:
            ising_mat = ising_mat.float()
        return ising_mat.cpu().numpy()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("is_visible_gaussian", [True, False])
def test_get_ising_matrix_matches_dense_diag_reference(dtype, is_visible_gaussian):
    """Broadcast inverse-variance conversion matches dense diag_precision."""
    torch.manual_seed(42)
    bm = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=12,
        num_hidden=7,
        is_visible_gaussian=is_visible_gaussian,
        dtype=dtype,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        bm.mu.normal_(0.0, 0.5)
        bm.log_var.uniform_(-1.5, 1.5)
        bm.quadratic_coef.normal_(0.0, 0.3)
        bm.linear_bias.normal_(0.0, 0.2)

    actual = bm.get_ising_matrix()
    expected = _reference_gbrbm_ising(bm)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.diag(actual), 0.0)
    np.testing.assert_allclose(actual, actual.T, rtol=1e-6, atol=1e-6)
    tol = 1e-2 if dtype == torch.bfloat16 else (1e-12 if dtype == torch.float64 else 1e-6)
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def test_get_ising_matrix_avoids_dense_diag_allocation():
    """_to_ising_matrix must not materialize an O(N_g^2) torch.diag matrix."""
    bm = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=32,
        num_hidden=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    with patch("torch.diag", side_effect=AssertionError("torch.diag must not be called")):
        ising_mat = bm.get_ising_matrix()

    assert ising_mat.shape == (9, 9)
    np.testing.assert_array_equal(np.diag(ising_mat), 0.0)


def test_get_ising_matrix_runs_under_no_grad():
    """_to_ising_matrix must not construct an autograd graph when grad is enabled."""
    bm = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=16,
        num_hidden=6,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    grad_enabled_during_var = []
    orig_var = type(bm).var.fget

    def _spy_var(self):
        grad_enabled_during_var.append(torch.is_grad_enabled())
        return orig_var(self)

    with patch.object(type(bm), "var", property(_spy_var)):
        with torch.enable_grad():
            bm.get_ising_matrix()

    assert grad_enabled_during_var, "expected var property to be read"
    assert all(not enabled for enabled in grad_enabled_during_var)


def test_get_ising_matrix_preserves_exact_marginal_energy_differences():
    """Marginal free energy F(h) differs from -s^T J s by a state-independent constant."""
    torch.manual_seed(7)
    bm = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=10,
        num_hidden=4,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        bm.mu.normal_()
        bm.log_var.uniform_(-1.0, 1.0)
        bm.quadratic_coef.normal_(0.0, 0.5)
        bm.linear_bias.normal_(0.0, 0.5)

    ising_mat = bm.get_ising_matrix()
    w = bm.quadratic_coef.detach()
    var = bm.var.detach()
    mu = bm.mu.detach()
    b = bm.linear_bias.detach()
    q_mat = w.t() @ (w / var.unsqueeze(1))
    lin = w.t() @ (mu / var) + b

    diffs = []
    for bits in range(1 << 4):
        h = torch.tensor([(bits >> j) & 1 for j in range(4)], dtype=torch.float64)
        s = np.array([2.0 * x - 1.0 for x in h.tolist()] + [1.0])
        free_energy = float(-(lin @ h) - 0.5 * (h @ q_mat @ h))
        ising_energy = float(-(s @ ising_mat @ s))
        diffs.append(free_energy - ising_energy)

    np.testing.assert_allclose(diffs, diffs[0], rtol=1e-12, atol=1e-12)
