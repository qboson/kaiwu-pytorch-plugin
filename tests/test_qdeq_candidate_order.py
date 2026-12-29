"""Candidate ranking when the quadratic expansion loses the residual gap."""

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig
from kaiwu.torch_plugin.quantum_ai import qdeq


class Pool:
    """Return a prescribed set of legal spin rows, with the auxiliary spin last."""

    def __init__(self, rows):
        self.rows = np.asarray(rows)
        self.calls = 0

    def solve(self, matrix):
        assert self.rows.shape[1] == len(matrix)
        self.calls += 1
        return self.rows


class Contraction(torch.nn.Module):
    """For input (1, 1), the sum is 2 and the unique fixed point is (2, 0)."""

    def forward(self, z, x):
        shift = (z[:, 0] - z[:, 1]) / 2 + 2.0**-28 * z[:, 1]
        return x + torch.stack((shift, -shift), dim=1)


@pytest.mark.parametrize("reverse", [False, True])
def test_fixed_point_is_independent_of_sampler_row_order(reverse):
    """Both optimizers return the same two candidates, ordered differently."""
    rows = [[-1, 1, 1], [-1, -1, 1]]
    pool = Pool(rows[::-1] if reverse else rows)
    config = QDEQConfig(
        num_basis=2, coeff_bits=1, coeff_range=math.sqrt(2), f_thres=1, f_eps=1e-9
    )
    model = QDEQ(Contraction(), pool, config)
    x = torch.ones(1, 2, dtype=torch.float64)
    # Choose (-1, +1) for the random direction, orthogonal to the residual.
    with patch.object(torch, "randint_like", return_value=x.new_tensor([[0, 1]])):
        output = model(x)
    torch.testing.assert_close(output, x.new_tensor([[2, 0]]), rtol=0, atol=2e-9)
    assert model.get_last_stats()["forward_residual"] < config.f_eps
    assert pool.calls == 1


@pytest.mark.parametrize("scale", [2.0**-10, 1.0, 2.0**20])
def test_small_nonzero_residual_is_not_a_tie(scale):
    """The exact zero beats a tiny nonzero residual, even with the gauge flipped."""
    delta = 2.0**-34
    residual = torch.tensor([scale, delta * scale], dtype=torch.float64)
    g_mat = torch.diag(torch.tensor([1.0, delta], dtype=torch.float64))
    config = QDEQConfig(num_basis=2, coeff_bits=1, coeff_range=math.sqrt(2))
    pool = Pool([[-1, 1, 1], [1, 1, -1]])
    coeff = qdeq._sample_coefficients(g_mat, residual, residual.norm().item(), pool, config)
    torch.testing.assert_close(residual + torch.from_numpy(coeff) @ g_mat,
                               torch.zeros_like(residual), rtol=0, atol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_equal_residuals_keep_first_sampler_row(sign):
    """A zero second direction leaves the two candidates exactly tied."""
    config = QDEQConfig(num_basis=2, coeff_bits=1, coeff_range=math.sqrt(2))
    g_mat = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    pool = Pool([[-1, sign, 1], [1, -sign, -1], [-1, -sign, 1]])
    coeff = qdeq._sample_coefficients(g_mat, g_mat[0], 1.0, pool, config)
    np.testing.assert_array_equal(coeff, [-1.0, sign])
