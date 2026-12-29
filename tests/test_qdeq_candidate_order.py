"""Candidate ranking when the quadratic expansion loses the residual gap."""

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig
from kaiwu.torch_plugin.quantum_ai.qdeq import _sample_coefficients


class Pool:
    """Return a prescribed set of legal spin rows, with the auxiliary spin last."""

    def __init__(self, rows):
        self.rows = np.asarray(rows)
        self.calls = 0

    def assert_called_once(self):
        """The extra comparison must not request another sampler run."""
        assert self.calls == 1

    def solve(self, matrix):
        """Check the auxiliary column and return the prescribed rows."""
        assert self.rows.shape[1] == len(matrix)
        self.calls += 1
        return self.rows


class Contraction(torch.nn.Module):
    """For input (1, 1), the sum is 2 and the unique fixed point is (2, 0)."""

    def forward(self, z, x):
        """Move the two coordinates in opposite directions."""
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
    pool.assert_called_once()


@pytest.mark.parametrize("scale", [2.0**-10, 1.0, 2.0**20])
def test_small_nonzero_residual_is_not_a_tie(scale):
    """The exact zero beats a tiny nonzero residual, even with the gauge flipped."""
    delta = 2.0**-34
    residual = torch.tensor([scale, delta * scale], dtype=torch.float64)
    g_mat = torch.diag(torch.tensor([1.0, delta], dtype=torch.float64))
    config = QDEQConfig(num_basis=2, coeff_bits=1, coeff_range=math.sqrt(2))
    pool = Pool([[-1, 1, 1], [1, 1, -1]])
    coeff = _sample_coefficients(g_mat, residual, residual.norm().item(), pool, config)
    torch.testing.assert_close(residual + torch.from_numpy(coeff) @ g_mat,
                               torch.zeros_like(residual), rtol=0, atol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_equal_residuals_keep_first_sampler_row(sign):
    """A zero second direction leaves the two candidates exactly tied."""
    config = QDEQConfig(num_basis=2, coeff_bits=1, coeff_range=math.sqrt(2))
    g_mat = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    pool = Pool([[-1, sign, 1], [1, -sign, -1], [-1, -sign, 1]])
    coeff = _sample_coefficients(g_mat, g_mat[0], 1.0, pool, config)
    np.testing.assert_array_equal(coeff, [-1.0, sign])


def test_winner_after_first_residual_block():
    """The last of 256 distinct rows is the only exact cancellation."""
    width = 9
    residual = torch.zeros(8192, dtype=torch.float64)
    residual[0] = 1
    residual[1:width] = 2.0**-32
    g_mat = residual.new_zeros(width, residual.numel())
    g_mat[:, :width] = torch.diag(residual[:width])
    # The leading sign cancels the unit component. Count down to all minus
    # signs so that the first 128-row block cannot contain the optimum.
    rows = np.ones((256, width + 1), dtype=np.int8)
    rows[:, 0] = -1
    bits = np.arange(255, -1, -1)[:, None] >> np.arange(width - 1)
    rows[:, 1:width] = 2 * (bits & 1) - 1
    pool = Pool(rows)
    config = QDEQConfig(num_basis=width, coeff_bits=1, coeff_range=math.sqrt(width))
    coeff = _sample_coefficients(g_mat, residual, 1.0, pool, config)
    np.testing.assert_array_equal(coeff, -np.ones(width))
    pool.assert_called_once()


class SharedResidual(torch.nn.Module):
    """An affine contraction with a common residual along (1, 1)."""

    def forward(self, z, x):
        """Mix the sum and first coordinate."""
        mean = (z[:, 0] + z[:, 1]) / 2
        gap = z[:, 0] * 2.0**-28
        return z + x - mean[:, None] / 8 + torch.stack((-gap, gap), dim=1)


@pytest.mark.parametrize("reverse", [False, True])
def test_common_residual_does_not_hide_smaller_step(reverse):
    """Resolve a strict difference hidden by a large common residual."""
    # The two steps (0, 2) and (2, 0) leave squared residuals of
    # 49/32 and 49/32 + 2**-53 respectively. The norms round to a tie.
    rows = [[-1, -1, 1], [-1, 1, 1]]
    sampler = Pool(rows[::-1] if reverse else rows)
    config = QDEQConfig(
        num_basis=2, coeff_bits=1, coeff_range=math.sqrt(2) + 1e-9,
        f_thres=1, fd_eps=1.0, stop_mode="abs",
    )
    x = torch.ones(1, 2, dtype=torch.float64)
    with patch.object(torch, "randint_like", return_value=x.new_tensor([[0, 1]])):
        output = QDEQ(SharedResidual(), sampler, config)(x)
    torch.testing.assert_close(output, x.new_tensor([[0.875, 2.875]]), rtol=0, atol=1e-12)
    sampler.assert_called_once()


class SparseCoupling(torch.nn.Module):
    """Contraction whose two residual directions overlap in one coordinate."""

    def forward(self, z, x):
        """Couple the third coordinate weakly to the first two."""
        shift = (-z[:, 0] + z[:, 1] + z[:, 2] + z[:, 3]) / 4
        third = (1 - 2.0**-23) * shift + 2.0**-33 * (z[:, 0] + z[:, 1])
        return x + torch.stack((-shift, shift, third, z[:, 3] * 0), dim=1)


@pytest.mark.parametrize("reverse", [False, True])
def test_sparse_overlap_selects_the_same_training_step(reverse):
    """A strict difference in one coordinate determines the update sign."""
    rows = [[-1, -1, 1], [-1, 1, 1]]
    sampler = Pool(rows[::-1] if reverse else rows)
    config = QDEQConfig(
        num_basis=2, coeff_bits=1, coeff_range=0.5, fd_eps=1.0, f_thres=1, stop_mode="abs"
    )
    scale = torch.tensor(1.0, requires_grad=True)
    x = scale * torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    # Only G[0, 2] and G[1, 2] overlap. Both are negative, so opposite
    # coefficient signs reduce the squared residual, even when norms tie.
    with patch.object(torch, "randint_like", return_value=x.new_tensor([[0, 1, 1, 1]])):
        output = QDEQ(SparseCoupling(), sampler, config)(x)
    (output[0, 0] - 0.875).square().backward()
    torch.testing.assert_close(output[0, 0], x.new_tensor(0.75))
    assert scale.grad < 0
    sampler.assert_called_once()
