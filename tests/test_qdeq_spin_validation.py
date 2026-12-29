"""Regression tests for validating finite +/-1 spins in QDEQ._sample_coefficients."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qdeq import QDEQConfig, _sample_coefficients


class _ConstantSampler:
    def __init__(self, value) -> None:
        self.value = value

    def solve(self, mat):
        return np.full((1, mat.shape[0]), self.value, dtype=float)


class _Rank3Sampler:
    def solve(self, mat):
        return np.ones((1, mat.shape[0], 1), dtype=float)


@pytest.mark.parametrize("bad_val", [0.0, 0.5, 2.0, float("nan"), float("inf")])
def test_sample_coefficients_rejects_non_spin_values(bad_val):
    """Finite non-+/-1 and non-finite sampler outputs must raise RuntimeError."""
    torch.manual_seed(0)
    G = torch.randn(4, 6)
    r = torch.randn(6)
    with pytest.raises(RuntimeError, match="finite -1/\\+1 spin values"):
        _sample_coefficients(
            G, r, float(r.norm()), _ConstantSampler(bad_val), QDEQConfig(num_basis=4, coeff_bits=3)
        )


def test_sample_coefficients_rejects_rank3_output():
    """Rank-3 sampler output must raise RuntimeError."""
    torch.manual_seed(0)
    G = torch.randn(4, 6)
    r = torch.randn(6)
    with pytest.raises(RuntimeError, match="1D or 2D spin array"):
        _sample_coefficients(
            G, r, float(r.norm()), _Rank3Sampler(), QDEQConfig(num_basis=4, coeff_bits=3)
        )
