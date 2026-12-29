"""Regression tests for FP16/BF16 residual norms and direction normalization in QDEQ."""

import math
import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qdeq import _residual_norms, _search_directions


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_residual_norms_low_precision_does_not_overflow(dtype):
    """Large finite FP16/BF16 residual vectors must produce finite norms."""
    res = torch.full((1024,), 300.0, dtype=dtype)
    f_val = torch.full((1024,), 300.0, dtype=dtype)
    abs_res, rel_res = _residual_norms(res, f_val)
    assert math.isfinite(abs_res)
    assert math.isfinite(rel_res)
    assert abs(rel_res - 1.0) < 1e-3


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_search_directions_zero_vector_low_precision_stays_finite(dtype):
    """Zero residual in FP16/BF16 must not produce 0/0 NaN after +1e-9 underflow."""
    zero = torch.zeros((4,), dtype=dtype)
    dirs = _search_directions(zero, [], [], [], num_basis=2)
    assert dirs.dtype == dtype
    assert torch.isfinite(dirs).all()
