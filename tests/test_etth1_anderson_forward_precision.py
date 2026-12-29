"""Low-precision ETTh1 forward states need a supported Anderson solve dtype."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn


@pytest.fixture
def common():
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("forward_precision", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_forward_mixing_keeps_state_dtype(common, dtype):
    solver = common.AndersonDEQ(nn.Identity(), common.build_config())
    z0 = torch.zeros(2, 3, dtype=dtype)
    target = torch.tensor([[1, 2, 3], [-1, 0, 2]], dtype=dtype)
    seen = []

    def contract(z):
        seen.append(z.dtype)
        return z * 0.25 + target * 0.75

    result, stats = solver.solve_fixed_point(contract, z0)
    assert result.dtype == dtype
    assert set(seen) == {dtype}
    assert stats["nstep"] > 0
    assert stats["residual"] < 0.04
    torch.testing.assert_close(result, target, atol=0.02, rtol=0)


def test_large_half_residuals_do_not_overflow_the_gram_matrix(common):
    solver = common.AndersonDEQ(nn.Identity(), common.build_config())
    z0 = torch.zeros(1, 3, dtype=torch.float16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result, _ = solver.solve_fixed_point(lambda z: torch.full_like(z, 512), z0)
    torch.testing.assert_close(result, torch.full_like(z0, 512), rtol=0, atol=1)


def test_relative_stop_uses_finite_norms_for_half_states(common):
    config = common.build_config()
    config.f_thres = 3
    solver = common.AndersonDEQ(nn.Identity(), config)
    z0 = torch.zeros(1, 8, dtype=torch.float16)

    def contract(z):
        return torch.where(z < 10000, z * 0.25 + 20000, z * 0.5 + 17500)

    result, stats = solver.solve_fixed_point(contract, z0)
    mapped = contract(result).float()
    expected = (mapped - result.float()).norm() / mapped.norm()
    assert expected.item() > config.f_eps
    assert stats["residual"] == pytest.approx(expected.item())
