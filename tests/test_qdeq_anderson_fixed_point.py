"""Regression tests for AndersonDEQ initial-iterate tracking and empty evaluation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import QDEQConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_etth1_common():
    path = REPO_ROOT / "example" / "qdeq" / "simple" / "etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_common_test_mod", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _IdentityLayer(torch.nn.Module):
    def forward(self, z, x):
        return z


def test_anderson_deq_returns_immediately_when_z0_is_fixed_point() -> None:
    """When z0 already satisfies residual < f_eps, return at step 0 without solving."""
    mod = _load_etth1_common()
    cfg = QDEQConfig(f_thres=10, f_eps=1e-4, anderson_lam=0.0, stop_mode="abs")
    deq = mod.AndersonDEQ(_IdentityLayer(), cfg)

    calls = 0

    def func(z: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return z.clone()

    z0 = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float32)
    z_star, info = deq.solve_fixed_point(func, z0)

    assert calls == 1
    assert info["nstep"] == 0
    assert info["residual"] == pytest.approx(0.0)
    assert torch.allclose(z_star, z0)


def test_anderson_deq_returns_at_step_one_when_first_iterate_converges() -> None:
    """When f(z0) is an exact fixed point, return at step 1 without Anderson solve."""
    mod = _load_etth1_common()
    cfg = QDEQConfig(f_thres=10, f_eps=1e-4, anderson_lam=0.0, stop_mode="abs")
    deq = mod.AndersonDEQ(_IdentityLayer(), cfg)

    target = torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32)
    calls = 0

    def func(z: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return target.clone()

    z0 = torch.zeros_like(target)
    z_star, info = deq.solve_fixed_point(func, z0)

    assert calls == 2
    assert info["nstep"] == 1
    assert info["residual"] == pytest.approx(0.0)
    assert torch.allclose(z_star, target)


def test_anderson_deq_keeps_best_initial_iterate_when_extrapolation_overshoots() -> None:
    """An overshooting Anderson iterate must not overwrite a better initial iterate."""
    mod = _load_etth1_common()
    cfg = QDEQConfig(f_thres=3, f_eps=1e-6, anderson_m=2, anderson_lam=1e-4, stop_mode="abs")
    deq = mod.AndersonDEQ(_IdentityLayer(), cfg)

    # First two evaluations have small residuals; the third (Anderson step) overshoots.
    z0 = torch.tensor([[0.0]], dtype=torch.float32)

    def func(z: torch.Tensor) -> torch.Tensor:
        val = float(z.item())
        if abs(val) < 1e-6:
            return torch.tensor([[0.1]], dtype=torch.float32)  # res0 = 0.1
        if abs(val - 0.1) < 1e-6:
            return torch.tensor([[0.15]], dtype=torch.float32)  # res1 = 0.05
        # Any extrapolated point overshoots badly.
        return z + 10.0

    z_star, info = deq.solve_fixed_point(func, z0)

    assert info["residual"] == pytest.approx(0.05, abs=1e-6)
    assert torch.allclose(z_star, torch.tensor([[0.1]], dtype=torch.float32))


def test_anderson_deq_converges_on_contractive_map() -> None:
    """Standard contractive linear map converges to the exact fixed point."""
    mod = _load_etth1_common()
    cfg = QDEQConfig(f_thres=12, f_eps=1e-5, anderson_m=4, anderson_lam=1e-6, stop_mode="rel")
    deq = mod.AndersonDEQ(_IdentityLayer(), cfg)

    z0 = torch.zeros((2, 4), dtype=torch.float32)
    z_star, info = deq.solve_fixed_point(lambda z: 0.5 * z + 1.0, z0)

    assert info["residual"] < cfg.f_eps
    assert torch.allclose(z_star, torch.full_like(z0, 2.0), atol=1e-4)


def test_evaluate_rejects_empty_loader() -> None:
    """evaluate() should raise ValueError rather than ZeroDivisionError on empty loaders."""
    mod = _load_etth1_common()
    model = mod.DEQForecaster(seq_len=4, pred_len=2, sampler=None, config=mod.build_config(), d_model=8, n_heads=2, d_ff=16)
    empty_loader = DataLoader(
        TensorDataset(torch.empty((0, 4, 3)), torch.empty((0, 2, 3))),
        batch_size=2,
    )
    with pytest.raises(ValueError, match="Evaluation loader yielded no samples"):
        mod.evaluate(model, empty_loader)
