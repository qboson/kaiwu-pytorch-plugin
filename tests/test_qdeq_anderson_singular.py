"""Regression tests for singular bordered systems in QDEQ._anderson_solver."""

import torch

from kaiwu.torch_plugin.quantum_ai.qdeq import QDEQConfig, _anderson_solver


def test_anderson_solver_handles_singular_system_with_zero_lam():
    """Identity map with anderson_lam=0.0 must not raise _LinAlgError."""
    cfg = QDEQConfig(anderson_lam=0.0, anderson_m=4, stop_mode="abs")
    sol, stats = _anderson_solver(lambda z: z, torch.zeros(1, 2), cfg, 5, 1e-3)
    assert torch.isfinite(sol).all()
    assert stats["residual"] == 0.0
