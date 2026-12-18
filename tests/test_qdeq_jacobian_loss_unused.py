"""Regression tests for QDEQ.jacobian_loss with unused z_star or non-grad outputs."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class _DummySampler:
    """Minimal deterministic Ising sampler for QDEQ forward passes."""

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return an all-ones spin row matching the Ising matrix width."""
        return np.ones((1, ising_mat.shape[0]), dtype=np.float64)


class _InputOnlyLayer(nn.Module):
    """Layer whose output depends on x and parameters, but not on z."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(dim, dtype=torch.float64) * 0.5)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Ignore z and project x."""
        _ = z
        return self.proj(x)


class _DetachedLayer(nn.Module):
    """Layer returning a detached tensor with requires_grad=False."""

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return a detached copy of x."""
        _ = z
        return x.detach().clone()


def test_qdeq_forward_and_backward_with_unused_z_and_jacobian_loss() -> None:
    """Training with jac_loss_vecs > 0 succeeds when layer(z, x) ignores z."""
    layer = _InputOnlyLayer(dim=4)
    deq = QDEQ(
        layer,
        _DummySampler(),
        QDEQConfig(f_thres=3, b_thres=10, jac_loss_vecs=2),
    )
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)

    out = deq(x)
    assert deq.last_jac_loss is not None
    assert deq.last_jac_loss.shape == ()
    assert deq.last_jac_loss.dtype == out.dtype
    assert deq.last_jac_loss.item() == 0.0

    (out.sum() + deq.last_jac_loss).backward()
    expected_x_grad = torch.ones_like(x) @ layer.proj.weight.detach()
    torch.testing.assert_close(x.grad, expected_x_grad)
    assert layer.proj.weight.grad is not None


def test_qdeq_forward_with_detached_layer_and_jacobian_loss() -> None:
    """Training with jac_loss_vecs > 0 returns a zero penalty when new_z has no grad."""
    deq = QDEQ(
        _DetachedLayer(),
        _DummySampler(),
        QDEQConfig(f_thres=2, jac_loss_vecs=2),
    )
    x = torch.randn(2, 4, dtype=torch.float64)

    out = deq(x)
    assert not out.requires_grad
    assert deq.last_jac_loss is not None
    assert deq.last_jac_loss.shape == ()
    assert deq.last_jac_loss.dtype == out.dtype
    assert deq.last_jac_loss.item() == 0.0


def test_jacobian_loss_handles_empty_tensor_and_validates_vecs() -> None:
    """Empty fixed-point tensors yield finite zero and invalid vecs raise ValueError."""
    z_empty = torch.empty(0, 4, dtype=torch.float64, requires_grad=True)
    loss_empty = QDEQ.jacobian_loss(0.5 * z_empty, z_empty, vecs=2)
    assert loss_empty.shape == ()
    assert loss_empty.item() == 0.0

    z = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    for invalid_vecs in (0, -1, False):
        with pytest.raises(ValueError, match="positive integer"):
            QDEQ.jacobian_loss(0.5 * z, z, vecs=invalid_vecs)
