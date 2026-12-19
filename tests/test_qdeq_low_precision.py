"""Regression tests for QDEQ implicit backward under float16 and bfloat16."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class LocalSearchSampler:
    """Deterministic greedy Ising sampler for offline QDEQ tests."""

    def solve(self, ising_mat):
        rng = np.random.default_rng(0)
        coupling = (ising_mat + ising_mat.T) / 2
        np.fill_diagonal(coupling, 0.0)
        rows = []
        for _ in range(4):
            spins = rng.choice([-1.0, 1.0], size=coupling.shape[0])
            field = coupling @ spins
            while True:
                gain = -4.0 * spins * field
                idx = int(np.argmax(gain))
                if gain[idx] <= 1e-12:
                    break
                spins[idx] = -spins[idx]
                field += 2.0 * spins[idx] * coupling[:, idx]
            rows.append(spins.copy())
        return np.stack(rows)


class ContractiveLinear(nn.Module):
    """Linear contraction layer z -> 0.5 * z @ W.T + x."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(0)
        weight = torch.randn(dim, dim, generator=gen, dtype=torch.float32)
        self.weight = nn.Parameter(0.5 * weight / torch.linalg.matrix_norm(weight, 2))

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return z @ self.weight.T + x


@pytest.mark.parametrize(
    "method,dtype,atol",
    [
        ("half", torch.float16, 2e-2),
        ("bfloat16", torch.bfloat16, 5e-2),
    ],
)
def test_qdeq_implicit_backward_supports_low_precision_dtypes(method, dtype, atol):
    """Implicit backward Anderson solver must work for float16 and bfloat16."""
    layer = ContractiveLinear(dim=4)
    weight_f64 = layer.weight.detach().double()
    deq = getattr(
        QDEQ(
            layer,
            LocalSearchSampler(),
            QDEQConfig(f_thres=15, f_eps=1e-2, b_thres=25, b_eps=1e-3),
        ),
        method,
    )()

    x = torch.tensor([[0.5, -0.25, 0.75, -0.5], [-0.5, 0.25, -0.75, 0.5]], dtype=dtype)
    x.requires_grad_()

    out = deq(x)
    assert out.dtype == dtype
    out.sum().backward()

    assert x.grad is not None
    assert x.grad.dtype == dtype
    assert torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None
    assert layer.weight.grad.dtype == dtype
    assert torch.isfinite(layer.weight.grad).all()

    # Compare against analytic implicit gradient (I - W^T)^-1 1.
    eye = torch.eye(4, dtype=torch.float64)
    expected = torch.linalg.solve(eye - weight_f64.T, torch.ones(4, 2, dtype=torch.float64)).T
    torch.testing.assert_close(x.grad.double(), expected, rtol=5e-2, atol=atol)
