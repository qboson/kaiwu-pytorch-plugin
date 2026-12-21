"""Regression tests for QDEQ on backends without float64 support (such as MPS)."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig
from kaiwu.torch_plugin.quantum_ai import qdeq as qdeq_module


class _DeterministicSampler:
    """Single-spin-flip local search maximizing ``s^T J s`` without a license."""

    def __init__(self, restarts: int = 4, seed: int = 0):
        self.restarts = restarts
        self.seed = seed

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return locally optimal spin rows with the auxiliary spin last."""
        rng = np.random.default_rng(self.seed)
        coupling = (ising_mat + ising_mat.T) / 2.0
        np.fill_diagonal(coupling, 0.0)
        rows = []
        for _ in range(self.restarts):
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


class _Float32LinearLayer(torch.nn.Module):
    """Contractive linear layer ``W z + x`` in float32."""

    def __init__(self, dim: int = 6, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        weight = torch.randn(dim, dim, generator=gen, dtype=torch.float32)
        self.weight = torch.nn.Parameter(
            0.5 * weight / torch.linalg.matrix_norm(weight, 2)
        )

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Apply ``W z + x``."""
        return z @ self.weight.T + x


class _NoFloat64ProxyTensor:
    """Minimal stand-in mimicking an accelerator tensor rejecting on-device float64."""

    def __init__(self, data: torch.Tensor, device_type: str = "xpu"):
        self._data = data
        self.device = type("Device", (), {"type": device_type})()

    def detach(self):
        """Return a detached proxy."""
        return _NoFloat64ProxyTensor(self._data.detach(), self.device.type)

    def to(self, *args, dtype=None, **kwargs):
        """Reject direct on-device float64 promotion like Apple Silicon MPS."""
        if dtype is torch.float64 or (args and args[0] is torch.float64):
            raise TypeError(
                "Cannot convert tensor to float64 dtype on this backend"
            )
        return _NoFloat64ProxyTensor(
            self._data.to(*args, dtype=dtype, **kwargs), self.device.type
        )

    def cpu(self) -> torch.Tensor:
        """Transfer underlying data to CPU."""
        return self._data.cpu()


def test_to_solver_double_falls_back_to_cpu_when_backend_rejects_float64():
    """Non-float64 backends fall back to CPU float64 instead of raising TypeError."""
    raw = torch.tensor([[1.25, -0.5], [0.75, 2.0]], dtype=torch.float32)
    proxy = _NoFloat64ProxyTensor(raw, device_type="xpu")

    promoted = qdeq_module._to_solver_double(proxy)

    assert promoted.device.type == "cpu"
    assert promoted.dtype == torch.float64
    torch.testing.assert_close(promoted, raw.double(), rtol=0, atol=0)


def test_to_solver_double_stages_mps_tagged_tensors_on_cpu_without_error():
    """Tensors on MPS bypass on-device float64 casting and promote on CPU."""
    raw = torch.tensor([0.5, -1.5, 2.25], dtype=torch.float32)
    proxy = _NoFloat64ProxyTensor(raw, device_type="mps")

    promoted = qdeq_module._to_solver_double(proxy)

    assert promoted.device.type == "cpu"
    assert promoted.dtype == torch.float64
    torch.testing.assert_close(promoted, raw.double(), rtol=0, atol=0)


def test_sample_coefficients_accepts_float32_and_non_float64_proxy_inputs():
    """Direct calls to _sample_coefficients promote float32 and proxy inputs safely."""
    g_mat = torch.tensor(
        [[0.5, -0.25, 0.1], [-0.3, 0.4, 0.2]], dtype=torch.float32
    )
    residual = torch.tensor([0.8, -0.4, 0.2], dtype=torch.float32)
    cfg = QDEQConfig(num_basis=2, coeff_bits=6, coeff_range=2.0)

    expected = qdeq_module._sample_coefficients(
        g_mat.double(),
        residual.double(),
        float(residual.norm()),
        _DeterministicSampler(seed=3),
        cfg,
    )
    from_fp32 = qdeq_module._sample_coefficients(
        g_mat,
        residual,
        float(residual.norm()),
        _DeterministicSampler(seed=3),
        cfg,
    )
    from_proxy = qdeq_module._sample_coefficients(
        _NoFloat64ProxyTensor(g_mat, device_type="mps"),
        _NoFloat64ProxyTensor(residual, device_type="mps"),
        float(residual.norm()),
        _DeterministicSampler(seed=3),
        cfg,
    )

    np.testing.assert_allclose(from_fp32, expected, rtol=0, atol=0)
    np.testing.assert_allclose(from_proxy, expected, rtol=0, atol=0)


def test_ising_solver_routes_finite_differences_through_solver_double(monkeypatch):
    """_ising_fixed_point_solver promotes finite differences via _to_solver_double."""
    layer = _Float32LinearLayer(dim=4, seed=2)
    x = torch.randn(
        2, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float32
    )
    cfg = QDEQConfig(f_thres=15, f_eps=1e-4, num_basis=4, coeff_bits=6)

    calls = []
    real_helper = qdeq_module._to_solver_double

    def tracking_helper(tensor):
        out = real_helper(tensor)
        calls.append((tensor.dtype, out.dtype, out.device.type))
        return out

    monkeypatch.setattr(qdeq_module, "_to_solver_double", tracking_helper)
    z_star, stats = qdeq_module._ising_fixed_point_solver(
        lambda z: layer(z, x),
        torch.zeros_like(x),
        _DeterministicSampler(seed=1),
        cfg,
        cfg.f_thres,
        cfg.f_eps,
    )

    assert len(calls) >= 2
    assert all(out_dtype == torch.float64 for _, out_dtype, _ in calls)
    assert stats["residual"] < 1e-3
    assert z_star.dtype == torch.float32


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Apple Silicon MPS unavailable",
)
def test_qdeq_forward_and_implicit_backward_on_mps():
    """End-to-end QDEQ forward, implicit backward, and Jacobian regularizer run on MPS."""
    layer_cpu = _Float32LinearLayer(dim=6, seed=0)
    layer_mps = _Float32LinearLayer(dim=6, seed=0).to("mps")

    x_cpu = torch.randn(
        3, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float32
    )
    x_mps = x_cpu.to("mps").detach().requires_grad_(True)
    loss_weight = torch.linspace(-1.0, 1.0, 18, dtype=torch.float32).view(3, 6)

    eye = torch.eye(6, dtype=torch.float32)
    exact_out = torch.linalg.solve(eye - layer_cpu.weight.detach(), x_cpu.T).T
    exact_grad = torch.linalg.solve(
        eye - layer_cpu.weight.detach().T, loss_weight.T
    ).T

    cfg = QDEQConfig(
        f_thres=40,
        f_eps=1e-5,
        b_thres=60,
        b_eps=1e-6,
        num_basis=8,
        coeff_bits=8,
        jac_loss_vecs=2,
    )
    deq = QDEQ(layer_mps, _DeterministicSampler(seed=0), cfg)
    out = deq(x_mps)

    assert out.device.type == "mps"
    assert out.dtype == torch.float32
    assert deq.last_jac_loss is not None
    assert deq.last_jac_loss.device.type == "mps"
    torch.testing.assert_close(out.detach().cpu(), exact_out, rtol=1e-3, atol=1e-3)

    ((out * loss_weight.to("mps")).sum() + 0.0 * deq.last_jac_loss).backward()

    assert x_mps.grad is not None
    assert x_mps.grad.device.type == "mps"
    assert layer_mps.weight.grad is not None
    assert layer_mps.weight.grad.device.type == "mps"
    torch.testing.assert_close(x_mps.grad.cpu(), exact_grad, rtol=1e-3, atol=1e-3)
    stats = deq.get_last_stats()
    assert stats["forward_residual"] < 1e-4
    assert stats["backward_nstep"] > 0


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Apple Silicon MPS unavailable",
)
def test_sample_coefficients_mps_matches_cpu():
    """Direct _sample_coefficients on MPS tensors matches CPU float64 exactly."""
    g_cpu = torch.tensor(
        [[0.4, -0.2, 0.1, 0.3], [-0.1, 0.5, -0.3, 0.2]], dtype=torch.float32
    )
    r_cpu = torch.tensor([0.7, -0.5, 0.2, -0.1], dtype=torch.float32)
    cfg = QDEQConfig(num_basis=2, coeff_bits=6, coeff_range=2.0)

    expected = qdeq_module._sample_coefficients(
        g_cpu.double(),
        r_cpu.double(),
        float(r_cpu.norm()),
        _DeterministicSampler(seed=7),
        cfg,
    )
    actual = qdeq_module._sample_coefficients(
        g_cpu.to("mps"),
        r_cpu.to("mps"),
        float(r_cpu.norm()),
        _DeterministicSampler(seed=7),
        cfg,
    )

    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
