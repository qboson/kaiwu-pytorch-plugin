"""Regression tests for QDEQ higher-order implicit differentiation and AIFS compatibility."""

import math

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import FeatureSelectionWrapper, QDEQ, QDEQConfig
from kaiwu.torch_plugin.quantum_ai.qdeq import _anderson_solver


class _LocalSearchSampler:
    """Deterministic license-free Ising sampler matching Kaiwu's spin convention."""

    def __init__(self, restarts: int = 4, seed: int = 0) -> None:
        self.restarts = restarts
        self.seed = seed

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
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


class _LinearContraction(torch.nn.Module):
    """Contractive affine map layer(z, x) = W z + x with z* = (I - W)^-1 x."""

    def __init__(self, dim: int = 4, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        weight = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
        self.weight = torch.nn.Parameter(
            0.45 * weight / torch.linalg.matrix_norm(weight, 2)
        )

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return z @ self.weight.T + x


class _IteratedQDEQ(QDEQ):
    """Exact plain-iteration forward solver so tests isolate implicit backward precision."""

    def solve_fixed_point(self, func, z0):
        z = z0
        for _ in range(120):
            z = func(z)
        return z, {"nstep": 120, "residual": float((func(z) - z).norm().item())}


def _tight_config(**kwargs) -> QDEQConfig:
    defaults = {
        "f_thres": 40,
        "f_eps": 1e-6,
        "b_thres": 60,
        "b_eps": 1e-11,
        "anderson_m": 4,
    }
    defaults.update(kwargs)
    return QDEQConfig(**defaults)


def test_second_order_input_hessian_matches_analytic_solution():
    layer = _LinearContraction(dim=4, seed=1)
    deq = _IteratedQDEQ(layer, None, _tight_config())
    x = torch.randn(
        2, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    ).requires_grad_()
    target = torch.randn(
        2, 4, generator=torch.Generator().manual_seed(3), dtype=torch.float64
    )

    out = deq(x)
    loss = 0.5 * ((out - target) ** 2).sum()
    first_grad = torch.autograd.grad(loss, x, create_graph=True)[0]
    assert first_grad.requires_grad

    flat_grad = first_grad.reshape(-1)
    hess_rows = [
        torch.autograd.grad(flat_grad[i], x, retain_graph=True)[0].reshape(-1)
        for i in range(flat_grad.numel())
    ]
    hess_actual = torch.stack(hess_rows)

    eye = torch.eye(4, dtype=torch.float64)
    inv_mat = torch.linalg.inv(eye - layer.weight.detach())
    # d^2 / dx^2 [0.5 ||(I - W)^-1 x - target||^2] = (I - W^T)^-1 (I - W)^-1 per sample.
    block = inv_mat.T @ inv_mat
    hess_expected = torch.block_diag(block, block)
    torch.testing.assert_close(hess_actual, hess_expected, rtol=1e-6, atol=1e-6)


def test_gradient_penalty_parameter_gradient_matches_analytic_and_finite_diff():
    layer = _LinearContraction(dim=4, seed=5)
    deq = _IteratedQDEQ(layer, None, _tight_config())
    x = torch.randn(
        2, 4, generator=torch.Generator().manual_seed(6), dtype=torch.float64
    ).requires_grad_()
    probe = torch.randn(
        2, 4, generator=torch.Generator().manual_seed(7), dtype=torch.float64
    )

    out = deq(x)
    linear_loss = (out * probe).sum()
    grad_x = torch.autograd.grad(linear_loss, x, create_graph=True)[0]
    grad_penalty = 0.5 * (grad_x ** 2).sum()
    grad_w = torch.autograd.grad(grad_penalty, layer.weight)[0]

    # Analytic reference: grad_x = probe @ (I - W)^-1, penalty = 0.5 ||grad_x||_F^2.
    w_ref = layer.weight.detach().clone().requires_grad_()
    eye = torch.eye(4, dtype=torch.float64)
    grad_x_ref = torch.linalg.solve(eye - w_ref.T, probe.T).T
    penalty_ref = 0.5 * (grad_x_ref ** 2).sum()
    grad_w_expected = torch.autograd.grad(penalty_ref, w_ref)[0]

    assert grad_w.abs().max().item() > 1e-3
    torch.testing.assert_close(grad_w, grad_w_expected, rtol=1e-5, atol=1e-5)

    # Cross-check one entry against finite differences of the first-order backward pass.
    eps = 1e-6
    orig = layer.weight.detach().clone()
    with torch.no_grad():
        layer.weight.copy_(orig)
        layer.weight[1, 2] += eps
    p_plus = 0.5 * (torch.autograd.grad((deq(x) * probe).sum(), x)[0] ** 2).sum().item()
    with torch.no_grad():
        layer.weight.copy_(orig)
        layer.weight[1, 2] -= eps
    p_minus = 0.5 * (torch.autograd.grad((deq(x) * probe).sum(), x)[0] ** 2).sum().item()
    with torch.no_grad():
        layer.weight.copy_(orig)
    fd_value = (p_plus - p_minus) / (2.0 * eps)
    assert grad_w[1, 2].item() == pytest.approx(fd_value, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("stop_mode", ["rel", "abs"])
def test_anderson_solver_out_of_place_matches_inplace_across_ring_wraps(stop_mode):
    gen = torch.Generator().manual_seed(11)
    dim = 5
    raw = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
    w_mat = (0.65 * raw / torch.linalg.matrix_norm(raw, 2)).requires_grad_()
    rhs = torch.randn(3, dim, generator=gen, dtype=torch.float64).requires_grad_()
    # Small m=3 with threshold=60 guarantees multiple ring-buffer wrap-arounds and tight convergence.
    cfg = QDEQConfig(b_thres=60, b_eps=1e-12, anderson_m=3, stop_mode=stop_mode)

    with torch.no_grad():
        sol_inplace, stats_inplace = _anderson_solver(
            lambda y: y @ w_mat + rhs, torch.zeros_like(rhs), cfg, cfg.b_thres, cfg.b_eps
        )

    sol_diff, stats_diff = _anderson_solver(
        lambda y: y @ w_mat + rhs, torch.zeros_like(rhs), cfg, cfg.b_thres, cfg.b_eps
    )

    assert stats_diff["nstep"] == stats_inplace["nstep"]
    assert stats_diff["nstep"] > cfg.anderson_m
    torch.testing.assert_close(sol_diff, sol_inplace, rtol=1e-12, atol=1e-12)

    grad_w, grad_rhs = torch.autograd.grad((sol_diff ** 2).sum(), (w_mat, rhs))
    eye = torch.eye(dim, dtype=torch.float64)
    exact_sol = torch.linalg.solve(eye - w_mat.T, rhs.T).T
    expected_w, expected_rhs = torch.autograd.grad((exact_sol ** 2).sum(), (w_mat, rhs))
    torch.testing.assert_close(grad_w, expected_w, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(grad_rhs, expected_rhs, rtol=1e-6, atol=1e-6)


def test_batched_vjp_is_grads_batched_matches_sequential_hessian_and_keeps_stats():
    layer = _LinearContraction(dim=4, seed=13)
    deq = _IteratedQDEQ(layer, None, _tight_config(b_thres=35))
    x = torch.randn(
        2, 4, generator=torch.Generator().manual_seed(14), dtype=torch.float64
    ).requires_grad_()
    loss = 0.5 * (deq(x) ** 2).sum()

    first_grad = torch.autograd.grad(loss, x, create_graph=True)[0]
    first_order_res = deq.get_last_stats()["backward_residual"]
    assert math.isfinite(first_order_res)

    flat_grad = first_grad.reshape(-1)
    eye = torch.eye(flat_grad.numel(), dtype=torch.float64)
    batched_hess = torch.autograd.grad(
        flat_grad,
        x,
        grad_outputs=eye,
        retain_graph=True,
        is_grads_batched=True,
    )[0].reshape(flat_grad.numel(), flat_grad.numel())
    # Batched VJP must not clobber backward_residual with inf/NaN.
    stats_after_batched = deq.get_last_stats()
    assert math.isfinite(stats_after_batched["backward_residual"])
    assert stats_after_batched["backward_residual"] == pytest.approx(first_order_res)

    seq_hess = torch.stack(
        [
            torch.autograd.grad(flat_grad[i], x, retain_graph=True)[0].reshape(-1)
            for i in range(flat_grad.numel())
        ]
    )

    torch.testing.assert_close(batched_hess, seq_hess, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("hessian_mode", ["full", "diagonal"])
def test_feature_selection_wrapper_with_qdeq_computes_exact_mask_derivatives(
    hessian_mode,
):
    torch.manual_seed(19)
    lin_layer = _LinearContraction(dim=4, seed=21)
    head = torch.nn.Linear(4, 1, dtype=torch.float64)
    model = torch.nn.Sequential(
        _IteratedQDEQ(lin_layer, None, _tight_config(b_thres=40)),
        head,
    )
    wrapper = FeatureSelectionWrapper(
        model,
        feature_dim=4,
        solver="local_search",
        min_selected_features=1,
    )

    x_data = torch.randn(3, 4, dtype=torch.float64)
    y_data = torch.randn(3, 1, dtype=torch.float64)
    grad_actual, hess_actual = wrapper.compute_mask_derivatives(
        [(x_data, y_data)],
        torch.nn.MSELoss(),
        hessian_mode=hessian_mode,
    )

    # Analytic closed-form reference: z*(x_m) = (x * m) @ (I - W)^-T.
    eye = torch.eye(4, dtype=torch.float64)
    inv_t = torch.linalg.inv(eye - lin_layer.weight.detach()).T

    def exact_loss(mask: torch.Tensor) -> torch.Tensor:
        z_exact = (x_data * mask) @ inv_t
        return torch.nn.functional.mse_loss(head(z_exact), y_data)

    m0 = torch.ones(4, dtype=torch.float64, requires_grad=True)
    g_ref = torch.autograd.grad(exact_loss(m0), m0, create_graph=True)[0]
    h_full_ref = torch.stack(
        [
            torch.autograd.grad(g_ref[i], m0, retain_graph=True)[0]
            for i in range(4)
        ]
    )
    h_ref = (
        h_full_ref
        if hessian_mode == "full"
        else torch.diag(torch.diagonal(h_full_ref))
    )

    np.testing.assert_allclose(grad_actual, g_ref.detach().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(hess_actual, h_ref.detach().numpy(), rtol=1e-6, atol=1e-6)

    new_mask = wrapper.update_mask(
        [(x_data, y_data)],
        torch.nn.MSELoss(),
        hessian_mode=hessian_mode,
    )
    assert new_mask.shape == (4,)
    assert np.all((new_mask == 0) | (new_mask == 1))


def test_ising_forward_qdeq_supports_higher_order_grad_and_zero_grad():
    layer = _LinearContraction(dim=4, seed=29)
    deq = QDEQ(layer, _LocalSearchSampler(), _tight_config())
    x = torch.randn(
        2, 4, generator=torch.Generator().manual_seed(31), dtype=torch.float64
    ).requires_grad_()

    out = deq(x)
    loss = 0.5 * (out ** 2).sum()
    gx = torch.autograd.grad(loss, x, create_graph=True)[0]
    g2_w = torch.autograd.grad((gx ** 2).sum(), layer.weight)[0]
    assert torch.all(torch.isfinite(g2_w))
    assert g2_w.norm().item() > 0.0

    # Zero incoming gradient path remains finite and non-singular.
    out_zero = deq(x)
    gx_zero = torch.autograd.grad(out_zero.sum() * 0.0, x, create_graph=True)[0]
    torch.testing.assert_close(gx_zero, torch.zeros_like(x), rtol=0, atol=1e-12)
