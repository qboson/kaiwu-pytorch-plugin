"""Tests for training QDEQ from torch.inference_mode() inputs and initial guesses."""

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class _ContractiveLayer(nn.Module):
    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.lin_z = nn.Linear(dim, dim)
        self.lin_x = nn.Linear(dim, dim)
        with torch.no_grad():
            self.lin_z.weight.mul_(0.2)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.lin_z(z) + self.lin_x(x))


class _FixedPointQDEQ(QDEQ):
    def solve_fixed_point(self, func, z0):
        z = z0
        for _ in range(15):
            z = func(z)
        return z, {"nstep": 15, "residual": (func(z) - z).norm().item()}


class _ZeroStepQDEQ(QDEQ):
    def solve_fixed_point(self, func, z0):
        return z0, {"nstep": 0, "residual": (func(z0) - z0).norm().item()}


class _DummySampler:
    def solve(self, matrix):
        return np.ones((2, matrix.shape[0]), dtype=np.float32)


def _clone_layer(layer: _ContractiveLayer) -> _ContractiveLayer:
    cloned = _ContractiveLayer(layer.lin_z.in_features)
    cloned.load_state_dict(layer.state_dict())
    return cloned


def test_qdeq_trains_from_inference_mode_input_matching_normal_gradients():
    """Inference-mode x should produce identical outputs and parameter grads to normal x."""
    torch.manual_seed(0)
    layer_ref = _ContractiveLayer()
    layer_inf = _clone_layer(layer_ref)
    cfg = QDEQConfig(b_thres=20, b_eps=1e-6)
    deq_ref = _FixedPointQDEQ(layer_ref, sampler=None, config=cfg)
    deq_inf = _FixedPointQDEQ(layer_inf, sampler=None, config=cfg)

    with torch.inference_mode():
        x_inf = torch.randn(3, 4)
    x_ref = x_inf.clone()

    out_ref = deq_ref(x_ref)
    out_ref.sum().backward()

    out_inf = deq_inf(x_inf)
    out_inf.sum().backward()

    torch.testing.assert_close(out_inf, out_ref)
    for (name, p_inf), (_, p_ref) in zip(
        deq_inf.named_parameters(), deq_ref.named_parameters()
    ):
        assert p_inf.grad is not None, f"Missing gradient for {name}"
        torch.testing.assert_close(p_inf.grad, p_ref.grad)


def test_qdeq_trains_from_inference_mode_initial_guess_and_ising_solver():
    """Inference-mode z0 must not fail when reattaching requires_grad_()."""
    torch.manual_seed(1)
    deq_zero = _ZeroStepQDEQ(
        _ContractiveLayer(), sampler=None, config=QDEQConfig(b_thres=10, b_eps=1e-5)
    )
    x = torch.randn(3, 4, requires_grad=True)
    with torch.inference_mode():
        z0_inf = torch.randn(3, 4)

    out = deq_zero(x, z0=z0_inf)
    out.sum().backward()
    assert x.grad is not None
    assert deq_zero.layer.lin_z.weight.grad is not None
    assert deq_zero.layer.lin_x.weight.grad is not None

    deq_ising = QDEQ(
        _ContractiveLayer(),
        sampler=_DummySampler(),
        config=QDEQConfig(f_thres=2, b_thres=10, num_basis=2, coeff_bits=2),
    )
    with torch.inference_mode():
        x_inf = torch.randn(2, 4)
        z0_inf2 = torch.randn(2, 4)

    out_ising = deq_ising(x_inf, z0=z0_inf2)
    out_ising.sum().backward()
    assert deq_ising.layer.lin_z.weight.grad is not None
    assert deq_ising.layer.lin_x.weight.grad is not None


def test_qdeq_jacobian_loss_and_inference_mode_execution():
    """jac_loss_vecs > 0 should backprop with inference-mode x, and inference_mode() stays no-grad."""
    torch.manual_seed(2)
    deq = _FixedPointQDEQ(
        _ContractiveLayer(),
        sampler=None,
        config=QDEQConfig(b_thres=15, b_eps=1e-5, jac_loss_vecs=2),
    )
    with torch.inference_mode():
        x_inf = torch.randn(3, 4)

    out = deq(x_inf)
    assert deq.last_jac_loss is not None
    (out.sum() + deq.last_jac_loss).backward()
    assert deq.layer.lin_x.weight.grad is not None

    with torch.inference_mode():
        out_eval = deq(x_inf)
    assert not out_eval.requires_grad
