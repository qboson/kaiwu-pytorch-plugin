"""Regression tests for autograd tracking in frozen QDEQ layers."""

import gc
import weakref

import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class LinearContraction(torch.nn.Module):
    """Contractive layer ``layer(z, x) = W z + x`` with exact fixed point ``(I - W)^-1 x``."""

    def __init__(self, dim=6, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        weight = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
        self.weight = torch.nn.Parameter(
            0.5 * weight / torch.linalg.matrix_norm(weight, 2)
        )

    def forward(self, z, x):
        return z @ self.weight.T + x


class FixedPointIterQDEQ(QDEQ):
    """Deterministic fixed-point QDEQ using plain iteration so solver noise cannot mask bugs."""

    def solve_fixed_point(self, func, z0):
        z = z0
        for _ in range(80):
            z = func(z)
        return z, {"nstep": 80, "residual": (func(z) - z).norm().item()}


def analytic_fixed_point(weight, x):
    eye = torch.eye(weight.shape[0], dtype=weight.dtype, device=weight.device)
    return torch.linalg.solve(eye - weight.detach(), x.detach().T).T


def analytic_implicit_grad(weight, upstream_grad):
    eye = torch.eye(weight.shape[0], dtype=weight.dtype, device=weight.device)
    return torch.linalg.solve(eye - weight.detach().T, upstream_grad.T).T


@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("jac_loss_vecs", [0, 2])
def test_frozen_qdeq_without_grad_input_does_not_taint_output_or_run_backward(
    mode, jac_loss_vecs
):
    layer = LinearContraction()
    deq = FixedPointIterQDEQ(
        layer,
        sampler=None,
        config=QDEQConfig(b_thres=40, b_eps=1e-11, jac_loss_vecs=jac_loss_vecs),
    )
    deq.requires_grad_(False)
    getattr(deq, mode)()

    x = torch.randn(3, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    out = deq(x)

    assert not out.requires_grad
    assert out.grad_fn is None
    assert deq.last_jac_loss is None
    torch.testing.assert_close(
        torch.from_numpy(out.numpy()),
        analytic_fixed_point(layer.weight, x),
        rtol=1e-8,
        atol=1e-8,
    )

    head = torch.nn.Linear(6, 2, dtype=torch.float64)
    head(out).sum().backward()
    assert head.weight.grad is not None
    assert layer.weight.grad is None
    assert "backward_nstep" not in deq.get_last_stats()


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_frozen_qdeq_preserves_implicit_gradient_for_differentiable_input(mode):
    layer = LinearContraction()
    deq = FixedPointIterQDEQ(
        layer,
        sampler=None,
        config=QDEQConfig(b_thres=80, b_eps=1e-11),
    )
    deq.requires_grad_(False)
    getattr(deq, mode)()

    x = torch.randn(
        3, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    ).requires_grad_()
    upstream = torch.linspace(-1.0, 1.0, 18, dtype=torch.float64).view(3, 6)
    expected = analytic_implicit_grad(layer.weight, upstream)

    out = deq(x)
    assert out.requires_grad
    for pass_index in range(2):
        x.grad = None
        (out * upstream).sum().backward(retain_graph=pass_index == 0)
        torch.testing.assert_close(x.grad, expected, rtol=1e-6, atol=1e-6)
        assert layer.weight.grad is None
        assert deq.get_last_stats()["backward_nstep"] > 0


def test_parameterless_layer_with_external_grad_tensor_keeps_implicit_gradient():
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(6, 6, generator=generator, dtype=torch.float64)
    weight = 0.5 * weight / torch.linalg.matrix_norm(weight, 2)
    external_bias = torch.zeros(3, 6, dtype=torch.float64, requires_grad=True)

    class ClosureLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", weight)

        def forward(self, z, x):
            return z @ self.weight.T + x + external_bias

    deq = FixedPointIterQDEQ(
        ClosureLayer(),
        sampler=None,
        config=QDEQConfig(b_thres=80, b_eps=1e-11),
    ).eval()
    x = torch.randn(3, 6, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    upstream = torch.linspace(-1.0, 1.0, 18, dtype=torch.float64).view(3, 6)
    expected = analytic_implicit_grad(weight, upstream)

    out = deq(x)
    assert out.requires_grad
    (out * upstream).sum().backward()
    torch.testing.assert_close(external_bias.grad, expected, rtol=1e-6, atol=1e-6)
    assert deq.get_last_stats()["backward_nstep"] > 0


@pytest.mark.parametrize("frozen", [True, False])
def test_unused_outputs_are_collected(frozen):
    layer = LinearContraction()
    deq = FixedPointIterQDEQ(layer, sampler=None, config=QDEQConfig(b_thres=40, b_eps=1e-9)).eval()
    if frozen:
        deq.requires_grad_(False)
    x = torch.randn(2, 6, generator=torch.Generator().manual_seed(5), dtype=torch.float64)

    refs = []
    for _ in range(5):
        out = deq(x)
        refs.append(weakref.ref(out))
        del out
    gc.collect()
    assert sum(ref() is not None for ref in refs) == 0


def test_frozen_qdeq_calls_reattach_layer_once():
    layer = LinearContraction()
    reattach_calls = []

    class CountingLayer(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, z, x):
            if torch.is_grad_enabled():
                reattach_calls.append(z.requires_grad)
            return self.inner(z, x)

    deq = FixedPointIterQDEQ(
        CountingLayer(layer),
        sampler=None,
        config=QDEQConfig(b_thres=40, b_eps=1e-11),
    )
    deq.requires_grad_(False).eval()
    x = torch.randn(2, 6, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    out = deq(x)
    assert not out.requires_grad
    assert reattach_calls == [False]


@pytest.mark.parametrize("context_fn", [torch.no_grad, torch.inference_mode])
def test_grad_disabled_contexts_remain_unchanged(context_fn):
    layer = LinearContraction()
    deq = FixedPointIterQDEQ(
        layer,
        sampler=None,
        config=QDEQConfig(b_thres=40, b_eps=1e-11, jac_loss_vecs=2),
    ).train()
    x = torch.randn(
        2, 6, generator=torch.Generator().manual_seed(7), dtype=torch.float64
    ).requires_grad_()
    with context_fn():
        out = deq(x)
    assert not out.requires_grad
    assert deq.last_jac_loss is None
    assert "backward_nstep" not in deq.get_last_stats()
