"""Safety regressions for QDEQ's reverse-only implicit autograd contract."""

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class LinearContractive(nn.Module):
    """Scalar-contraction layer with an analytic fixed point of 5 * x."""

    def forward(self, z, x):
        return 0.8 * z + x


class IteratedQDEQ(QDEQ):
    """Plain-iteration QDEQ subclass so tests need no sampler or license."""

    def solve_fixed_point(self, func, z0):
        z = z0
        for _ in range(200):
            z = func(z)
        return z, {"nstep": 200}


def _make_deq():
    config = QDEQConfig(
        f_thres=40,
        f_eps=1e-6,
        b_thres=80,
        b_eps=1e-11,
    )
    return IteratedQDEQ(LinearContractive(), None, config).double()


def test_forward_mode_raises_instead_of_returning_wrong_tangent():
    """Forward-mode AD is unsupported: fail loudly rather than return g_x only."""
    deq = _make_deq()
    x = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    tangent = torch.ones_like(x)
    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x, tangent)
        with pytest.raises(NotImplementedError, match="forward-mode"):
            deq(dual_x)


def test_forward_mode_rejects_dual_layer_buffers():
    """For z = a*z + x, a dual buffer must not report dz/da = z instead of z/(1-a)."""

    class BufferedLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.tensor(0.8, dtype=torch.float64))

        def forward(self, z, x):
            return self.weight * z + x

    layer = BufferedLayer()
    deq = IteratedQDEQ(layer, None, QDEQConfig())
    x = torch.tensor([[1.0]], dtype=torch.float64)
    with forward_ad.dual_level():
        layer.weight = forward_ad.make_dual(layer.weight, torch.ones_like(layer.weight))
        with pytest.raises(NotImplementedError, match="forward-mode"):
            deq(x)


def test_gradcheck_accepts_undefined_gradient_callbacks():
    """The reverse hook must treat an undefined incoming gradient as zero."""
    deq = _make_deq()
    x = torch.tensor([[1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: deq(value), (x,))


def test_reverse_mode_gradient_is_unchanged():
    """The analytic implicit gradient 1 / (1 - 0.8) = 5 is preserved."""
    deq = _make_deq()
    x = torch.tensor([[1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    deq(x).sum().backward()
    torch.testing.assert_close(
        x.grad, torch.full_like(x, 5.0), rtol=1e-5, atol=1e-4
    )


def test_scalar_fixed_point_supports_reverse_mode():
    """A 0-dim state has a valid fixed point and gradient x / (1 - 0.5) = 2x."""

    class ScalarLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))

        def forward(self, z, x):
            return self.weight * z + x

    x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    out = IteratedQDEQ(ScalarLayer(), None, QDEQConfig())(x)
    out.backward()
    torch.testing.assert_close(out.detach(), torch.tensor(4.0, dtype=torch.float64))
    torch.testing.assert_close(
        x.grad, torch.tensor(2.0, dtype=torch.float64), rtol=1e-3, atol=1e-3
    )
    assert out.grad_fn is not None
