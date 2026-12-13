"""A solver schedule must not retroactively change pending gradients."""
import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class Contraction(torch.nn.Module):
    def forward(self, z, x):
        return z * z.new_tensor([0.2, 0.8]) + x


class ExactForward(QDEQ):
    def solve_fixed_point(self, func, z0):
        return func(z0) / z0.new_tensor([0.8, 0.2]), {"nstep": 1}


def output(model):
    x = torch.ones(1, 2, dtype=torch.float64, requires_grad=True)
    return model(x).sum(), x


def reference(steps):
    model = ExactForward(Contraction(), None, QDEQConfig(b_thres=steps, b_eps=1e-10))
    grad, = torch.autograd.grad(*output(model))
    return grad, model.get_last_stats()


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_outstanding_forwards_keep_their_own_solver(order):
    expected = [reference(3), reference(20)]
    assert not torch.allclose(expected[0][0], expected[1][0])
    model = ExactForward(Contraction(), None, QDEQConfig(b_thres=3, b_eps=1e-10))
    first = output(model)
    model.config.b_thres = 20
    pending = [first, output(model)]
    latest = {"forward_nstep": 1}
    for i in order:
        grad, = torch.autograd.grad(*pending[i])
        if i == 1:
            latest = expected[i][1]
        assert model.get_last_stats() == pytest.approx(latest)
        torch.testing.assert_close(grad, expected[i][0])
