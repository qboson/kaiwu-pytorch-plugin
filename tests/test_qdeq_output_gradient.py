"""The public QDEQ output is a valid boundary for a split backward pass."""

import pytest
import torch

from kaiwu.torch_plugin import QDEQ


class HalfFeedback(torch.nn.Module):
    """Contraction with the exact fixed point y = 2x."""

    def forward(self, z, x):
        """Zero is an exact starting point when x is zero."""
        return 0.5 * z + x


@pytest.mark.parametrize("readout", ["grad", "backward"])
def test_split_backward_matches_one_step(readout):
    """An implicit solve on both halves would reverse the optimizer step."""
    model = QDEQ(HalfFeedback(), sampler=object())
    x = torch.nn.Parameter(torch.zeros(1, 1))
    optimizer = torch.optim.SGD([x], lr=0.1)
    y = model(x)
    head = 0.5 * (y + 1).square().sum()
    if readout == "grad":
        seed, = torch.autograd.grad(head, y)
    else:
        head.backward(inputs=(y,))
        seed = y.grad.clone()
    side = 0.5 * (x - 3).square().sum()
    torch.autograd.backward((y, side), (seed, None))
    optimizer.step()

    # At x=0, d(head)/dy=1 and d(head+side)/dx=2*1-3=-1.
    assert x.item() == pytest.approx(0.1, abs=1e-4)
    torch.testing.assert_close(seed, torch.ones_like(y))


def test_retained_output_gradient_is_the_head_derivative():
    """The implicit adjoint belongs upstream of the public output."""
    model = QDEQ(HalfFeedback(), sampler=object())
    x = torch.zeros(1, 1, requires_grad=True)
    y = model(x)
    y.retain_grad()
    y.sum().backward()
    torch.testing.assert_close(y.grad, torch.ones_like(y))
    assert x.grad.item() == pytest.approx(2.0, abs=1e-3)
