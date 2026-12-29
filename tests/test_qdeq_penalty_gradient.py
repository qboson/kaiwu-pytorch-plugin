"""Gradients of the Jacobian penalty along an equilibrium branch."""

from unittest.mock import patch

import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class Feedback(torch.nn.Module):
    """A smooth contraction with slope between 1/4 and 3/4 at x = 0."""

    def forward(self, z, x):
        """The input controls both the intercept and slope."""
        return (0.5 + x[:, 1:]) * z + 0.25 * (1.0 - z.cos()) + x[:, :1]


@pytest.mark.parametrize("head", [False, True])
def test_jacobian_gradient_includes_motion_of_the_fixed_point(head):
    """The state derivative reverses the update of the intercept."""
    model = QDEQ(Feedback(), object(), QDEQConfig(jac_loss_vecs=1))
    x = torch.nn.Parameter(torch.zeros(1, 2))
    optimizer = torch.optim.SGD([x], lr=0.1)
    state = torch.zeros(1, 1)
    with patch.object(torch, "randn_like", return_value=torch.ones_like(state)):
        y = model(x, state)
    y.retain_grad()
    loss = model.last_jac_loss
    assert loss.item() == pytest.approx(0.25)
    if head:
        loss = loss + 0.5 * (y - 0.125).square().sum()
    loss.backward()
    optimizer.step()

    # At zero, dz*/dx = (2, 0), J = 0.5 + x1 + 0.25 sin(z*).
    # Thus d(J**2)/dx = (0.5, 1). The task adds (-0.25, 0).
    expected = 0.25 if head else 0.5
    torch.testing.assert_close(x.grad, x.new_tensor([[expected, 1.0]]), atol=0.001, rtol=0)
    assert x[0, 0].item() == pytest.approx(-0.1 * expected, abs=0.0001)
    if head:
        assert y.grad.item() == pytest.approx(-0.125)


def test_penalty_diagnostics_do_not_evaluate_the_state_derivative():
    """A finite slope can have a second derivative outside FP32 range."""

    class LargeCurvature(torch.nn.Module):
        """The origin is an equilibrium and has slope 1/2."""

        def forward(self, z, x):
            """At zero the curvature is 2.5e39."""
            return 0.5 * z + 0.25 * (1.0 - (1e20 * z).cos()) + x

    model = QDEQ(LargeCurvature(), object(), QDEQConfig(jac_loss_vecs=1))
    x = torch.zeros(1, 1, requires_grad=True)
    with patch.object(torch, "randn_like", return_value=torch.ones_like(x)):
        y = model(x)
    assert model.last_jac_loss.item() == pytest.approx(0.25)
    gradient, = torch.autograd.grad(y.sum(), x)
    assert gradient.item() == pytest.approx(2.0, abs=0.001)
    with torch.no_grad():
        assert not model(x).requires_grad
    assert model.last_jac_loss is None


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_penalty_only_preserves_state_precision(dtype):
    """The penalty belongs to the FP32 state even if the returned value does not."""

    class CastOutput(Feedback):
        """Change only the layer's output dtype."""

        def forward(self, z, x):
            return super().forward(z, x).to(dtype)

    model = QDEQ(CastOutput(), object(), QDEQConfig(jac_loss_vecs=1))
    x = torch.zeros(1, 2, requires_grad=True)
    state = torch.zeros(1, 1)
    with patch.object(torch, "randn_like", return_value=torch.ones_like(state)):
        y = model(x, state)
    assert y.dtype == dtype
    assert model.last_jac_loss.dtype == state.dtype
    gradient, = torch.autograd.grad(model.last_jac_loss, x)
    torch.testing.assert_close(gradient, torch.tensor([[0.5, 1.0]]), atol=0.003, rtol=0)


def test_affine_penalty_does_not_apply_weight_decay_to_the_offset():
    """An unused offset must keep grad=None across a penalty-only update."""

    class Affine(torch.nn.Module):
        """Only the slope enters the Jacobian."""

        def __init__(self):
            super().__init__()
            self.slope = torch.nn.Parameter(torch.tensor(0.5))
            self.offset = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, z, x):
            """The offset shifts the equilibrium without changing the slope."""
            return self.slope * z + self.offset + x

    layer = Affine()
    model = QDEQ(layer, object(), QDEQConfig(jac_loss_vecs=1))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.1, weight_decay=0.1)
    x = torch.tensor([[-1.0]], requires_grad=True)
    with patch.object(torch, "randn_like", return_value=torch.ones_like(x)):
        y = model(x)
    penalty = model.last_jac_loss
    penalty.backward(retain_graph=True)
    assert layer.slope.grad.item() == 1.0
    assert layer.offset.grad is None
    assert x.grad is None

    # A separate task can still reach the offset through the same graph.
    offset_grad, = torch.autograd.grad(y.sum(), layer.offset)
    assert offset_grad.item() == pytest.approx(2.0, abs=0.001)
    optimizer.step()
    assert layer.offset.item() == 1.0
