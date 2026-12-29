"""Loss scaling at the implicit gradient boundary."""

import math

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import QDEQ


class AffineLayer(nn.Module):
    """The equilibrium is 2 * (x + bias)."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, z, x):
        """Start at the exact equilibrium for zero inputs and bias."""
        return z * 0.5 + x + self.bias


def test_overflow_skips_whole_step_and_retry_uses_implicit_gradient():
    """A loss scaled beyond FP16 range must not update just the other branch."""
    model = QDEQ(AffineLayer(), sampler=object())
    side = nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([model.layer.bias, side], lr=0.125)
    scaler = torch.amp.GradScaler("cpu", init_scale=65536.0)

    def step():
        optimizer.zero_grad()
        output = model(torch.zeros(1, 1))
        # Only the gradient crossing the FP16 boundary overflows on step one.
        loss = output.half().float().sum() + side
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    step()
    assert scaler.get_scale() == 32768.0
    assert side.item() == 1.0
    assert model.layer.bias.item() == 0.0
    assert model.get_last_stats()["backward_nstep"] == 0
    assert model.get_last_stats()["backward_residual"] == math.inf

    step()
    assert side.item() == 0.875
    assert model.layer.bias.item() == pytest.approx(-0.25)
    assert math.isfinite(model.get_last_stats()["backward_residual"])


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_nonfinite_seed_is_visible_and_does_not_poison_retained_graph(bad):
    """Reject an invalid batch, then solve a valid request normally."""
    model = QDEQ(AffineLayer(), sampler=object())
    x = torch.zeros(2, 1, requires_grad=True)
    output = model(x)
    seed = torch.tensor([[bad], [1.0]])
    (invalid,) = torch.autograd.grad(output, x, seed, retain_graph=True)
    assert torch.isnan(invalid).all()
    assert model.get_last_stats()["backward_nstep"] == 0

    (valid,) = torch.autograd.grad(output, x, torch.ones_like(x))
    torch.testing.assert_close(valid, torch.full_like(x, 2.0), atol=1e-3, rtol=0)
    assert model.get_last_stats()["backward_nstep"] > 0


class GatedLayer(AffineLayer):
    """The first row blocks the local bias gradient when x is negative."""

    def forward(self, z, x):
        """Both rows start at equilibrium with bias zero."""
        return 0.5 * z + torch.relu(x + self.bias) - torch.relu(x)


def test_gate_cannot_turn_a_failed_solve_into_a_partial_update():
    """The only overflow is behind a closed gate. The other row is trainable."""
    model = QDEQ(GatedLayer(), sampler=object())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
    scaler = torch.amp.GradScaler("cpu", init_scale=65536.0)
    x = torch.tensor([[-1.0], [1.0]])

    for attempt in range(2):
        optimizer.zero_grad()
        output = model(x)
        loss = output[0].half().float() + output[1]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if attempt == 0:
            assert scaler.get_scale() == 32768.0
            assert model.layer.bias.item() == 0.0

    assert model.layer.bias.item() == pytest.approx(-0.25)


class MixedLayer(nn.Module):
    """The recurrent projection uses FP16, but its output is added to FP32 inputs."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(1, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.hidden.weight.fill_(0.5)

    def forward(self, z, x):
        """Leave the residual and hence the incoming gradient in FP32."""
        return self.hidden(z) + x + self.bias


def test_finite_seed_with_overflowing_internal_vjp_skips_update():
    """No finite backward iterate must not turn into a zero gradient."""
    model = QDEQ(MixedLayer(), sampler=object())
    side = nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([*model.parameters(), side], lr=0.125)
    scaler = torch.amp.GradScaler("cpu", init_scale=65536.0)

    for scale in (65536.0, 32768.0, 16384.0):
        optimizer.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16):
            output = model(torch.zeros(1, 1))
            loss = output.sum() + side
        assert output.dtype == torch.float32
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # The exact adjoint is 2 * scale. The FP16 projection can only
        # represent the incoming and solved gradients on the third attempt.
        if scale > 16384.0:
            assert model.get_last_stats()["backward_residual"] == math.inf
            assert scaler.get_scale() == scale / 2
            assert model.layer.bias.item() == 0.0
            assert side.item() == 1.0

    assert model.layer.bias.item() == pytest.approx(-0.25)
    assert side.item() == 0.875
    assert math.isfinite(model.get_last_stats()["backward_residual"])


class TwoRates(nn.Module):
    """Contraction with exact equilibrium (4*x0, x1)."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.hidden.weight.copy_(torch.diag(torch.tensor([0.75, 0.0])))

    def forward(self, z, x):
        """The projection runs in FP16 under autocast, while x stays in FP32."""
        return self.hidden(z) + x


def test_overflow_after_finite_mixing_step_skips_update():
    """A finite but unfinished iterate can reverse the input gradient."""
    model = QDEQ(TwoRates(), sampler=object())
    x = nn.Parameter(torch.zeros(1, 2))
    optimizer = torch.optim.SGD([x, *model.parameters()], lr=0.0625)
    # Retry below the FP16 limit rather than right at the rounding boundary.
    scaler = torch.amp.GradScaler("cpu", init_scale=32768.0, backoff_factor=0.25)

    for scale in (32768.0, 8192.0):
        optimizer.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16):
            output = model(x)
            loss = 0.5 * ((output + 1).square().sum() + (x[:, 0] - 3).square().sum())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scale > 8192.0:
            stats = model.get_last_stats()
            assert stats["backward_nstep"] > 1
            assert stats["backward_residual"] == math.inf
            assert scaler.get_scale() == 8192.0
            torch.testing.assert_close(x, torch.zeros_like(x))

    # The adjoint is (4, 1) and the direct term contributes (-3, 0).
    torch.testing.assert_close(x, torch.full_like(x, -0.0625), rtol=0.01, atol=0)
    assert math.isfinite(model.get_last_stats()["backward_residual"])


@pytest.mark.parametrize("batch", [1, 64])
def test_finite_scaled_batch_keeps_the_same_update(batch):
    """A large finite batch norm must not turn an unfinished solve into a zero residual."""
    model = QDEQ(TwoRates(), sampler=object())
    x = nn.Parameter(torch.zeros(batch, 2))
    optimizer = torch.optim.SGD([x, *model.parameters()], lr=0.0625)
    scale = 2.0**60
    scaler = torch.amp.GradScaler("cpu", init_scale=scale)
    output = model(x)
    loss = 0.5 * ((output + 1).square().sum() + (x[:, 0] - 3).square().sum())
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    # Each row has the same finite mixing system. With 64 rows, only the
    # sum of squares in the first mixed image's FP32 norm overflows.
    # The exact gradient per row is (4, 1) + (-3, 0), independent of batch.
    assert scaler.get_scale() == scale
    torch.testing.assert_close(x, torch.full_like(x, -0.0625), atol=1e-5, rtol=0)


def test_fp32_anderson_products_stay_finite_inside_fp16_autocast():
    """A valid FP32 adjoint must not be rejected because of a narrowed Gram product."""
    model = QDEQ(AffineLayer(), sampler=object())
    x = nn.Parameter(torch.zeros(1, 2))
    optimizer = torch.optim.SGD([x, model.layer.bias], lr=0.0625)
    scaler = torch.amp.GradScaler("cpu", init_scale=256.0)

    with torch.autocast("cpu", dtype=torch.float16):
        loss = 0.5 * (model(x) + 1).square().sum()
        scaler.scale(loss).backward()
        assert torch.is_autocast_enabled("cpu")
    scaler.step(optimizer)
    scaler.update()

    # The first Gram entry is 2 * 256**2. The scaled adjoint is only 512.
    # At zero, d(loss)/dx is (2, 2) and the shared bias derivative is 4.
    assert scaler.get_scale() == 256.0
    torch.testing.assert_close(x, torch.full_like(x, -0.125))
    assert model.layer.bias.item() == pytest.approx(-0.25)
