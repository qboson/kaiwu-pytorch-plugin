"""Check mask derivatives for channels with a shared baseline."""

from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


class ChannelTotal(nn.Module):
    """Accumulate a calibrated first channel and an unshifted second channel."""

    def __init__(self, baseline):
        super().__init__()
        self.baseline = baseline

    def forward(self, inputs):
        """Remove the sensor offset before summing over positions."""
        return (inputs[:, 0] - self.baseline).sum(1) + inputs[:, 1].sum(1)


@pytest.mark.parametrize("dtype,baseline", [(torch.float32, 2**20), (torch.float64, 2**50)])
def test_mask_update_matches_centered_quadratic(dtype, baseline):
    """One extra unit in a 64-position channel must survive mask reduction."""
    selector = FeatureSelectionWrapper(
        ChannelTotal(baseline), feature_dim=2, input_feature_axis=1, learnable_replacement=True
    ).to(dtype)
    with torch.no_grad():
        selector.replacement[0] = baseline
    inputs = torch.ones(1, 2, 64, dtype=dtype)
    inputs[:, 0] = baseline
    inputs[:, 0, 0] += 1
    target = inputs.new_tensor([64.0])
    data = [(inputs, target)]
    loss = nn.MSELoss()

    # The loss is (m0 + 64 m1 - 64)^2. Evaluate at m0 = m1 = 1.
    full = np.array([[2, 128], [128, 8192]])
    for mode, expected in (
        ("full", full),
        ("diagonal", np.diag(np.diag(full))),
        ("first_order", np.zeros_like(full)),
    ):
        gradient, hessian = selector.compute_mask_derivatives(data, loss, hessian_mode=mode)
        np.testing.assert_array_equal(gradient, [2, 128])
        np.testing.assert_array_equal(hessian, expected)

    errors = {}
    with torch.no_grad():
        for bits in product((0, 1), repeat=2):
            masked = selector.apply_mask(inputs, inputs.new_tensor(bits))
            errors[bits] = loss(selector.model(masked), target).item()
    selected = selector.update_mask(data, loss)
    assert tuple(selected) == min(errors, key=errors.get) == (0, 1)
    assert loss(selector(inputs), target).item() == 0


def test_fractional_mask_keeps_input_and_replacement_gradients():
    """Only the mask gradient combines contributions from both branches."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=2, learnable_replacement=True)
    with torch.no_grad():
        selector.replacement[0] = 2**20
    inputs = torch.ones(64, 2)
    inputs[:, 0] = 2**20
    inputs[0, 0] += 1
    inputs.requires_grad_()
    mask = torch.tensor([0.5, 0.25], requires_grad=True)
    result = selector.apply_mask(inputs, mask)
    assert result[0, 0].item() == 2**20 + 0.5
    result.sum().backward()
    torch.testing.assert_close(mask.grad, torch.tensor([1.0, 64.0]))
    torch.testing.assert_close(inputs.grad, mask.detach().expand_as(inputs))
    torch.testing.assert_close(selector.replacement.grad, torch.tensor([32.0, 48.0]))


def test_fractional_half_mask_preserves_small_replacement_gradient():
    """Reduce tiny half gradients before applying the feature weight."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=2, learnable_replacement=True)
    inputs = torch.ones(128, 2, dtype=torch.float16)
    mask = inputs.new_tensor([0.875, 0.125], requires_grad=True)
    result = selector.apply_mask(inputs, mask)
    result.backward(torch.full_like(result, 2.0**-23))
    expected = (1.0 - mask.detach().float()) * 2.0**-16
    torch.testing.assert_close(selector.replacement.grad, expected, rtol=0, atol=0)


def test_mask_update_preserves_a_small_calibrated_signal():
    """Rounding two products separately can reverse the decision to drop a feature."""
    selector = FeatureSelectionWrapper(nn.Identity(), 2, learnable_replacement=True)
    with torch.no_grad():
        selector.replacement[0] = 3.0
    inputs = torch.tensor([[3.0 + 2**-21, 1.0]])
    targets = torch.tensor([[63 / 64, 1.0]])

    def loss(values, expected):
        calibrated = (values[:, 0] - 3.0) * (9 * 2**19)
        return ((calibrated - expected[:, 0]).square() + (values[:, 1] - 1).square()).sum()

    # The loss is (9/4 m0 - 63/64)^2 + (m1 - 1)^2.
    data = [(inputs, targets)]
    gradient, hessian = selector.compute_mask_derivatives(data, loss)
    np.testing.assert_array_equal(gradient, [729 / 128, 0])
    np.testing.assert_array_equal(hessian, [[81 / 8, 0], [0, 2]])
    assert tuple(selector.update_mask(data, loss)) == (0, 1)


def test_opposite_signs_keep_finite_endpoints_and_derivatives():
    """The difference overflows, but both products and their sum fit."""
    selector = FeatureSelectionWrapper(nn.Identity(), 2, learnable_replacement=True)
    limit = torch.finfo(torch.float32).max
    selector.replacement.requires_grad_(False).fill_(-limit)
    inputs = torch.full((1, 2), limit)
    mask = torch.tensor([0.0, 1.0], requires_grad=True)
    output = selector.apply_mask(inputs, mask)
    torch.testing.assert_close(output, torch.tensor([[-limit, limit]]))
    (output * 0.25).sum().backward()
    torch.testing.assert_close(mask.grad, torch.full_like(mask, 0.5 * limit))


@pytest.mark.parametrize("dtype,scale", [(torch.float32, 2.0**20), (torch.float64, 2.0**50)])
def test_small_replacement_survives_opposite_readings(dtype, scale):
    """Two cancelling readings still differ from two replacements by 1/32."""
    selector = FeatureSelectionWrapper(
        ChannelTotal(0), 2, input_feature_axis=1, learnable_replacement=True, lambda_reg=1 / 64
    ).to(dtype)
    with torch.no_grad():
        selector.replacement[0] = 1 / 64
    inputs = torch.tensor([[[scale, -scale], [-1.0, -1.0]]], dtype=dtype)
    target = inputs.new_tensor([-3.0])
    data = [(inputs, target)]
    loss = nn.L1Loss()

    # On the unit square the loss is 3 + (1 - m0) / 32 - 2 * m1.
    gradient, hessian = selector.compute_mask_derivatives(data, loss)
    np.testing.assert_array_equal(gradient, [-1 / 32, -2])
    np.testing.assert_array_equal(hessian, np.zeros((2, 2)))
    assert tuple(selector.update_mask(data, loss)) == (1, 1)
    assert loss(selector(inputs), target).item() == 1


@pytest.mark.parametrize("learnable", [False, True])
def test_zero_sum_channel_does_not_displace_the_signal(learnable):
    """A signed channel with exactly zero total should have no influence."""
    selector = FeatureSelectionWrapper(
        ChannelTotal(0), 2, input_feature_axis=1, max_selected_features=1,
        learnable_replacement=learnable,
    )
    inputs = torch.zeros(1, 2, 1024)
    inputs[0, 0, :341] = 16384
    inputs[0, 0, 341:682] = -5000
    inputs[0, 0, 682:1023] = -11384
    inputs[0, 1, 0] = 0.04
    target = torch.tensor([0.05])
    data = [(inputs, target)]
    loss = nn.MSELoss()

    # Loss depends only on the second channel: (0.04 m1 - 0.05)^2.
    gradient, hessian = selector.compute_mask_derivatives(data, loss)
    np.testing.assert_allclose(gradient, [0, -0.0008], rtol=1e-6)
    np.testing.assert_allclose(hessian, [[0, 0], [0, 0.0032]], rtol=1e-6)
    assert tuple(selector.update_mask(data, loss)) == (0, 1)
    assert loss(selector(inputs), target).item() == pytest.approx(0.0001)
