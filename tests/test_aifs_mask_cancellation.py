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
