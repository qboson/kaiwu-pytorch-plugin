"""Precision of feature selection from low-precision observations."""

from itertools import product
from types import MethodType

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_quadratic_mask_update_matches_exhaustive_search(dtype):
    """A single atypical row breaks the tie between the two features."""
    selector = FeatureSelectionWrapper(
        nn.Identity(), 2, lambda_reg=1.5, min_selected_features=0
    )
    inputs = torch.ones(512, 2, dtype=dtype)
    inputs[0] = torch.tensor([1.0625, 0.9375])
    targets = torch.full_like(inputs, 2)
    batches = [(inputs, targets)]

    def loss(output, target):
        assert output.dtype == dtype
        return (output.double() - target.double()).square().mean()

    def objective(bits):
        masked = inputs.double() * torch.tensor(bits)
        return (masked - targets.double()).square().mean().item() + 1.5 * sum(bits)

    best = min(product((0, 1), repeat=2), key=objective)
    assert best == (1, 0)
    selected = selector.update_mask(batches, loss)
    np.testing.assert_array_equal(selected, best)
    np.testing.assert_array_equal(selector.get_support(), best)


@pytest.mark.parametrize("mode", ["full", "diagonal", "first_order"])
def test_mask_derivatives_with_learned_replacement(mode):
    """Large opposing broadcast sums must cancel before narrowing."""
    selector = FeatureSelectionWrapper(
        nn.Identity(), 2, input_feature_axis=1, learnable_replacement=True
    )
    with torch.no_grad():
        selector.replacement.fill_(255.01)  # Rounds to 255 at the model boundary.
        selector.mask[1] = 0
    inputs = torch.full((8, 2, 64), 256, dtype=torch.float16)
    targets = torch.full_like(inputs, 254)

    def loss(output, target):
        assert output.dtype == inputs.dtype
        assert torch.equal(output, selector(inputs))
        return 0.5 * (output.float() - target.float()).square().sum()

    gradient, hessian = selector.compute_mask_derivatives(
        [(inputs, targets)], loss, hessian_mode=mode, hessian_chunk_size=1
    )
    # Each of 512 observations has slope 256 - 255 = 1 in both mask bits.
    np.testing.assert_array_equal(gradient, [1024, 512])
    expected = np.eye(2) * (0 if mode == "first_order" else 512)
    np.testing.assert_array_equal(hessian, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_coupled_mask_curvature_preserves_small_terms(dtype):
    """Compare a dense Hessian to the Gram matrix of the actual features."""
    selector = FeatureSelectionWrapper(nn.Identity(), 2).to(dtype)
    inputs = torch.ones(512, 2, dtype=dtype)
    inputs[0, 0] += 2**-30 if dtype == torch.float64 else 0.0625
    targets = torch.zeros(512, dtype=dtype)

    def loss(output, target):
        return 0.5 * (output.double().sum(dim=1) - target.double()).square().sum()

    gradient, hessian = selector.compute_mask_derivatives([(inputs, targets)], loss)
    values = inputs.double().numpy()
    gram = values.T @ values
    np.testing.assert_array_equal(hessian, gram)
    np.testing.assert_array_equal(gradient, gram.sum(axis=1))


def test_explicit_fractional_mask_keeps_forward_rounding():
    """Enabling gradients on a caller's mask must not change its forward value."""
    selector = FeatureSelectionWrapper(nn.Identity(), 1)
    values = torch.tensor([[3.0]], dtype=torch.float16)
    mask = torch.tensor([0.1], requires_grad=True)
    expected = values * mask.detach().half()
    torch.testing.assert_close(selector.apply_mask(values, mask), expected, rtol=0, atol=0)


@pytest.mark.parametrize("on_instance", [False, True])
def test_derivatives_use_overridden_mask_rule(on_instance):
    """Differentiate the same custom transformation used for prediction."""

    class ComplementSelector(FeatureSelectionWrapper):
        """Select features outside the provided support."""

        def apply_mask(self, input_feature, mask=None):
            active = self.mask if mask is None else mask
            return input_feature * (1 - active.to(input_feature.dtype))

    if on_instance:
        selector = FeatureSelectionWrapper(nn.Identity(), 1)
        selector.apply_mask = MethodType(ComplementSelector.apply_mask, selector)
    else:
        selector = ComplementSelector(nn.Identity(), 1)
    values = torch.tensor([[3.0]], dtype=torch.float16)
    gradient, _ = selector.compute_mask_derivatives(
        [(values, values)], nn.MSELoss(), hessian_mode="first_order"
    )
    np.testing.assert_array_equal(gradient, [18])
