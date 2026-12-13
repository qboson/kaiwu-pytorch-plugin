"""Downstream estimators can consume just the selected channels."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def test_selected_columns_match_full_linear_output_and_gradient():
    linear = nn.Linear(4, 2, dtype=torch.float64)
    selector = FeatureSelectionWrapper(linear, 4)
    selector.mask.copy_(torch.tensor([0., 1., 0., 1.]))
    x = torch.arange(12, dtype=torch.float64).reshape(3, 4).requires_grad_()
    compact = selector.select_features(x)
    torch.testing.assert_close(compact, x[:, selector.selected_indices().tolist()])
    reduced = nn.functional.linear(compact, linear.weight[:, [1, 3]], linear.bias)
    full = selector(x)
    torch.testing.assert_close(reduced, full)
    torch.testing.assert_close(torch.autograd.grad(reduced.sum(), x)[0],
                               torch.autograd.grad(full.sum(), x)[0])


@pytest.mark.parametrize("axis", [1, -2])
def test_channel_order_and_empty_selection(axis):
    selector = FeatureSelectionWrapper(nn.Identity(), 3, input_feature_axis=axis,
                                       min_selected_features=0)
    x = torch.arange(24).view(2, 4, 3).transpose(1, 2)
    selector.mask.copy_(torch.tensor([1., 0., 1.]))
    torch.testing.assert_close(selector.select_features(x), x[:, [0, 2], :])
    selector.mask.zero_()
    assert selector.select_features(x).shape == (2, 0, 4)
    with pytest.raises(ValueError, match="expected 3"):
        selector.select_features(x[:, :2])
