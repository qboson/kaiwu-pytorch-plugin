"""Regression tests for FeatureSelectionWrapper grad handling and input validation."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def test_update_mask_and_derivatives_work_inside_no_grad():
    """Calling compute_mask_derivatives() / update_mask() inside torch.no_grad() must succeed."""
    model = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, 0.0, -1.0]]))
    selector = FeatureSelectionWrapper(
        model,
        feature_dim=3,
        lambda_reg=0.1,
        min_selected_features=1,
        max_selected_features=2,
        solver="local_search",
    )
    x = torch.eye(3)
    y = torch.tensor([[2.0], [0.0], [-1.0]])
    loader = [(x, y)]
    loss_fn = nn.MSELoss()

    expected_grad, expected_hess = selector.compute_mask_derivatives(loader, loss_fn)
    with torch.no_grad():
        grad_ng, hess_ng = selector.compute_mask_derivatives(loader, loss_fn)
        selected = selector.update_mask(loader, loss_fn)

    np.testing.assert_allclose(grad_ng, expected_grad)
    np.testing.assert_allclose(hess_ng, expected_hess)
    assert selected.shape == (3,)
    assert 1 <= int(selected.sum()) <= 2


def test_constructor_validates_model_bounds_and_solver():
    """Constructor must enforce documented TypeError/ValueError contracts."""
    with pytest.raises(TypeError, match="nn.Module"):
        FeatureSelectionWrapper("not_a_module", feature_dim=3)

    with pytest.raises(ValueError, match="feature_dim"):
        FeatureSelectionWrapper(nn.Linear(3, 1), feature_dim=0)

    with pytest.raises(ValueError, match="max_selected_features"):
        FeatureSelectionWrapper(nn.Linear(3, 1), feature_dim=3, max_selected_features=4)

    with pytest.raises(ValueError, match="min_selected_features"):
        FeatureSelectionWrapper(
            nn.Linear(3, 1),
            feature_dim=4,
            min_selected_features=3,
            max_selected_features=1,
        )

    with pytest.raises(ValueError, match="cardinality_k"):
        FeatureSelectionWrapper(nn.Linear(3, 1), feature_dim=3, cardinality_k=5)

    with pytest.raises(ValueError, match="Unsupported solver"):
        FeatureSelectionWrapper(nn.Linear(3, 1), feature_dim=3, solver="unknown_solver")
