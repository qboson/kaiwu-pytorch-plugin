"""Regression tests for compute_mask_derivatives and update_mask under torch.no_grad."""

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


def test_compute_mask_derivatives_and_update_mask_under_no_grad():
    """compute_mask_derivatives and update_mask must work inside torch.no_grad()."""
    torch.manual_seed(0)
    model = nn.Linear(3, 1, bias=False)
    selector = FeatureSelectionWrapper(
        model,
        feature_dim=3,
        cardinality_k=1,
        solver="local_search",
        min_selected_features=1,
        max_selected_features=2,
    )
    x = torch.eye(3)
    y = torch.tensor([[2.0], [0.0], [-1.0]])

    grad_ref, hess_ref = selector.compute_mask_derivatives([(x, y)], nn.MSELoss())
    with torch.no_grad():
        grad_ng, hess_ng = selector.compute_mask_derivatives([(x, y)], nn.MSELoss())
        mask = selector.update_mask([(x, y)], nn.MSELoss())

    np.testing.assert_allclose(grad_ng, grad_ref)
    np.testing.assert_allclose(hess_ng, hess_ref)
    assert set(mask.tolist()).issubset({0.0, 1.0})
