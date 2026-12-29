"""Regression tests for mask-independent losses in FeatureSelectionWrapper."""

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


class _BiasOnlyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bias.expand(x.size(0), 1)


def test_compute_mask_derivatives_bias_only_model_returns_zeros():
    """A model ignoring its input should produce zero mask gradient and Hessian."""
    selector = FeatureSelectionWrapper(
        _BiasOnlyModel(),
        feature_dim=3,
        cardinality_k=1,
        solver="local_search",
        min_selected_features=1,
        max_selected_features=2,
    )
    x = torch.eye(3)
    y = torch.zeros(3, 1)

    grad, hess = selector.compute_mask_derivatives([(x, y)], nn.MSELoss())
    np.testing.assert_array_equal(grad, np.zeros(3))
    np.testing.assert_array_equal(hess, np.zeros((3, 3)))
