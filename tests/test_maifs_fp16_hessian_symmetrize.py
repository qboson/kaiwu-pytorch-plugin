"""Regression tests for FP16 Hessian symmetrization without overflow in MAIFS."""

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


class _LargeDiagonalQuad(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_fp16_hessian_symmetrization_does_not_overflow():
    """Large finite FP16 diagonal Hessian (~36864) must not overflow when symmetrized."""
    selector = FeatureSelectionWrapper(
        _LargeDiagonalQuad(),
        feature_dim=2,
        cardinality_k=1,
        solver="local_search",
    ).half()
    x = torch.ones((1, 2), dtype=torch.float16)
    y = torch.zeros((1, 2), dtype=torch.float16)

    def _loss_fn(pred, target):
        del target
        return 18432.0 * (pred ** 2).sum()

    _, hess = selector.compute_mask_derivatives([(x, y)], _loss_fn)
    assert np.all(np.isfinite(hess))
    np.testing.assert_allclose(np.diag(hess), [36864.0, 36864.0], rtol=1e-3)
