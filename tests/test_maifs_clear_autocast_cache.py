"""Regression tests for clearing autocast cache after optimizer.step() in fit_weights."""

import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


def test_fit_weights_clears_autocast_cache_after_step(monkeypatch):
    """fit_weights must call torch.clear_autocast_cache() after each optimizer.step()."""
    calls = []
    orig_clear = torch.clear_autocast_cache

    def _spy_clear():
        calls.append(True)
        orig_clear()

    monkeypatch.setattr(torch, "clear_autocast_cache", _spy_clear)

    selector = FeatureSelectionWrapper(nn.Linear(3, 1), feature_dim=3, cardinality_k=1)
    opt = torch.optim.SGD(selector.parameters(), lr=0.01)
    x = torch.randn(4, 3)
    y = torch.randn(4, 1)
    selector.fit_weights([(x, y), (x, y)], nn.MSELoss(), opt, train_epochs=1)

    assert len(calls) == 2
