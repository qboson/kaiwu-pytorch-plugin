"""Inspect the same objective that AIFS sends to its configured solver."""

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.aifs import plugin


def test_build_mask_qubo_returns_the_actual_objective_without_solving(monkeypatch):
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, 2.0]]))
    wrapper = FeatureSelectionWrapper(layer, 2, lambda_reg=0.2)
    samples = [(torch.eye(2), torch.tensor([[1.0], [0.0]]))]
    calls = []

    def solve(quadratic, linear, initial, solver, **kwargs):
        calls.append((quadratic.copy(), linear.copy()))
        return np.array([1, 0])

    monkeypatch.setattr(plugin, "solve_qubo", solve)
    quadratic, linear = wrapper.build_mask_qubo(samples, nn.MSELoss())

    assert not calls
    np.testing.assert_array_equal(wrapper.get_support(), [True, True])
    np.testing.assert_allclose(quadratic, np.diag([1.0, 4.0]))
    np.testing.assert_allclose(linear, [-0.8, 0.2])
    np.testing.assert_array_equal(wrapper.update_mask(samples, nn.MSELoss()), [1, 0])
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], quadratic)
    np.testing.assert_array_equal(calls[0][1], linear)


def test_inspection_previews_next_ema_without_advancing_history(monkeypatch):
    model = nn.Linear(2, 1, bias=False)
    nn.init.ones_(model.weight)
    wrapper = FeatureSelectionWrapper(model, 2, ema_decay=0.5)
    first = [(torch.eye(2), torch.zeros(2, 1))]
    second = [(torch.zeros(2, 2), torch.zeros(2, 1))]
    recorded = []

    def solve(quadratic, linear, initial, solver, **kwargs):
        recorded.append((quadratic.copy(), linear.copy()))
        return initial

    monkeypatch.setattr(plugin, "solve_qubo", solve)
    wrapper.update_mask(first, nn.MSELoss())
    for _ in range(2):
        preview = wrapper.build_mask_qubo(second, nn.MSELoss())
        np.testing.assert_allclose(preview[0], 0.5 * recorded[0][0])
    wrapper.update_mask(second, nn.MSELoss())
    for submitted, expected in zip(recorded[1], preview):
        np.testing.assert_allclose(submitted, expected)
