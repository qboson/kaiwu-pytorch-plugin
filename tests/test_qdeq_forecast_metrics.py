"""Offline checks for the ETTh1 example's forecast and target dimensions."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture
def example():
    """Load the example without modifying the package import path."""
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(example, horizon, target_shape):
    """Forecast ones against zero targets, with a short final batch."""
    model = example.DEQForecaster(
        4, horizon, None, example.QDEQConfig(f_thres=3), d_model=4, n_heads=1, d_ff=4
    )
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    dataset = TensorDataset(torch.ones(3, 4, 2), torch.zeros(3, *target_shape))
    return example.evaluate(model, DataLoader(dataset, batch_size=2))


@pytest.mark.parametrize("horizon,target_shape", [(3, (1, 2)), (1, (3, 2)), (3, (3, 1))])
def test_reject_broadcastable_forecasts(example, horizon, target_shape):
    """One-step or single-variable labels must not be repeated implicitly."""
    with pytest.raises(ValueError, match="forecast shape.*target shape"):
        score(example, horizon, target_shape)


def test_matching_forecast_with_partial_batch(example):
    metrics = score(example, 3, (3, 2))
    assert metrics["mse"] == metrics["mae"] == 1.0
