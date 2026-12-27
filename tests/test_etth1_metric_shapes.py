"""The ETTh1 evaluation denominator must cover exactly the forecast elements."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("pandas")

EXAMPLE = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
SPEC = importlib.util.spec_from_file_location("etth1_metrics", EXAMPLE)
etth1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(etth1)


def forecaster(horizon):
    """Use the offline Anderson solver and predict the history mean."""
    model = etth1.DEQForecaster(
        2, horizon, None, etth1.QDEQConfig(f_thres=3), d_model=4, n_heads=1, d_ff=8
    )
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    return model


@pytest.mark.parametrize("horizon,target_steps,channels", [(4, 1, 2), (1, 4, 2), (4, 4, 1)])
def test_evaluate_rejects_broadcastable_forecasts(horizon, target_steps, channels):
    history = torch.tensor([[[-1.0, -1.0], [1.0, 1.0]]]).repeat(3, 1, 1)
    target = torch.ones(3, target_steps, channels)
    loader = DataLoader(TensorDataset(history, target), batch_size=2)
    with pytest.raises(ValueError, match="forecast.*target"):
        etth1.evaluate(forecaster(horizon), loader)


@pytest.mark.parametrize("horizon", [1, 4])
def test_evaluate_weights_the_short_last_batch_by_element(horizon):
    history = torch.tensor([[[-1.0], [1.0]]]).repeat(3, 1, 1)
    target = torch.tensor([1.0, 2.0, 3.0]).view(3, 1, 1).expand(-1, horizon, -1)
    loader = DataLoader(TensorDataset(history, target), batch_size=2)
    metrics = etth1.evaluate(forecaster(horizon), loader)
    assert metrics["mse"] == pytest.approx(14 / 3)
    assert metrics["mae"] == pytest.approx(2.0)
