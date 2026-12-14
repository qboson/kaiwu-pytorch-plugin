"""Check forecast errors by lead across unequal test batches."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


def test_report_weights_all_examples_and_features_at_each_hour():
    pytest.importorskip("pandas", exc_type=ImportError)
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_horizon_common", path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)

    class Forecast(torch.nn.Module):
        deq = SimpleNamespace(get_last_stats=lambda: {"forward_nstep": 1})

        def forward(self, history):
            return history

    errors = torch.tensor([
        [[1., -1.], [1., 1.]],
        [[1.,  1.], [2., 2.]],
        [[4., -2.], [3., 3.]],
    ])
    loader = DataLoader(TensorDataset(errors, torch.zeros_like(errors)), batch_size=2)
    result = common.evaluate(Forecast(), loader, by_horizon=True)

    assert result["by_horizon"] == [
        {"lead_hour": 1, "mse": 4., "mae": pytest.approx(5 / 3)},
        {"lead_hour": 2, "mse": pytest.approx(14 / 3), "mae": 2.},
    ]
    aggregate = common.evaluate(Forecast(), loader)
    assert aggregate == {key: result[key] for key in ("mse", "mae", "steps")}
