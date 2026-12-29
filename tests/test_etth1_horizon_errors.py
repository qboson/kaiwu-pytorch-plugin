"""Check forecast errors by lead across unequal test batches."""

import importlib.util
import json
from pathlib import Path
import sys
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


def test_training_cli_writes_only_the_documented_json_fields(tmp_path, monkeypatch):
    pytest.importorskip("pandas", exc_type=ImportError)
    folder = Path(__file__).resolve().parents[1] / "example" / "qdeq" / "simple"
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "etth1_common", raising=False)
    spec = importlib.util.spec_from_file_location("etth1_report_training", folder / "simple_train_example.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    class Forecaster(torch.nn.Module):
        def __init__(self, *_args):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))
            self.deq = SimpleNamespace(get_last_stats=lambda: {"forward_nstep": 1, "backward_nstep": 1})

        def forward(self, history):
            return self.scale * history

    history = torch.tensor([[[1.], [-3.]], [[-1.], [3.]], [[4.], [3.]]])
    loader = DataLoader(TensorDataset(history, torch.zeros_like(history)), batch_size=2)
    monkeypatch.setattr(cli, "build_loaders", lambda _path: dict.fromkeys(("train", "val", "test"), loader))
    monkeypatch.setattr(cli, "DEQForecaster", Forecaster)
    report = tmp_path / "reports" / "test.json"
    checkpoint = tmp_path / "weights.pt"
    monkeypatch.setattr(sys, "argv", [
        "simple_train_example.py", "--sampler", "anderson", "--lr", "0", "--epochs", "1",
        "--max-train-batches", "1", "--checkpoint", str(checkpoint), "--horizon-report", str(report),
    ])
    cli.main()

    assert json.loads(report.read_text(encoding="utf-8")) == {
        "split": "test", "units": "standardized",
        "hours": [{"lead_hour": 1, "mse": 6., "mae": 2.}, {"lead_hour": 2, "mse": 9., "mae": 3.}],
    }
