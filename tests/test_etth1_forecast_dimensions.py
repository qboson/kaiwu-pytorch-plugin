"""ETTh1 window dimensions are shared by training and checkpoint inference."""

import sys
from pathlib import Path

import pytest
import torch


@pytest.fixture
def scripts(monkeypatch):
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple"
    monkeypatch.syspath_prepend(str(path))
    import simple_forecast_example as forecast
    import simple_train_example as train
    return train, forecast


def test_round_trip_dimensions(scripts, monkeypatch, tmp_path):
    train, forecast = scripts
    history, target = torch.rand(2, 5, 2), torch.rand(2, 3, 2)
    requested = []

    def loaders(_path, seq_len, pred_len):
        requested.append((seq_len, pred_len))
        return {split: [(history, target)] for split in ("train", "val", "test")}

    checkpoint = tmp_path / "weights.pt"
    flags = ["--sampler", "anderson", "--checkpoint", str(checkpoint)]
    monkeypatch.setattr(train, "build_loaders", loaders)
    monkeypatch.setattr(forecast, "build_loaders", loaders)
    monkeypatch.setattr(sys, "argv", ["train", *flags, "--lookback", "5", "--horizon", "3",
                                     "--epochs", "1", "--max-train-batches", "1"])
    train.main()
    monkeypatch.setattr(sys, "argv", ["forecast", *flags])
    forecast.main()
    assert requested == [(5, 3), (5, 3)]


@pytest.mark.parametrize("flags", [["--lookback", "1"], ["--horizon", "0"],
                                    ["--lookback", "9000"], ["--horizon", "3000"]])
def test_reject_impossible_windows(scripts, monkeypatch, flags):
    train, _ = scripts
    monkeypatch.setattr(sys, "argv", ["train", *flags])
    with pytest.raises(SystemExit):
        train.parse_args()
