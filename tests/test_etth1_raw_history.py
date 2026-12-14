"""Portable ETTh1 forecasts reuse the train split's feature statistics."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1] / "example/qdeq/simple"


def load_example(name, monkeypatch):
    pytest.importorskip("pandas", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(ROOT))
    spec = importlib.util.spec_from_file_location(f"history_{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loaders_expose_only_the_training_statistics(tmp_path, monkeypatch):
    common = load_example("etth1_common", monkeypatch)
    monkeypatch.setattr(common, "TRAIN_ROWS", 8)
    monkeypatch.setattr(common, "VAL_ROWS", 4)
    monkeypatch.setattr(common, "TEST_ROWS", 4)
    path = tmp_path / "series.csv"
    path.write_text("date,a,b\n" + "\n".join(f"{i},{i},{2 * i}" for i in range(16)), encoding="utf-8")
    train = common.build_loaders(path, seq_len=3, pred_len=2, eval_stride=1)["train"].dataset
    assert train.normalization["columns"] == ["a", "b"]
    np.testing.assert_allclose(train.normalization["mean"], [3.5, 7.])


def test_cli_forecasts_in_original_units_with_reordered_columns(tmp_path, monkeypatch, capsys):
    entry = load_example("simple_raw_forecast", monkeypatch)
    history = tmp_path / "recent.csv"
    history.write_text("date,b,a\n" + "hour,26,5\n" * 96, encoding="utf-8")
    checkpoint = tmp_path / "portable.pt"
    torch.save({"state_dict": {}, "normalization": {
        "columns": ["a", "b"], "mean": [3., 20.], "scale": [2., 3.],
    }}, checkpoint)

    class Forecaster(torch.nn.Module):
        def __init__(self, *_args):
            super().__init__()

        def forward(self, inputs):
            assert not self.training
            torch.testing.assert_close(inputs[0, 0], torch.tensor([1., 2.]))
            return inputs + 1

    monkeypatch.setattr(entry, "DEQForecaster", Forecaster)
    monkeypatch.setattr(entry, "build_sampler", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [
        "forecast", "--history-csv", str(history), "--checkpoint", str(checkpoint),
        "--sampler", "anderson",
    ])
    entry.main()

    report = json.loads(capsys.readouterr().out)
    assert report["columns"] == ["a", "b"]
    assert len(report["forecast"]) == 96
    assert report["forecast"][0] == [7., 29.]


def test_raw_history_explains_missing_checkpoint_metadata(tmp_path, monkeypatch):
    entry = load_example("simple_raw_forecast", monkeypatch)
    with pytest.raises(ValueError, match="checkpoint with training normalization"):
        entry._raw_history(tmp_path / "unneeded.csv", None, 96)
