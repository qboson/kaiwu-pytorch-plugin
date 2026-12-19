"""Interval radii depend on validation residuals, including partial final batches."""

import importlib
import json
from pathlib import Path
import sys

import pytest
import torch


@pytest.fixture
def entry(monkeypatch):
    pytest.importorskip("pandas", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/qdeq/simple"))
    return importlib.import_module("evaluate_intervals")


def batch(values):
    targets = torch.tensor(values, dtype=torch.float32)
    return torch.zeros_like(targets), targets


def test_separate_lead_and_feature_radii(entry):
    val = [batch([[[1, 6], [0, 9]], [[2, 4], [8, 0]]]), batch([[[30, 2], [6, 3]]])]
    test = [batch([[[2, 5], [6, 4]]]), batch([[[20, 4], [7, 3]]])]
    result = entry.evaluate_intervals(torch.nn.Identity(), val, test, 0.6)
    assert result["radius"] == [[2, 4], [6, 3]]
    assert result["coverage"] == 4 / 8
    assert result["mean_width"] == 7.5
    assert (result["validation_windows"], result["test_windows"]) == (3, 2)


def test_missing_calibration_or_test_windows(entry):
    data = [batch([[[1]]])]
    with pytest.raises(ValueError, match="validation window"):
        entry.evaluate_intervals(torch.nn.Identity(), [], data, 0.9)
    with pytest.raises(ValueError, match="test window"):
        entry.evaluate_intervals(torch.nn.Identity(), data, [], 0.9)


def test_cli_uses_checkpoint_and_chronological_splits(entry, monkeypatch, tmp_path, capsys):
    model = entry.DEQForecaster(4, 2, None, entry.build_config())
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    path = tmp_path / "weights.pt"
    torch.save({"state_dict": model.state_dict(), "sampler": "anderson"}, path)

    def loaders(_path, seq_len, pred_len):
        assert (seq_len, pred_len) == (4, 2)
        inputs = torch.zeros(1, 4, 1)
        return {"val": [(inputs, torch.tensor([[[2.0], [4.0]]]))],
                "test": [(inputs, torch.tensor([[[2.0], [5.0]]]))]}

    monkeypatch.setattr(entry, "build_loaders", loaders)
    monkeypatch.setattr(sys, "argv", ["intervals", "--checkpoint", str(path)])
    entry.main()
    report = json.loads(capsys.readouterr().out)
    assert report["radius"] == [[2.0], [4.0]]
    assert report["coverage"] == 0.5
