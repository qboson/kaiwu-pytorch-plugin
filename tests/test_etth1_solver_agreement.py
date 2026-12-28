"""Paired ETTh1 comparison must expose disagreement hidden by equal MSE."""

import importlib
from pathlib import Path

import pytest
import torch


class Shift(torch.nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.offset = offset
        self.seen = []

    def forward(self, history):
        assert not self.training and not torch.is_grad_enabled()
        self.seen.extend(history[:, 0, 0].tolist())
        return history + self.offset


def test_comparison_trims_both_solvers_to_the_same_windows(monkeypatch):
    pytest.importorskip("pandas")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/qdeq/simple"))
    compare = importlib.import_module("compare_solvers").compare
    def batches():
        for start in (0, 2):
            x = torch.arange(start, start + 2).float().view(2, 1, 1)
            yield x, x
        pytest.fail("comparison read beyond the requested windows")

    reference, candidate = Shift(-1), Shift(1)
    report = compare(reference, candidate, batches(), 3)
    assert reference.seen == candidate.seen == [0, 1, 2]
    assert report == {"windows": 3, "reference_mse": 1, "candidate_mse": 1,
                      "candidate_wins": 0, "ties": 3, "prediction_rmse": 2,
                      "maximum_prediction_difference": 2}
    with pytest.raises(ValueError, match="one test window"):
        compare(reference, candidate, [])


def test_cli_restores_both_models(monkeypatch, tmp_path, capsys):
    import json
    import sys

    pytest.importorskip("pandas")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/qdeq/simple"))
    command = importlib.import_module("compare_solvers")
    model = command.DEQForecaster(5, 3, None, command.build_config())
    checkpoint = tmp_path / "simple.pt"
    torch.save({"state_dict": model.state_dict()}, checkpoint)
    history, target = torch.rand(2, 5, 2), torch.rand(2, 3, 2)

    def loaders(path, seq_len, pred_len):
        assert (seq_len, pred_len) == (5, 3)
        return {"test": [(history, target)]}

    monkeypatch.setattr(command, "build_loaders", loaders)
    monkeypatch.setattr(sys, "argv", ["compare", "--checkpoint", str(checkpoint),
                                      "--candidate", "anderson", "--max-windows", "1"])
    command.main()
    report = json.loads(capsys.readouterr().out)
    assert report["windows"] == report["ties"] == 1
    assert report["prediction_rmse"] == 0
