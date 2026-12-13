"""Held-out reports should neither consume training data nor repeat predictions."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture
def entry(monkeypatch):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_per_digit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("validation_only", [True, False])
def test_heldout_confusions(entry, monkeypatch, tmp_path, validation_only):
    monkeypatch.setattr(sys, "argv", ["ep", "--evaluate", "run.pt", "--class-report"])
    args = entry._parse_args()
    model = torch.nn.Linear(1, 1)
    calls = []

    def predict(x, sampler):
        calls.append(len(x))
        return x[:, 0].long()

    def loaders(config, path, include_test):
        assert include_test == (not validation_only)
        data = TensorDataset(torch.tensor([[1.], [1.], [3.], [3.]]), torch.tensor([1, 1, 1, 3]))
        return None, DataLoader(data, batch_size=3), DataLoader(data, batch_size=4) if include_test else None

    model.equilibrate = predict
    monkeypatch.setattr(entry, "_loaders", loaders)
    monkeypatch.setattr(entry, "_build_model", lambda cfg: model)
    monkeypatch.setattr(entry, "_readout", lambda model, states: states)
    monkeypatch.setattr(entry, "SimulatedAnnealingOptimizer", Mock())
    checkpoint = {"state_dict": model.state_dict(), "epoch": 2, "eval_sampler": {},
                  "config": {"validation_only": validation_only}}
    entry._evaluate(args, checkpoint, tmp_path)
    report = json.loads((tmp_path / "class_report.json").read_text())
    assert ("test" in report) == (not validation_only)
    assert calls == ([3, 1] if validation_only else [3, 1, 4])
    val = report["validation"]
    assert val["confusion"][1][3] == 1 and val["confusion"][3][1] == 0
    assert val["support"][1] == 3 and val["recall"][0] is None
    assert val["accuracy"] == 0.75
    assert val["balanced_accuracy"] == pytest.approx(5 / 6)


def test_requires_checkpoint(entry, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ep", "--class-report"])
    with pytest.raises(SystemExit) as exc:
        entry._parse_args()
    assert exc.value.code == 2
