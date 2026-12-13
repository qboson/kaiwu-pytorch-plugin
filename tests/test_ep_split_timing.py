"""Evaluation phases own their sampler statistics."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


def test_evaluation_does_not_store_timers_on_model(monkeypatch):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_entry", path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    model = torch.nn.Linear(1, 1)
    model._sa_seconds, model._sa_calls = 123.0, 987

    def equilibrate(inputs, sampler):
        sampler.solve(None)
        return inputs

    factory = Mock(side_effect=lambda **settings: Mock())
    monkeypatch.setattr(entry, "SimulatedAnnealingOptimizer", factory)
    monkeypatch.setattr(entry, "_readout", lambda model, states: states.flatten())
    monkeypatch.setattr(model, "equilibrate", equilibrate, raising=False)
    rows = TensorDataset(torch.zeros(3, 1), torch.tensor([0, 1, 0]))
    train = DataLoader(rows, batch_size=2)
    val = DataLoader(rows, batch_size=3)
    metrics = entry._metrics(model, {}, train, val)
    assert metrics["eval_sa_calls"] == 3
    assert metrics["train_accuracy"] == metrics["val_accuracy"] == 2 / 3
    assert (model._sa_seconds, model._sa_calls) == (123.0, 987)
    test = entry._test_metrics(model, {}, val)
    assert test["test_sa_calls"] == 1
    assert test["test_accuracy"] == 2 / 3
    assert test["test_seconds"] == pytest.approx(test["test_sa_seconds"] + test["test_non_sa_seconds"])
    assert factory.call_count == 3
    assert (model._sa_seconds, model._sa_calls) == (123.0, 987)
