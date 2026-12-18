"""The printed fine-tuning loss should be invariant to a short last batch."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def classifier(monkeypatch):
    pytest.importorskip("seaborn")
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("digits_dbn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SupervisedDBNClassification


@pytest.mark.parametrize("batch_size", [2, 3])
def test_reported_cross_entropy(classifier, monkeypatch, capsys, batch_size):
    model = classifier(batch_size=batch_size, learning_rate=0.0, n_iter_backprop=10)
    model.fine_tune_network = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.fine_tune_network.weight.copy_(torch.eye(2))
    features = torch.tensor([[4., 0.], [0., 4.], [6., 0.]])
    labels = torch.tensor([0, 1, 1])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(features, labels),
                                        batch_size=batch_size)
    monkeypatch.setattr(model, "_create_data_loader", lambda *args, **kwargs: loader)

    model._train_fine_tune_network(features, labels)
    reference = torch.nn.functional.cross_entropy(features, labels).item()
    assert f"Loss: {reference:.4f}, Accuracy: 66.67%" in capsys.readouterr().out
