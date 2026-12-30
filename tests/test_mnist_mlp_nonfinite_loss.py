"""A poisoned MLP batch must not update Adam or win checkpoint selection."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def classifier(monkeypatch):
    """Load the classifier without optional image or FID dependencies."""
    pytest.importorskip("tqdm")
    pytest.importorskip("sklearn")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("mnist_classifier", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "utils.helpers", SimpleNamespace(plot_training_curves=None))
    spec.loader.exec_module(module)
    return module.MLPClassifier.__new__(module.MLPClassifier)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_training_batch_does_not_advance_adam(classifier, value):
    model = torch.nn.Linear(1, 2)
    initial = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters())
    batch = (torch.tensor([[value]]), torch.tensor([0]))
    with pytest.raises(FloatingPointError, match="training"):
        classifier._train_mlp_epoch(model, [batch], optimizer, torch.nn.CrossEntropyLoss(), "cpu")
    assert not optimizer.state
    for parameter, expected in zip(model.parameters(), initial):
        torch.testing.assert_close(parameter, expected)


def test_invalid_logits_cannot_score_as_correct_class_zero(classifier):
    model = torch.nn.Linear(1, 2)
    batch = (torch.full((2, 1), float("nan")), torch.zeros(2, dtype=torch.long))
    with pytest.raises(FloatingPointError, match="validation"):
        classifier._eval_mlp_epoch(model, [batch], torch.nn.CrossEntropyLoss(), "cpu")


def test_zero_logits_are_valid(classifier):
    model = torch.nn.Linear(1, 2, bias=False)
    batch = (torch.zeros(2, 1), torch.zeros(2, dtype=torch.long))
    accuracy, loss = classifier._eval_mlp_epoch(model, [batch], torch.nn.CrossEntropyLoss(), "cpu")
    assert accuracy == 100.0
    assert loss == pytest.approx(0.69314718)
