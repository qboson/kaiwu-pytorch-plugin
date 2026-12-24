"""MLP training inside an outer autocast scope must observe optimizer updates."""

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


def _run(classifier, cache):
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    criterion = torch.nn.CrossEntropyLoss()
    batch = (torch.ones(2, 1), torch.ones(2, dtype=torch.long))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
        training = classifier._train_mlp_epoch(model, [batch] * 3, optimizer, criterion, "cpu")
        validation = classifier._eval_mlp_epoch(model, [batch], criterion, "cpu")
        assert torch.is_autocast_cache_enabled() == cache
    return model.weight.detach(), training, validation


def test_each_batch_sees_the_latest_update(classifier):
    expected, train, validation = _run(classifier, False)
    actual, cached_train, cached_validation = _run(classifier, True)
    torch.testing.assert_close(actual, expected)
    assert cached_train == pytest.approx(train)
    assert cached_validation == pytest.approx(validation)


def test_validation_observes_updated_weights_in_outer_scope(classifier):
    model = torch.nn.Linear(1, 2, bias=False)
    batch = (torch.ones(2, 1), torch.ones(2, dtype=torch.long))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.no_grad():
            model.weight.zero_()
        model(batch[0])
        with torch.no_grad():
            model.weight[1].fill_(2)
        accuracy, _ = classifier._eval_mlp_epoch(model, [batch], torch.nn.CrossEntropyLoss(), "cpu")
    assert accuracy == 100.0
