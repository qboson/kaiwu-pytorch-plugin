"""Only the current minibatch needs accelerator storage."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def classifier(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("train_mlp", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "utils.helpers",
                        SimpleNamespace(plot_training_curves=lambda **kwargs: None))
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        yield module.MLPClassifier


def test_splits_remain_on_host(classifier, monkeypatch):
    clf = classifier(hidden_dims=[], output_dim=2, device="meta", batch_size_mlp=3,
                     epochs_mlp=1)
    # Inspect the data boundary independently of network placement.
    monkeypatch.setattr(clf, "_create_model", lambda: torch.nn.Linear(1, 2))
    sizes = []

    def inspect(data_loader, **kwargs):
        features, labels = data_loader.dataset.tensors
        assert features.device.type == labels.device.type == "cpu"
        assert features.dtype == torch.float32 and labels.dtype == torch.long
        assert not data_loader.pin_memory
        sizes.append([len(x) for x, _ in data_loader])
        return 100., 0.

    monkeypatch.setattr(clf, "_train_mlp_epoch", inspect)
    monkeypatch.setattr(clf, "_eval_mlp_epoch", inspect)
    clf.fit(np.arange(20).reshape(-1, 1), np.arange(20) % 2)
    assert sizes == [[3, 3, 3, 3, 3, 1], [3, 1]]


def test_cpu_fit_with_partial_batches(classifier):
    clf = classifier(input_dim=1, hidden_dims=[], output_dim=2, device="cpu",
                     epochs_mlp=1, batch_size_mlp=3)
    labels = np.arange(20) % 2
    # Balanced labels and identical rows give exactly 50% validation accuracy.
    x = np.ones((20, 1), dtype=np.float32)
    assert clf.fit(x, labels) is clf
    np.testing.assert_allclose(clf.predict_proba(x).sum(1), 1., atol=1e-6)
