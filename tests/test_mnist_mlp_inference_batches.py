"""MLP inference should have the same device batch bound as training."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("size", [0, 1, 7])
def test_prediction_order_and_batch_limit(monkeypatch, size):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("mnist_classifier", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "utils.helpers", SimpleNamespace(plot_training_curves=None))
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        clf = module.MLPClassifier(input_dim=3, hidden_dims=[5], output_dim=2,
                                   device="cpu", batch_size_mlp=3)
        clf.model = clf._create_model()
        x = np.arange(size * 3, dtype=np.float32).reshape(size, 3)
        with torch.no_grad():
            reference = clf.model.eval()(torch.from_numpy(x))
        batches = []

        def record(model, args):
            assert not model.training and not torch.is_grad_enabled()
            batches.append(len(args[0]))

        clf.model.register_forward_pre_hook(record)
        np.testing.assert_array_equal(clf.predict(x), reference.argmax(1).numpy())
        np.testing.assert_allclose(clf.predict_proba(x), reference.softmax(1).numpy(),
                                   rtol=1e-5, atol=1e-7)
        assert max(batches, default=0) <= 3
        assert sum(batches) == 2 * size
