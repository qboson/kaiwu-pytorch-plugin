"""A fresh MNIST MLP must accept its own float32 batches under a float64 default."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch


def _load_classifier(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    path = root / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("mnist_mlp_classifier", path)
    module = importlib.util.module_from_spec(spec)
    # Training plots are unrelated to the downstream classifier's tensor contract.
    helpers = ModuleType("utils.helpers")
    helpers.plot_training_curves = lambda **kwargs: None
    monkeypatch.setitem(sys.modules, "utils.helpers", helpers)
    spec.loader.exec_module(module)
    return module.MLPClassifier


@pytest.mark.parametrize("hidden_dims", [[], [4]])
def test_mlp_with_float64_default(monkeypatch, hidden_dims):
    classifier = _load_classifier(monkeypatch)
    # Both validation rows are identical and have opposite labels, so at least
    # one prediction is correct regardless of the initialized weights.
    features = np.zeros((10, 3), dtype=np.float32)
    labels = np.arange(10) % 2
    original = torch.get_default_dtype()
    rng_state = torch.get_rng_state()
    try:
        torch.set_default_dtype(torch.float64)
        model = classifier(
            hidden_dims=hidden_dims, output_dim=2, epochs_mlp=1, device="cpu"
        )
        assert model.fit(features, labels) is model
        assert all(p.dtype == torch.float32 for p in model.model.parameters())
        assert model.predict(features).shape == (10,)
        probs = model.predict_proba(features)
        assert probs.shape == (10, 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(original)
        torch.set_rng_state(rng_state)
