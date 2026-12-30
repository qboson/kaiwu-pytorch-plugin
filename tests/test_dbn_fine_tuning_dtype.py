"""Fine-tuning uses float32 batches regardless of the ambient factory dtype."""

import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
def test_dbn_fine_tuning_after_pretraining(default_dtype, monkeypatch):
    """Fine-tune an existing FP32 stack without starting an SDK solver."""
    for package in ("sklearn", "scipy", "matplotlib", "seaborn"):
        pytest.importorskip(package)
    root = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with patch.dict(sys.modules):
        sys.modules.pop("dbn_trainer", None)
        sys.modules.pop("supervised_dbn_digits", None)
        digits = importlib.import_module("supervised_dbn_digits")

    features = np.eye(4, dtype=np.float32)
    labels = np.array([0, 1, 0, 1])
    previous = torch.get_default_dtype()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            torch.set_default_dtype(torch.float32)
            model = digits.SupervisedDBNClassification(
                hidden_layers_structure=[3], n_iter_backprop=1, batch_size=2, verbose=False
            )
            stack = model.unsupervised_dbn._dbn
            stack.create_rbm_layer(4).mark_as_trained()
            torch.set_default_dtype(default_dtype)
            model.fit(features, labels, pre_train=False)
            probabilities = model.predict_proba(features)
            assert torch.get_default_dtype() == default_dtype
            assert probabilities.shape == (4, 2)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(model.predict(features), probabilities.argmax(axis=1))
    finally:
        torch.set_default_dtype(previous)
