"""QVAE MNIST probability estimates must cross the NumPy boundary under autocast."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def classifier(monkeypatch):
    """Use the downstream classifier without loading plotting or solver dependencies."""
    pytest.importorskip("tqdm")
    pytest.importorskip("sklearn")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("mnist_classifier", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "utils.helpers", SimpleNamespace(plot_training_curves=None))
    spec.loader.exec_module(module)
    result = module.MLPClassifier.__new__(module.MLPClassifier)
    result.device = "cpu"
    return result


def test_cpu_autocast_preserves_class_order_and_weights(classifier):
    with torch.random.fork_rng(devices=[]):
        head = torch.nn.Linear(2, 3, bias=False, dtype=torch.float32)
    weights = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    with torch.no_grad():
        head.weight.copy_(weights)
    classifier.model = head
    inputs = np.array([[1, 0], [0, 1], [-1, -1]], dtype=np.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(torch.from_numpy(inputs))
        predictions = classifier.predict(inputs)
        probabilities = classifier.predict_proba(inputs)

    assert probabilities.dtype == np.float32
    np.testing.assert_allclose(probabilities, logits.float().softmax(1).numpy(), atol=1e-7)
    np.testing.assert_allclose(probabilities.sum(1), 1.0, atol=1e-7)
    np.testing.assert_array_equal(probabilities.argmax(1), predictions)
    torch.testing.assert_close(head.weight, weights)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_only_bfloat16_logits_need_promotion(classifier, dtype):
    class Head(torch.nn.Module):
        def forward(self, inputs):
            return inputs.to(dtype=dtype)

    classifier.model = Head()
    inputs = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    logits = torch.from_numpy(inputs).to(dtype=dtype)
    if dtype == torch.bfloat16:
        logits = logits.float()
    expected = logits.softmax(1).numpy()
    probabilities = classifier.predict_proba(inputs)
    assert probabilities.dtype == expected.dtype
    np.testing.assert_allclose(probabilities, expected, atol=1e-7)
