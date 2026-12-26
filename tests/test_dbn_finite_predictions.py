"""DBN fine-tuning must not score a class when the forward pass overflows."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def example(monkeypatch):
    """Import the example without loading a dataset or invoking a solver."""
    for name in ("sklearn", "scipy", "matplotlib", "seaborn"):
        pytest.importorskip(name)
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.setitem(sys.modules, "dbn_trainer", SimpleNamespace(DBNPretrainer=Mock()))
    spec = importlib.util.spec_from_file_location("supervised_digits", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fitted(example):
    """A two-digit head with finite parameters and reproducible logits."""
    clf = example.SupervisedDBNClassification(fine_tuning=True, verbose=False)
    clf.unsupervised_dbn = SimpleNamespace(device="cpu")
    clf.classes_ = clf.label_encoder.fit([3, 8]).classes_
    layer = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[2.0], [-2.0]]))
    clf.fine_tune_network = layer
    return clf


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_finite_input_overflows_logits(fitted, method):
    inputs = np.array([[1.0], [np.finfo(np.float32).max]], dtype=np.float32)
    with pytest.raises(FloatingPointError, match="logits"):
        getattr(fitted, method)(inputs)


def test_scoring_cannot_reward_nan_logits(fitted):
    with torch.no_grad():
        fitted.fine_tune_network.weight[0, 0] = torch.nan
    with pytest.raises(FloatingPointError, match="logits"):
        fitted.score([[1.0]], [3])


def test_sigmoid_cannot_hide_float32_input_overflow(fitted):
    # The original float64 value passes sklearn validation, but casts to infinity.
    fitted.fine_tune_network = torch.nn.Sequential(torch.nn.Sigmoid(), fitted.fine_tune_network)
    with pytest.raises(FloatingPointError, match="input"):
        fitted.predict(np.array([[1e100]], dtype=np.float64))


def test_valid_large_inputs_still_predict(fitted):
    inputs = np.array([[1e20], [-1e20]], dtype=np.float32)
    np.testing.assert_array_equal(fitted.predict(inputs), [3, 8])
    np.testing.assert_allclose(fitted.predict_proba(inputs), [[1, 0], [0, 1]])
    assert fitted.score(inputs, [3, 8]) == 1.0
