"""The downstream classifier trains on class indices and returns user labels."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def classifier_class(monkeypatch):
    pytest.importorskip("sklearn", exc_type=ImportError)
    stub = ModuleType("utils.helpers")
    stub.plot_training_curves = lambda **_: None
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("qvae_mlp_label_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example.MLPClassifier


@pytest.mark.parametrize("labels", [(4, 9), ("left", "right")])
def test_mlp_predictions_and_probabilities_use_original_labels(classifier_class, labels):
    inputs = np.repeat([[-4.], [4.]], 12, axis=0)
    targets = np.repeat(labels, 12)
    clf = classifier_class(hidden_dims=[], output_dim=10, epochs_mlp=4, lr_mlp=.2, device="cpu")
    returned = clf.fit(inputs, targets)

    assert returned is clf
    np.testing.assert_array_equal(clf.classes_, labels)
    probs = clf.predict_proba(inputs)
    assert probs.shape == (24, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1., rtol=1e-6)
    np.testing.assert_array_equal(clf.predict(inputs), clf.classes_[probs.argmax(axis=1)])
    assert clf.score(inputs, targets) == 1


def test_mlp_rejects_too_few_output_units(classifier_class):
    clf = classifier_class(output_dim=1, device="cpu")
    with pytest.raises(ValueError, match="cover all observed classes"):
        clf.fit(np.zeros((2, 1)), ["a", "b"])
