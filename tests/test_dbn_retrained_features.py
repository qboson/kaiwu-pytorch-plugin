"""A supervised DBN head cannot be reused after changing its feature extractor."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def example(monkeypatch):
    """Load the digits example without starting a solver."""
    for name in ("sklearn", "scipy", "matplotlib", "seaborn"):
        pytest.importorskip(name)
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("supervised_digits", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Features:
    """A second successful pretraining exchanges the two feature columns."""

    def __init__(self):
        self.swapped = False

    def fit(self, _inputs):
        self.swapped = not self.swapped

    def transform(self, inputs):
        return inputs[:, ::-1] if self.swapped else inputs


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_new_pretraining_requires_a_new_head(example, method):
    from sklearn.exceptions import NotFittedError

    model = example.SupervisedDBNClassification(fine_tuning=False, verbose=False)
    model.unsupervised_dbn = Features()
    inputs = np.eye(2).repeat(5, axis=0)
    labels = np.repeat(["left", "right"], 5)
    model.fit(inputs, labels, pre_train=False)
    np.testing.assert_array_equal(model.predict(inputs), labels)

    model.pre_train(inputs)
    with pytest.raises(NotFittedError):
        getattr(model, method)(inputs)
    assert model.classifier is None
    np.testing.assert_array_equal(model.transform(inputs), inputs[:, ::-1])

    model.fit(inputs, labels, pre_train=False)
    np.testing.assert_array_equal(model.predict(inputs), labels)


def test_normal_fit_publishes_labels_after_pretraining(example):
    model = example.SupervisedDBNClassification(fine_tuning=False, verbose=False)
    model.unsupervised_dbn = Features()
    inputs = np.eye(2).repeat(5, axis=0)
    labels = np.repeat([3, 8], 5)
    model.fit(inputs, labels)
    np.testing.assert_array_equal(model.classes_, [3, 8])
    np.testing.assert_array_equal(model.predict(inputs), labels)
