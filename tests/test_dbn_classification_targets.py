"""Validate DBN classification targets before encoding or training."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("scipy")
pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")


@pytest.fixture(name="dbn_module")
def load_dbn_module(monkeypatch):
    """Import the actual example while keeping sampling outside these tests."""
    example_dir = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    monkeypatch.syspath_prepend(str(example_dir))
    dbn_trainer = importlib.import_module("dbn_trainer")

    sampler = Mock()
    sampler.solve.side_effect = AssertionError("Target validation must not sample")
    monkeypatch.setattr(
        dbn_trainer, "SimulatedAnnealingOptimizer", lambda **kwargs: sampler
    )
    spec = importlib.util.spec_from_file_location(
        "dbn_classification_targets", example_dir / "supervised_dbn_digits.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(name="features")
def classification_features():
    """Two separable classes, without data downloads or stochastic training."""
    return np.array([[0., 0.], [0., 1.], [4., 4.], [4., 5.]])


def test_classifier_rejects_continuous_targets(dbn_module, features):
    """Encoding must not turn continuous targets into valid classifier labels."""
    model = dbn_module.SupervisedDBNClassification(
        hidden_layers_structure=[], fine_tuning=False, verbose=False
    )
    targets = np.array([0.1, 0.1, 0.2, 0.2])

    with pytest.raises(ValueError, match="Unknown label type.*continuous"):
        model.fit(features, targets)


@pytest.mark.parametrize("fine_tuning", [False, True], ids=["classifier", "fine-tuning"])
def test_invalid_targets_do_not_start_pretraining(dbn_module, features, monkeypatch, fine_tuning):
    """Reject invalid targets before mutating fitted labels or starting work."""
    model = dbn_module.SupervisedDBNClassification(
        hidden_layers_structure=[2], fine_tuning=fine_tuning, verbose=False
    )
    pre_train = Mock(side_effect=AssertionError("Invalid targets reached pretraining"))
    monkeypatch.setattr(model, "pre_train", pre_train)

    with pytest.raises(ValueError, match="Unknown label type.*continuous"):
        model.fit(features, np.array([0.1, 0.1, 0.2, 0.2]))

    pre_train.assert_not_called()
    assert not hasattr(model, "classes_")
    assert not hasattr(model.label_encoder, "classes_")


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param([2, 2, 7, 7], id="nonconsecutive-integers"),
        pytest.param(["cat", "cat", "dog", "dog"], id="strings"),
        pytest.param([2., 2., 7., 7.], id="integer-valued-floats"),
    ],
)
def test_classifier_preserves_discrete_labels(dbn_module, features, targets):
    """Real classification keeps original labels and probability-column order."""
    model = dbn_module.SupervisedDBNClassification(
        hidden_layers_structure=[], fine_tuning=False, verbose=False, random_state=7
    )
    targets = np.asarray(targets)

    assert model.fit(features, targets) is model
    np.testing.assert_array_equal(model.classes_, np.unique(targets))
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)

    np.testing.assert_array_equal(predictions, targets)
    np.testing.assert_array_equal(model.classes_[probabilities.argmax(axis=1)], predictions)
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(len(features)))
    assert probabilities.shape == (len(features), len(model.classes_))
