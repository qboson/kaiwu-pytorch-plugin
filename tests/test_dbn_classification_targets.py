"""Validate DBN classification targets before encoding or training."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

sklearn = pytest.importorskip("sklearn")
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


@pytest.fixture(name="training")
def local_training(dbn_module, monkeypatch):
    """Allow real CPU pretraining with deterministic solver responses."""
    sampler = Mock()
    sampler.solve.side_effect = lambda matrix: np.ones((1, len(matrix)), dtype=np.int8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("dbn_trainer.SimulatedAnnealingOptimizer", lambda **kwargs: sampler)
    state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(47)
            yield dbn_module, sampler
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("dtype", [float, object])
def test_classifier_rejects_continuous_targets(dbn_module, features, dtype):
    """Encoding must not turn continuous targets into valid classifier labels."""
    model = dbn_module.SupervisedDBNClassification(
        hidden_layers_structure=[], fine_tuning=False, verbose=False
    )
    targets = np.array([0.1, 0.1, 0.2, 0.2], dtype=dtype)

    message = "Unknown label type.*continuous" if dtype is float else "Unknown label type"
    with pytest.raises(ValueError, match=message):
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
        pytest.param(np.array([2, 2, 7, 7], dtype=object), id="object-integers"),
        pytest.param(np.array([2., 2., 7., 7.], dtype=object), id="object-integer-floats"),
        pytest.param(["cat", "cat", "dog", "dog"], id="strings"),
        pytest.param([2., 2., 7., 7.], id="integer-valued-floats"),
    ],
)
def test_classifier_preserves_discrete_labels(training, features, targets):
    """Real classification keeps original labels and probability-column order."""
    module, _ = training
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[], fine_tuning=False, verbose=False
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


@pytest.mark.parametrize("classifier", ["logistic", "svm"])
def test_single_class_first_fit_leaves_model_unfitted(training, features, classifier):
    """Reject unsupported targets before sampling or marking the model fitted."""
    module, sampler = training
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[2], n_epochs_rbm=1, classifier_type=classifier,
        fine_tuning=False, verbose=False,
    )
    with pytest.raises(ValueError, match="at least two classes"):
        model.fit(features, ["only"] * len(features))
    sampler.solve.assert_not_called()
    with pytest.raises(sklearn.exceptions.NotFittedError):
        model.predict(features)


@pytest.mark.parametrize("classifier", ["logistic", "svm"])
@pytest.mark.parametrize("pre_train", [True, False])
def test_single_class_rejection_preserves_fitted_model(training, features, classifier, pre_train):
    """A rejected refit must preserve the feature extractor, labels and classifier."""
    module, sampler = training
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[2], n_epochs_rbm=1, classifier_type=classifier,
        fine_tuning=False, verbose=False,
    )
    model.fit(features, ["low", "low", "high", "high"])
    calls = sampler.solve.call_count
    assert calls > 0
    probe = np.array([[0.5, 0.5], [3.5, 4.5]])
    transformed = model.transform(probe).copy()
    predictions = model.predict(probe).copy()
    probabilities = model.predict_proba(probe).copy()

    with pytest.raises(ValueError):
        model.fit(features, ["only"] * len(features), pre_train=pre_train)
    assert sampler.solve.call_count == calls
    np.testing.assert_array_equal(model.classes_, ["high", "low"])
    np.testing.assert_array_equal(model.transform(probe), transformed)
    np.testing.assert_array_equal(model.predict(probe), predictions)
    np.testing.assert_array_equal(model.predict_proba(probe), probabilities)

    model.fit(features, [2, 2, 7, 7], pre_train=pre_train)
    np.testing.assert_array_equal(model.classes_, [2, 7])
    assert np.isin(model.predict(probe), [2, 7]).all()


@pytest.mark.parametrize("fine_tuning", [False, True], ids=["random-forest", "fine-tuning"])
def test_supported_modes_still_accept_one_class(training, features, fine_tuning):
    """A single class remains valid for fine-tuning and random forests."""
    module, _ = training
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[2], n_epochs_rbm=1, n_iter_backprop=1,
        classifier_type="logistic" if fine_tuning else "random_forest",
        fine_tuning=fine_tuning, verbose=False,
    )
    targets = ["only"] * len(features)
    model.fit(features, targets)
    np.testing.assert_array_equal(model.predict(features), targets)
    np.testing.assert_array_equal(model.predict_proba(features), np.ones((len(features), 1)))
