"""Reject invalid DBN training data before building or replacing RBM layers."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

sklearn = pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example/dbn_digits"
INVALID_VALUES = [
    pytest.param(np.nan, id="nan"),
    pytest.param(np.inf, id="positive-infinity"),
    pytest.param(-np.inf, id="negative-infinity"),
    pytest.param(1e100, id="float32-overflow"),
]


def solve_ising(matrix):
    """Return legal spins without contacting an external solver."""
    assert np.isfinite(matrix).all()
    return np.ones((1, len(matrix)), dtype=np.int8)


@pytest.fixture(name="training")
def load_training_module(monkeypatch):
    """Load the example on CPU without constructing a licensed SDK solver."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    spec = importlib.util.spec_from_file_location(
        "dbn_pretraining_inputs", EXAMPLE_DIR / "dbn_trainer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "dbn_trainer", module)
    sampler = Mock()
    sampler.solve.side_effect = solve_ising
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: sampler)
    with torch.random.fork_rng(devices=[]):
        yield module, sampler


def make_pretrainer(module):
    """Use one real SGD batch and one hidden unit."""
    return module.DBNPretrainer(
        hidden_layers_structure=[1], n_epochs_rbm=1, batch_size=2,
        shuffle=False, verbose=False,
    )


@pytest.mark.parametrize("invalid", INVALID_VALUES)
def test_invalid_data_is_rejected_before_building_layers(training, invalid):
    """Validate the float32 training representation before doing any work."""
    module, sampler = training
    model = make_pretrainer(module)
    data = np.array([[0.1, invalid], [0.4, 0.7]], dtype=np.float64)
    original = data.copy()

    with np.errstate(over="ignore"), pytest.raises(ValueError, match="NaN|infinity|too large"):
        model.fit(data)

    sampler.solve.assert_not_called()
    np.testing.assert_array_equal(data, original)
    with pytest.raises(ValueError, match="Model not built"):
        model.transform(np.zeros((1, 2)))


@pytest.mark.parametrize("invalid", INVALID_VALUES)
def test_invalid_refit_preserves_the_trained_model(training, invalid):
    """A rejected refit keeps the original layer, weights and feature output."""
    module, sampler = training
    model = make_pretrainer(module)
    data = np.array([[0.1, 0.2], [0.4, 0.7]], dtype=np.float32)
    model.fit(data)
    layer = model.get_rbm_layer(0)
    state = {name: value.clone() for name, value in layer.state_dict().items()}
    features = model.transform(data).copy()
    calls = sampler.solve.call_count
    invalid_data = data.astype(np.float64)
    invalid_data[0, 1] = invalid

    with np.errstate(over="ignore"), pytest.raises(ValueError, match="NaN|infinity|too large"):
        model.fit(invalid_data)

    assert sampler.solve.call_count == calls
    assert model.get_rbm_layer(0) is layer
    for name, value in layer.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    np.testing.assert_array_equal(model.transform(data), features)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_finite_data_still_trains_and_transforms(training, dtype):
    """Finite numeric input retains the existing float32 training path."""
    module, sampler = training
    model = make_pretrainer(module)
    data = np.array([[0.1, 0.2], [0.4, 0.7]], dtype=dtype)
    original = data.copy()

    assert model.fit(data) is model

    sampler.solve.assert_called_once()
    features = model.transform(data)
    assert features.shape == (2, 1)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert all(torch.isfinite(value).all() for value in model.get_rbm_layer(0).parameters())
    np.testing.assert_array_equal(data, original)


@pytest.fixture(name="supervised")
def load_supervised_module(training):
    """Import the supervised example with the same CPU trainer and sampler."""
    pytest.importorskip("seaborn")
    spec = importlib.util.spec_from_file_location(
        "dbn_supervised_pretraining_inputs", EXAMPLE_DIR / "supervised_dbn_digits.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, training[1]


def test_supervised_pretraining_rejects_invalid_data(supervised):
    """The public supervised pre_train entry point shares the same check."""
    module, sampler = supervised
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[1], n_epochs_rbm=1, verbose=False
    )

    with pytest.raises(ValueError, match="NaN"):
        model.pre_train(np.array([[0.1, np.nan], [0.4, 0.7]]))

    sampler.solve.assert_not_called()


@pytest.mark.parametrize("pre_train", [True, False], ids=["pretrain", "skip-pretrain"])
def test_failed_first_fit_leaves_classifier_unfitted(supervised, pre_train):
    """Overflow must be rejected before the classifier publishes its first labels."""
    module, sampler = supervised
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[2], n_epochs_rbm=1, verbose=False
    )
    data = np.array([[0.1, 0.2], [0.4, 1e100]])
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="infinity|too large"):
        model.fit(data, ["low", "high"], pre_train=pre_train)

    sampler.solve.assert_not_called()
    with pytest.raises(sklearn.exceptions.NotFittedError):
        model.predict(data[:1])


def test_supervised_fit_still_rejects_string_features(supervised):
    """Casting directly to float32 would silently accept numeric strings."""
    module, sampler = supervised
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[2], n_epochs_rbm=1, verbose=False
    )
    with pytest.raises(ValueError, match="numeric"):
        model.fit(np.array([["0.1"], ["0.4"]]), [0, 1])
    sampler.solve.assert_not_called()


@pytest.mark.parametrize("fine_tuning", [False, True], ids=["logistic", "fine-tuning"])
@pytest.mark.parametrize("entry", ["pre_train", "fit", "fit-without-pretraining", "wrong-width"])
def test_rejected_refit_preserves_supervised_outputs(supervised, fine_tuning, entry):
    """Both downstream modes must decode predictions with the original labels."""
    module, sampler = supervised
    model = module.SupervisedDBNClassification(
        hidden_layers_structure=[3, 2], n_epochs_rbm=1, n_iter_backprop=1,
        fine_tuning=fine_tuning, verbose=False,
    )
    data = np.array([[0.1, 0.2], [0.2, 0.1], [0.8, 0.9], [0.9, 0.8]])
    labels = np.array(["low", "low", "high", "high"])
    probe = np.array([[0.15, 0.15], [0.85, 0.85]])
    model.fit(data, labels)
    features = model.transform(probe).copy()
    probabilities = model.predict_proba(probe).copy()
    predictions = model.predict(probe).copy()
    calls = sampler.solve.call_count

    invalid = data.copy()
    invalid[-1, -1] = 1e100
    new_labels = np.array(["cold", "cold", "hot", "hot"])
    pre_train = entry in ("pre_train", "fit")
    expected_error = "infinity|too large"
    if entry == "wrong-width":
        invalid = data[:, :1]
        expected_error = "features"
    with np.errstate(over="ignore"), pytest.raises(ValueError, match=expected_error):
        if entry == "pre_train":
            model.pre_train(invalid)
        else:
            model.fit(invalid, new_labels, pre_train=pre_train)

    assert sampler.solve.call_count == calls
    np.testing.assert_array_equal(model.transform(probe), features)
    np.testing.assert_array_equal(model.predict_proba(probe), probabilities)
    np.testing.assert_array_equal(model.predict(probe), predictions)
    np.testing.assert_array_equal(model.classes_, np.unique(labels))

    assert model.fit(data, new_labels, pre_train=pre_train) is model
    if pre_train:
        assert sampler.solve.call_count > calls
    else:
        assert sampler.solve.call_count == calls
    np.testing.assert_array_equal(model.classes_, np.unique(new_labels))
    assert np.isin(model.predict(probe), new_labels).all()
    assert np.isfinite(model.predict_proba(probe)).all()


def test_skip_pretraining_requires_a_built_model(supervised):
    """An uninitialized feature extractor must not publish class labels."""
    module, sampler = supervised
    model = module.SupervisedDBNClassification(hidden_layers_structure=[2], verbose=False)
    data = np.eye(2)
    with pytest.raises(ValueError, match="pre_train"):
        model.fit(data, ["cold", "hot"], pre_train=False)
    sampler.solve.assert_not_called()
    with pytest.raises(sklearn.exceptions.NotFittedError):
        model.predict(data)
