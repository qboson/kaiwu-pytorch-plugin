"""The downstream MLP classifier must restore the best-epoch weights, not the last."""

import importlib.machinery
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import torch

CLASSIFIER_PATH = (
    Path(__file__).resolve().parents[1]
    / "example" / "qvae_mnist" / "downstream" / "classifier.py"
)


@pytest.fixture(name="classifier_module")
def fixture_classifier_module(monkeypatch):
    """Load the real example module, stubbing only its optional sklearn/plotting imports."""
    pytest.importorskip("tqdm")

    class _BaseEstimator:
        pass

    class _ClassifierMixin:
        pass

    sklearn_base = ModuleType("sklearn.base")
    sklearn_base.BaseEstimator = _BaseEstimator
    sklearn_base.ClassifierMixin = _ClassifierMixin
    sklearn = ModuleType("sklearn")
    sklearn.__path__ = []
    sklearn.base = sklearn_base
    sklearn_ms = ModuleType("sklearn.model_selection")
    sklearn_ms.train_test_split = lambda X, y, test_size, random_state, stratify: (
        X[: -max(1, round(len(X) * test_size))],
        X[-max(1, round(len(X) * test_size)):],
        y[: -max(1, round(len(X) * test_size))],
        y[-max(1, round(len(X) * test_size)):],
    )
    sklearn_metrics = ModuleType("sklearn.metrics")
    sklearn_metrics.accuracy_score = lambda y, y_pred: float(
        np.mean(np.asarray(y) == np.asarray(y_pred))
    )
    sklearn.model_selection = sklearn_ms
    sklearn.metrics = sklearn_metrics
    utils = ModuleType("utils")
    utils.__path__ = []
    helpers = ModuleType("utils.helpers")
    helpers.plot_training_curves = lambda **_kwargs: None
    utils.helpers = helpers
    for name, module in (
        ("sklearn", sklearn),
        ("sklearn.base", sklearn_base),
        ("sklearn.model_selection", sklearn_ms),
        ("sklearn.metrics", sklearn_metrics),
        ("utils", utils),
        ("utils.helpers", helpers),
    ):
        # torch._dynamo inspects sys.modules and calls find_spec() on each entry.
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        monkeypatch.setitem(sys.modules, name, module)

    rng_state = torch.get_rng_state()
    spec = importlib.util.spec_from_file_location("mnist_downstream_classifier", CLASSIFIER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    torch.set_rng_state(rng_state)


def _clone_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _states_equal(left, right):
    return left.keys() == right.keys() and all(
        torch.equal(left[key], right[key]) for key in left
    )


def _make_data(n_samples=24, input_dim=4):
    rng = np.random.RandomState(0)
    features = rng.randn(n_samples, input_dim).astype(np.float32)
    labels = np.arange(n_samples, dtype=np.int64) % 2
    return features, labels


def _fit_with_val_acc(classifier_module, val_acc_sequence, save_path=None):
    """Drive fit() with deterministic train/eval stubs and record every epoch-end state."""
    clf = classifier_module.MLPClassifier(
        input_dim=4,
        hidden_dims=[8],
        output_dim=2,
        epochs_mlp=len(val_acc_sequence),
        batch_size_mlp=4,
        device="cpu",
        save_path=save_path,
    )
    snapshots = []

    def fake_train(model, data_loader, optimizer, criterion, device):
        # Simulate an in-place optimizer.step() so that a shallow state_dict() view
        # would be silently mutated by the epochs that follow the best one.
        with torch.no_grad():
            for param in model.parameters():
                param.add_(0.01)
        return 100.0, 0.5

    def fake_eval(model, data_loader, criterion, device):
        snapshots.append(_clone_state(model))
        return val_acc_sequence[len(snapshots) - 1], 0.5

    clf._train_mlp_epoch = fake_train
    clf._eval_mlp_epoch = fake_eval
    clf.fit(*_make_data())
    return clf, snapshots


def test_best_epoch_weights_are_restored_after_later_training(classifier_module):
    clf, snapshots = _fit_with_val_acc(classifier_module, [50.0, 100.0, 20.0])

    final = _clone_state(clf.model)
    assert _states_equal(final, snapshots[1]), "must restore the epoch with best val_acc"
    assert not _states_equal(final, snapshots[-1]), "must not keep the last-epoch weights"


def test_checkpoint_matches_the_restored_model(classifier_module, tmp_path):
    clf, _snapshots = _fit_with_val_acc(
        classifier_module, [50.0, 100.0, 20.0], save_path=str(tmp_path)
    )

    checkpoint = torch.load(
        tmp_path / "best_mlp_classifier.pth", map_location="cpu", weights_only=True
    )
    assert _states_equal(checkpoint, _clone_state(clf.model))
    assert all(value.device.type == "cpu" for value in checkpoint.values())


def test_no_improvement_keeps_final_weights_without_error(classifier_module, caplog):
    clf, snapshots = _fit_with_val_acc(classifier_module, [0.0, 0.0, 0.0])

    assert _states_equal(_clone_state(clf.model), snapshots[-1])
    assert "keeping the final-epoch weights" in caplog.text
