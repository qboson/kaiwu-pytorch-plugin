"""Exercise the downstream classifier without the optional plotting stack."""

import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import torch


@pytest.fixture
def classifier(monkeypatch):
    """Load only the classifier and keep its random seed local to the test."""
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    helpers = ModuleType("utils.helpers")
    helpers.plot_training_curves = lambda **_: None
    monkeypatch.setitem(sys.modules, "utils.helpers", helpers)
    spec = importlib.util.spec_from_file_location("mnist_classifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        yield module


def make_classifier(module, folder):
    """Fit two full-batch epochs on CPU."""
    return module.MLPClassifier(
        hidden_dims=[], output_dim=3, epochs_mlp=2, lr_mlp=0.5,
        device="cpu", save_path=folder,
    )


def fail(*_args, **_kwargs):
    """Interrupt a fit at the chosen boundary."""
    raise OSError("interrupted")


@pytest.mark.parametrize("stage", ["train", "validation", "plot", "save", "replace"])
def test_failed_refit_preserves_predictions_and_checkpoint(classifier, tmp_path, monkeypatch, stage):
    """A failure after one valid epoch must not replace either published model."""
    x = np.repeat(np.array([[-1., 0.], [1., 0.]], dtype=np.float32), 20, axis=0)
    y = np.repeat([0, 1], 20)
    clf = make_classifier(classifier, tmp_path)
    clf.fit(x, y)
    path = tmp_path / "best_mlp_classifier.pth"
    previous = path.read_bytes()
    model = clf.model
    probabilities = clf.predict_proba(x)

    with monkeypatch.context() as patch:
        if stage in ("train", "validation"):
            name = "_train_mlp_epoch" if stage == "train" else "_eval_mlp_epoch"
            run_epoch = getattr(clf, name)
            calls = iter([run_epoch, fail])
            patch.setattr(clf, name, lambda **kwargs: next(calls)(**kwargs))
        elif stage == "plot":
            patch.setattr(classifier, "plot_training_curves", fail)
        elif stage == "save":
            def partial_write(_state, destination):
                if hasattr(destination, "write"):
                    destination.write(b"incomplete")
                else:
                    Path(destination).write_bytes(b"incomplete")
                fail()

            patch.setattr(torch, "save", partial_write)
        else:
            patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="interrupted"):
            clf.fit(x, y + 1)

    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
    assert clf.model is model
    np.testing.assert_array_equal(clf.classes_, [0, 1])
    np.testing.assert_array_equal(clf.predict_proba(x), probabilities)

    assert clf.fit(x, y + 1) is clf
    np.testing.assert_array_equal(clf.classes_, [1, 2])
    assert clf.model is not model
    assert path.read_bytes() != previous
    torch.testing.assert_close(torch.load(path, weights_only=True), clf.model.state_dict())


def test_first_fit_failure_and_zero_accuracy_tie(classifier, monkeypatch):
    """Retry without a save directory and retain the earliest tied epoch."""
    clf = make_classifier(classifier, None)
    x = np.eye(20, dtype=np.float32)
    y = np.arange(20) % 2
    with monkeypatch.context() as patch:
        patch.setattr(classifier, "plot_training_curves", fail)
        with pytest.raises(OSError, match="interrupted"):
            clf.fit(x, y)
    assert clf.model is None and clf.classes_ is None and clf.input_dim is None

    snapshots = []

    def tied_validation(model, **_kwargs):
        snapshots.append(model[0].weight.detach().clone())
        return 0., 1.

    monkeypatch.setattr(clf, "_eval_mlp_epoch", tied_validation)
    clf.fit(x[:, :2], y)
    assert clf.input_dim == 2
    assert not torch.equal(*snapshots)
    torch.testing.assert_close(clf.model[0].weight, snapshots[0])
