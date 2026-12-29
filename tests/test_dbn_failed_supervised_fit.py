"""A failed training attempt cannot furnish a new class mapping."""

from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def classifier(monkeypatch):
    pytest.importorskip("seaborn")
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("digits_dbn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SupervisedDBNClassification


def test_failed_refit_does_not_relabel_old_predictions(classifier, monkeypatch):
    model = classifier(fine_tuning=False, verbose=False)
    monkeypatch.setattr(model, "transform", lambda x: x)
    x = np.array([[-2.], [-1.], [1.], [2.]])
    model.fit(x, ["ant", "ant", "bee", "bee"], pre_train=False)
    assert model.predict(x[:1]).tolist() == ["ant"]

    def fail(_):
        raise RuntimeError("pretraining stopped")

    monkeypatch.setattr(model, "pre_train", fail)
    labels = [40, 40, 80, 80]
    with pytest.raises(RuntimeError, match="pretraining stopped"):
        model.fit(x, labels)
    for predict in (model.predict, model.predict_proba):
        with pytest.raises(NotFittedError):
            predict(x)
    assert model.fit(x, labels, pre_train=False) is model
    np.testing.assert_array_equal(model.predict(x), labels)


def test_interrupted_first_fit_does_not_publish_partial_network(classifier, monkeypatch):
    model = classifier(fine_tuning=True, verbose=False)

    def interrupt(*_):
        model.fine_tune_network = torch.nn.Linear(1, 2)
        raise KeyboardInterrupt

    monkeypatch.setattr(model, "_fine_tuning", interrupt)
    with pytest.raises(KeyboardInterrupt):
        model.fit([[1.], [2.]], [0, 1], pre_train=False)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    assert model.fine_tune_network is None
