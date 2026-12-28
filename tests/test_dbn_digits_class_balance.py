"""Balance supervised digits classes in both DBN training modes."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("seaborn")


@pytest.fixture
def dbn_class(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    monkeypatch.syspath_prepend(str(directory))
    from supervised_dbn_digits import SupervisedDBNClassification
    return SupervisedDBNClassification


@pytest.mark.parametrize("backend", ["logistic", "svm", "random_forest"])
def test_balanced_downstream_fit(dbn_class, backend, monkeypatch):
    model = dbn_class(fine_tuning=False, classifier_type=backend, class_weight="balanced", verbose=False)
    monkeypatch.setattr(model, "transform", lambda inputs: inputs)
    model.fit(np.arange(12).reshape(6, 2), ["a"] * 4 + ["z"] * 2, pre_train=False)
    assert model.classifier.class_weight == "balanced"
    assert model.classes_.tolist() == ["a", "z"]


def test_balanced_cross_entropy_uses_training_counts(dbn_class, monkeypatch):
    model = dbn_class(fine_tuning=True, class_weight="balanced", n_iter_backprop=1, verbose=False)
    model.unsupervised_dbn = SimpleNamespace(device=torch.device("cpu"))
    model.fine_tune_network = torch.nn.Linear(2, 2)
    monkeypatch.setattr(model, "_build_fine_tune_network", lambda: None)
    original = torch.nn.CrossEntropyLoss
    observed = []

    def criterion(weight, reduction):
        observed.append(weight.detach().clone())
        assert reduction == "none"
        return original(weight=weight, reduction=reduction)

    monkeypatch.setattr(torch.nn, "CrossEntropyLoss", criterion)
    model.fit(np.arange(12).reshape(6, 2), ["z", "a", "z", "z", "z", "a"], pre_train=False)
    torch.testing.assert_close(observed[0], torch.tensor([1.5, 0.75]))
