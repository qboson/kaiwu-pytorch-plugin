"""Saved supervised parameters must retain the meaning of class indices."""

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


@pytest.mark.parametrize("fine_tuning", [True, False])
@pytest.mark.parametrize("labels", [["zebra", "ant"] * 3, [42, 10] * 3])
def test_export_round_trip(classifier, monkeypatch, tmp_path, labels, fine_tuning):
    import joblib

    monkeypatch.chdir(tmp_path)
    model = classifier(fine_tuning=fine_tuning, verbose=False)
    model.unsupervised_dbn = None
    monkeypatch.setattr(model, "transform", lambda x: x)
    if fine_tuning:
        def fit_head(x, y):
            model.fine_tune_network = torch.nn.Sequential(torch.nn.Linear(1, 2))

        monkeypatch.setattr(model, "_fine_tuning", fit_head)
    x = np.array([[1.], [-1.]] * 3)
    model.fit(x, np.asarray(labels), pre_train=False)
    model.save_parameters("digits")

    encoder = joblib.load(tmp_path / "data/digits_label_encoder.pkl")
    np.testing.assert_array_equal(encoder.classes_, model.classes_)
    if fine_tuning:
        assert (tmp_path / "data/digits_finetune_layer0_weights.npy").exists()
        indices = np.array([1, 0] * 3)
    else:
        head = joblib.load(tmp_path / "data/digits_classifier.pkl")
        indices = head.predict(x)
    np.testing.assert_array_equal(encoder.inverse_transform(indices), labels)
