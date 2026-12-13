"""Pass per-example evaluation weights through both example pipelines."""
import sys
from types import SimpleNamespace

from sklearn.pipeline import Pipeline
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def dbn(monkeypatch):
    pytest.importorskip("seaborn")
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("digits_dbn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SupervisedDBNClassification


@pytest.fixture
def mlp(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("train_mlp", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "utils.helpers",
                        SimpleNamespace(plot_training_curves=lambda **kwargs: None))
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        yield module.MLPClassifier


@pytest.fixture(params=["mlp", "dbn"])
def predictor(request):
    kind = request.param
    head = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[-1.], [1.]]))
    if kind == "mlp":
        model = request.getfixturevalue("mlp")(device="cpu", output_dim=2)
        model.model = head
        model.classes_ = np.arange(2)
    else:
        model = request.getfixturevalue("dbn")(fine_tuning=True, verbose=False)
        model.label_encoder.fit([0, 1])
        model.classes_ = model.label_encoder.classes_
        model.unsupervised_dbn = SimpleNamespace(device="cpu")
        model.fine_tune_network = head
    return Pipeline([("classifier", model)])


def test_pipeline_score_weights(predictor):
    x = np.array([[-1.], [1.], [-1.], [1.]], dtype=np.float32)
    y = np.array([0, 1, 1, 1])
    weights = np.array([1., 1., 6., 0.])
    assert predictor.score(x, y, sample_weight=weights) == pytest.approx(0.25)
    assert predictor.score(x, y) == pytest.approx(0.75)
    assert predictor.score(x, y[:, None]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        predictor.score(x, y, sample_weight=weights[:-1])
