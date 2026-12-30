"""Both supervised inference routes should respect the training batch limit."""
from types import SimpleNamespace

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


@pytest.mark.parametrize("reverse", [False, True])
def test_prediction_batches_and_order(classifier, reverse):
    model = classifier(fine_tuning=True, batch_size=3, verbose=False)
    model.unsupervised_dbn = SimpleNamespace(device="cpu")
    model.label_encoder.fit(["even", "odd"])
    model.classes_ = model.label_encoder.classes_
    head = torch.nn.Sequential(torch.nn.Dropout(0.9), torch.nn.Linear(2, 2, bias=False))
    with torch.no_grad():
        head[1].weight.copy_(torch.tensor([[-1., 0.], [1., 0.]]))
    model.fine_tune_network = head
    x = np.arange(-8, 8, dtype=np.float32).reshape(8, 2)
    if reverse:
        x = x[::-1]
    expected = torch.from_numpy(x.copy()) @ head[1].weight.detach().T
    sizes = []

    def record(layer, args):
        assert not layer.training and not torch.is_grad_enabled()
        sizes.append(len(args[0]))

    head.register_forward_pre_hook(record)
    np.testing.assert_array_equal(model.predict(x), model.classes_[expected.argmax(1).numpy()])
    np.testing.assert_allclose(model.predict_proba(x), expected.softmax(1).numpy(), atol=1e-7)
    assert sizes == [3, 3, 2] * 2
