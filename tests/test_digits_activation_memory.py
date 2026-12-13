"""Keep activation results independent of the larger RBM joint state."""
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


@pytest.mark.parametrize("layer,all_layers", [(None, False), (0, False), (0, True)])
def test_activation_memory(classifier, layer, all_layers):
    model = classifier(batch_size=3, verbose=False)
    calls = []

    class Layer:
        def __init__(self, n, m):
            self.num_visible = n
            self.weight = torch.arange(n * m).float().reshape(n, m) / 50

        def get_hidden(self, x):
            calls.append((self.num_visible, len(x)))
            return torch.cat((x, torch.sigmoid(x @ self.weight)), dim=1)

    layers = [Layer(6, 4), Layer(4, 2)]
    model.unsupervised_dbn = SimpleNamespace(_n_layers=2, device="cpu",
                                            get_rbm_layer=layers.__getitem__)
    data = np.arange(42).reshape(7, 6) / 42
    first = torch.sigmoid(torch.tensor(data).float() @ layers[0].weight)
    expected = {0: first.numpy(), 1: torch.sigmoid(first @ layers[1].weight).numpy()}
    result = model.get_layer_activations(data, layer, all_layers)
    last = 1 if layer is None or all_layers else layer
    selected = result if all_layers else {last: result}
    assert set(selected) == ({0, 1} if all_layers else {last})
    for i, array in selected.items():
        np.testing.assert_allclose(array, expected[i], atol=1e-6)
        assert array.flags.owndata and array.flags.c_contiguous
    assert calls == [(n, size) for size in [3, 3, 1] for n in [6, 4][:last+1]]
