"""The exported RBMs must describe the generative direction too."""
import itertools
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


def test_pretraining_parameters_recover_visible_conditionals(classifier, tmp_path, monkeypatch):
    from kaiwu.torch_plugin import RestrictedBoltzmannMachine as RBM

    monkeypatch.chdir(tmp_path)
    model = classifier(verbose=False)
    layers = [RBM(3, 2, device="cpu"), RBM(2, 1, device="cpu")]
    model.unsupervised_dbn = SimpleNamespace(_n_layers=2, get_rbm_layer=layers.__getitem__)
    with torch.no_grad():
        for layer in layers:
            layer.linear_bias.copy_(torch.arange(layer.num_nodes) + 0.75)
    model.save_parameters("example")
    for i, layer in enumerate(layers):
        def read(part):
            path = tmp_path / f"data/example_pretrain_layer{i}_{part}.npy"
            return torch.from_numpy(np.load(path, allow_pickle=False))

        weights, hidden = read("weights"), read("bias")
        torch.testing.assert_close(hidden, layer.hidden_bias)
        biases = torch.cat((read("visible_bias"), hidden))
        restored = RBM(layer.num_visible, layer.num_hidden, weights, biases, device="cpu")
        states = torch.tensor(list(itertools.product([0., 1.], repeat=layer.num_nodes)))
        torch.testing.assert_close(restored(states), layer(states))
        codes = states[:, layer.num_visible:]
        torch.testing.assert_close(restored.get_visible(codes), layer.get_visible(codes))
