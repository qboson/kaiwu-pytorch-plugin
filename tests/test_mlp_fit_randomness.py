"""Fitting should own the randomness it requests."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def classifier(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/classifier.py"
    spec = importlib.util.spec_from_file_location("train_mlp", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "utils.helpers",
                        SimpleNamespace(plot_training_curves=lambda **kwargs: None))
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        yield module.MLPClassifier


def test_construct_has_no_random_side_effects(classifier):
    before = torch.get_rng_state()
    classifier(device="cpu", random_state=21)
    assert torch.equal(before, torch.get_rng_state())
    classifier(device="cpu", random_state=None)


def test_repeatable_fits_do_not_move_the_callers_rng(classifier):
    clf = classifier(hidden_dims=[8], output_dim=2, device="cpu", random_state=11,
                     epochs_mlp=2, batch_size_mlp=4)
    x = np.ones((40, 2), dtype=np.float32)
    y = np.arange(len(x)) % 2
    before = torch.get_rng_state()
    clf.fit(x, y)
    after = torch.get_rng_state()
    first = {name: t.clone() for name, t in clf.model.state_dict().items()}
    torch.rand(73)
    clf.fit(x, y)
    for name, tensor in clf.model.state_dict().items():
        torch.testing.assert_close(tensor, first[name], rtol=0, atol=0)
    assert torch.equal(before, after)


def test_failed_fit_restores_randomness(classifier, monkeypatch):
    clf = classifier(hidden_dims=[4], output_dim=2, device="cpu", random_state=11)
    before = torch.get_rng_state()

    def fail(**_kwargs):
        torch.rand(17)
        raise ValueError("stopped")

    monkeypatch.setattr(clf, "_train_mlp_epoch", fail)
    with pytest.raises(ValueError, match="stopped"):
        clf.fit(np.ones((20, 2)), np.arange(20) % 2)
    assert torch.equal(before, torch.get_rng_state())
