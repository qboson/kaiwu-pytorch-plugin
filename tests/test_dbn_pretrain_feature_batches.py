"""A DBN layer passes every training row to the next layer exactly once."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


@pytest.mark.parametrize("drop_last", [True, False])
def test_hidden_handoff_uses_ordered_batches(monkeypatch, drop_last):
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/dbn_trainer.py"
    spec = importlib.util.spec_from_file_location("dbn_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sampler = SimpleNamespace(solve=lambda matrix: np.ones((1, len(matrix))))
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: sampler)
    trainer = module.DBNTrainer(n_epochs_rbm=1, batch_size=2, shuffle=True,
                                verbose=False, drop_last=drop_last)
    rbm = RestrictedBoltzmannMachine(4, 3, device=torch.device("cpu"))
    x = np.arange(20, dtype=np.float32).reshape(5, 4) / 20
    original = rbm.get_hidden
    batches = []

    def observe(batch):
        batches.append(len(batch))
        return original(batch)

    monkeypatch.setattr(rbm, "get_hidden", observe)
    actual = trainer._train_rbm_layer(rbm, x, 0)
    expected = original(torch.from_numpy(x))[:, 4:].numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    assert batches[-3:] == [2, 2, 1]
    assert max(batches) <= 2
    assert actual.flags.owndata and actual.flags.c_contiguous
