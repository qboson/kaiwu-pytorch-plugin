"""The structured history reflects actual updates and is scoped to one fit."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("drop", [False, True])
def test_layer_history_and_refit(monkeypatch, drop):
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/dbn_trainer.py"
    spec = importlib.util.spec_from_file_location("digits_tracker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sampler = SimpleNamespace(solve=lambda q: np.ones((2, len(q))))
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: sampler)
    pretrain = module.DBNPretrainer(hidden_layers_structure=[3, 2], n_epochs_rbm=2,
                                   batch_size=2, shuffle=False, drop_last=drop, verbose=False)
    train = pretrain._trainer
    original = train._train_batch
    losses = []

    def record(rbm, optimizer, batch):
        result = original(rbm, optimizer, batch)
        value = result[0] if isinstance(result, tuple) else result
        losses.extend([value.item()] * len(batch))
        return result

    monkeypatch.setattr(train, "_train_batch", record)
    x = np.arange(20, dtype=np.float32).reshape(5, 4) / 20
    pretrain.fit(x)
    history = pretrain.history_
    assert len(history) == 4
    n = 4 if drop else 5
    for i, row in enumerate(history):
        assert row["layer"] == i // 2 + 1
        assert row["epoch"] == i % 2 + 1
        assert row["samples"] == n
        assert row["mean_objective"] == pytest.approx(np.mean(losses[i*n:(i+1)*n]))
    pretrain.fit(x[:4])
    assert pretrain.history_ is not history
    assert len(pretrain.history_) == len(history) == 4
    assert all(row["samples"] == 4 for row in pretrain.history_)
