"""Readiness of an existing DBN across interrupted layer-wise SGD updates."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def load_trainer():
    """Import the example locally without requiring a solver."""
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/dbn_trainer.py"
    spec = importlib.util.spec_from_file_location("dbn_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("batch_size", [2, 4])
def test_interrupted_retraining_blocks_mixed_features(monkeypatch, batch_size):
    """Interrupt the second batch, either within the first layer or in the next."""
    module = load_trainer()
    first_draw = np.array([[1, 1, 1], [1, -1, 1]])
    second_draw = np.array([[1, 1, 1], [1, -1, 1], [-1, 1, 1], [-1, -1, 1]])

    def solve(_matrix):
        result = next(draws)
        if result is None:
            raise RuntimeError("local sampler stopped")
        return result

    sampler = SimpleNamespace(solve=solve)
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kw: sampler)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    trainer = module.DBNTrainer(n_epochs_rbm=1, batch_size=4, shuffle=False, verbose=False)
    model = module.UnsupervisedDBN([1, 1]).create_rbm_layer(1)
    first, second = model.rbm_layers
    with torch.no_grad():
        first.quadratic_coef.zero_()
        second.quadratic_coef.fill_(4)
        second.hidden_bias.fill_(-2)

    inputs = np.ones((4, 1), dtype=np.float32)
    draws = iter([first_draw, second_draw])
    trainer.train(model, inputs)
    previous = model.transform(inputs)
    assert np.all(previous > 0.5)
    # A failure before the first update leaves the old stack usable.
    draws = iter([None])
    with pytest.raises(RuntimeError, match="local sampler stopped"):
        trainer.train(model, inputs)
    np.testing.assert_array_equal(model.transform(inputs), previous)

    trainer.batch_size = batch_size
    draws = iter([np.ones((1, 3)), None])
    with pytest.raises(RuntimeError, match="local sampler stopped"):
        trainer.train(model, inputs)
    assert first.quadratic_coef.item() == pytest.approx(-0.05)
    assert second.quadratic_coef.item() == pytest.approx(3.984)
    with pytest.raises(ValueError, match="not trained"):
        model.transform(inputs)

    trainer.batch_size = 4
    draws = iter([first_draw, second_draw])
    assert trainer.train(model, inputs) is model
    assert model.get_rbm_layer(0) is first
    assert np.all(model.transform(inputs) < 0.5)
