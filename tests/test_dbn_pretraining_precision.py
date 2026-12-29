"""End-to-end CPU checks for greedy DBN pretraining."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def fixed_spins(matrix):
    """Keep both negative phases fixed with all visible bits set."""
    active = {66: 48, 3: 29}[len(matrix)]
    spins = np.ones((100, len(matrix)), dtype=np.float32)
    spins[active:, -2] = -1
    return spins


def load_trainer():
    """Load the example without putting its directory on the import path."""
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/dbn_trainer.py"
    spec = importlib.util.spec_from_file_location("dbn_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("cache", [False, True])
def test_pretraining_updates_both_layers_under_autocast(monkeypatch, cache):
    """Check both SGD directions against the scalar Bernoulli equations."""
    module = load_trainer()
    sampler = SimpleNamespace(solve=fixed_spins)
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kw: sampler)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    trainer = module.DBNTrainer(
        n_epochs_rbm=1, learning_rate_rbm=0.1, batch_size=8, shuffle=False, verbose=False
    )
    model = module.UnsupervisedDBN([1, 1]).create_rbm_layer(64)
    first, second = model.rbm_layers
    # Casting the alternating pair to BF16 erases its small positive sum.
    weight = 1.0038
    with torch.no_grad():
        first.quadratic_coef[::2] = weight
        first.quadratic_coef[1::2] = -1
        second.quadratic_coef.zero_()

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
        trainer.train(model, np.ones((8, 64), dtype=np.float32))
        assert torch.is_autocast_cache_enabled() == cache
        assert (torch.ones(1, 1) @ torch.ones(1, 1)).dtype == torch.bfloat16

    # The first bias starts at zero. The weight decay gradient is 0.04 * w.
    probability = 1 / (1 + math.exp(-32 * (weight - 1)))
    bias = 0.1 * (probability - 0.48)
    positive = weight + bias - 0.004 * weight
    negative = -1 + bias + 0.004
    # The next layer receives the *updated* representation, with P(h=1)=0.5.
    feature = 1 / (1 + math.exp(-32 * (positive + negative) - bias))
    expected = 0.1 * (0.5 * feature - 0.29)
    assert first.quadratic_coef[0].item() == pytest.approx(positive, abs=1e-6)
    assert first.quadratic_coef[1].item() == pytest.approx(negative, abs=1e-6)
    assert second.quadratic_coef.item() == pytest.approx(expected, abs=1e-6)
