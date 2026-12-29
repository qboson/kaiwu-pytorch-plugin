"""Regression tests for the optional DBN digits trainer's minibatches."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture(name="trainer_module")
def load_trainer(monkeypatch):
    """Load the example on CPU with a fixed, exhaustive 1+1 spin sampler."""
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/dbn_trainer.py"
    spec = importlib.util.spec_from_file_location("dbn_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    spins = np.array([[-1, -1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, 1]])

    def sampler(**_kwargs):
        return SimpleNamespace(solve=lambda _matrix: spins.copy())

    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", sampler)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _seed: None)
    state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield module
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("widths, epochs", [([1], 2), ([1, 1], 1)])
def test_seeded_batches_ignore_solver_rng(trainer_module, widths, epochs, monkeypatch):
    """A solver drawing from torch must not affect later epochs or layers."""
    inputs = np.linspace(0, 1, 19, dtype=np.float32)[:, None]

    def fit(extra_draw):
        torch.manual_seed(42)
        model = trainer_module.UnsupervisedDBN(widths).create_rbm_layer(1)
        batches = []

        def collect(rows):
            batch = torch.utils.data.default_collate(rows)
            batches.append(batch[0].clone())
            return batch

        def loader(*args, **kwargs):
            return torch.utils.data.DataLoader(*args, collate_fn=collect, **kwargs)

        monkeypatch.setattr(trainer_module, "DataLoader", loader)
        trainer = trainer_module.DBNTrainer(
            random_state=42, batch_size=4, drop_last=True, n_epochs_rbm=epochs, verbose=False
        )
        solve = trainer.sampler.solve

        def sample(matrix):
            if extra_draw:
                torch.rand(1)
            return solve(matrix)

        trainer.sampler.solve = sample
        return trainer.train(model, inputs), torch.stack(batches)

    first, batches = fit(False)
    second, other = fit(True)
    assert batches.shape == (8, 4, 1)
    torch.testing.assert_close(batches, other, rtol=0, atol=0)
    if epochs == 2:
        assert not torch.equal(batches[:4], batches[4:])
    for left, right in zip(first.rbm_layers, second.rbm_layers):
        torch.testing.assert_close(left.quadratic_coef, right.quadratic_coef, rtol=0, atol=0)
        torch.testing.assert_close(left.linear_bias, right.linear_bias, rtol=0, atol=0)
    np.testing.assert_array_equal(first.transform(inputs), second.transform(inputs))
