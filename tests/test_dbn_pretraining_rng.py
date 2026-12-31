"""Seeded DBN pretraining must leave independent experiments reproducible."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def pretrainer(monkeypatch):
    """Load the optional example and replace only the licensed solver."""
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/dbn_trainer.py"
    spec = importlib.util.spec_from_file_location("dbn_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Sampler:
        def solve(self, matrix):
            self.draws = (np.random.random(), torch.rand(()).item())
            return np.ones((2, len(matrix)), dtype=np.int8)

    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: Sampler())
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield module.DBNPretrainer(
                [2], n_epochs_rbm=1, batch_size=2, verbose=False, random_state=42
            )
        finally:
            np.random.set_state(numpy_state)


def test_seeded_fit_restores_caller_streams(pretrainer):
    """Include layer creation, shuffled batches and solver draws in the scope."""
    data = np.eye(2, dtype=np.float32)
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    xpu_state = torch.xpu.get_rng_state() if torch.xpu.is_available() else None

    pretrainer.fit(data)

    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.get_rng_state(), cpu_state)
    if xpu_state is not None:
        assert torch.equal(torch.xpu.get_rng_state(), xpu_state)


def test_seeded_train_restores_streams_on_solver_error(pretrainer, monkeypatch):
    """A failed standalone training call must not reset the caller's next draw."""
    trainer = pretrainer._trainer
    model = pretrainer._dbn.create_rbm_layer(2)

    def fail(matrix):
        np.random.random()
        torch.rand(1)
        raise RuntimeError("solver failed")

    monkeypatch.setattr(trainer.sampler, "solve", fail)
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="solver failed"):
        trainer.train(model, np.eye(2, dtype=np.float32))
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.get_rng_state(), cpu_state)


def test_seeded_fit_replays_weights_despite_unrelated_draws(pretrainer):
    """Restoring caller state must not make initialization depend on that state."""
    data = np.eye(2, dtype=np.float32)
    pretrainer.fit(data)
    weight = pretrainer.get_rbm_layer(0).quadratic_coef.detach().clone()
    draws = pretrainer._trainer.sampler.draws
    torch.rand(7)
    np.random.random(7)
    pretrainer.fit(data)
    torch.testing.assert_close(pretrainer.get_rbm_layer(0).quadratic_coef, weight)
    assert pretrainer._trainer.sampler.draws == draws


def test_unseeded_fit_consumes_caller_streams(pretrainer):
    """Disabling the seed on an existing estimator restores ordinary RNG use."""
    pretrainer.set_params(random_state=None)
    expected = np.random.RandomState()
    expected.set_state(np.random.get_state())
    cpu_state = torch.get_rng_state()
    pretrainer.fit(np.eye(2, dtype=np.float32))
    assert pretrainer._trainer.sampler.draws[0] == expected.random_sample()
    np.testing.assert_equal(np.random.get_state(), expected.get_state())
    assert not torch.equal(torch.get_rng_state(), cpu_state)
