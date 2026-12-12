"""Deterministic tests for the offline EP synthetic-pattern example."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "ep_synthetic_patterns"
    / "run_ep_patterns.py"
)


@pytest.fixture(scope="module", name="ep_example")
def load_example():
    """Load the example module without running its CLI entry point."""
    spec = importlib.util.spec_from_file_location("ep_synthetic_patterns_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prototypes_are_balanced_and_orthogonal(ep_example):
    """Hadamard prototypes are balanced and pairwise orthogonal."""
    prototypes = ep_example.build_prototypes(4, 16, seed=3)

    assert prototypes.shape == (4, 16)
    assert set(np.unique(prototypes).tolist()) == {-1.0, 1.0}
    assert np.allclose(prototypes.sum(axis=1), 0.0)
    assert np.allclose(prototypes @ prototypes.T, np.eye(4) * 16.0)


def test_prototype_length_must_be_a_power_of_two(ep_example):
    """Reject lengths that have no Hadamard matrix and too many classes."""
    with pytest.raises(ValueError):
        ep_example.build_prototypes(4, 10, seed=0)
    with pytest.raises(ValueError):
        ep_example.build_prototypes(20, 16, seed=0)


def test_dataset_is_deterministic_and_exactly_flipped(ep_example):
    """The dataset repeats for a seed and flips exactly the requested bits."""
    prototypes = ep_example.build_prototypes(4, 16, seed=3)
    inputs, labels = ep_example.make_dataset(prototypes, 5, 2, seed=11)
    again, _ = ep_example.make_dataset(prototypes, 5, 2, seed=11)

    assert torch.equal(inputs, again)
    assert inputs.shape == (20, 16)
    assert labels.shape == (20, 4)
    for row, label in zip(inputs, labels):
        distances = ((prototypes * row.numpy()) < 0).sum(axis=1)
        assert distances.min() == 2
        assert sorted(label.tolist()) == [-1.0, -1.0, -1.0, 1.0]


def test_sampler_returns_the_brute_force_ground_state(ep_example):
    """The pooled solver output matches an independent brute-force minimum."""
    rng = np.random.default_rng(5)
    spins = 8
    matrix = rng.normal(size=(spins + 1, spins + 1))
    matrix = (matrix + matrix.T) / 2.0

    sampler = ep_example.ExactIsingSampler(pool_size=4)
    pool = sampler.solve(matrix)
    ground = sampler.ground_state(matrix)

    assert pool.shape == (4, spins + 1)
    assert np.all(np.abs(pool) == 1.0)
    assert np.all(pool[:, -1] == 1.0)

    states = 1.0 - 2.0 * ((np.arange(2**spins)[:, None] >> np.arange(spins)) & 1)
    padded = np.concatenate([states, np.ones((states.shape[0], 1))], axis=1)
    energies = -np.einsum("bi,ij,bj->b", padded, matrix, padded)
    best = float(energies.min())

    ground_energy = -float(ground @ matrix @ ground)
    assert np.isclose(ground_energy, best)
    assert np.isclose(-float(pool[0] @ matrix @ pool[0]), best)


def test_training_converges_on_cpu(ep_example):
    """The free/nudged loop reaches the accuracy target on held-out rows."""
    torch.manual_seed(7)
    prototypes = ep_example.build_prototypes(4, 16, seed=7)
    train_inputs, train_labels = ep_example.make_dataset(prototypes, 10, 1, seed=8)
    test_inputs, test_labels = ep_example.make_dataset(prototypes, 20, 1, seed=9)
    model = ep_example.EquilibriumPropagation(layer_sizes=[16, 6, 4])
    sampler = ep_example.ExactIsingSampler()

    history = ep_example.train(
        model,
        sampler,
        train_inputs,
        train_labels,
        epochs=12,
        beta=1.0,
        learning_rate=0.1,
        batch_size=16,
        seed=7,
    )

    assert history[-1] < history[0]
    assert ep_example.accuracy(model, sampler, test_inputs, test_labels) >= 0.95


def test_training_is_reproducible(ep_example):
    """Two runs with the same seeds produce identical losses and accuracy."""

    def run_once():
        torch.manual_seed(7)
        prototypes = ep_example.build_prototypes(4, 16, seed=7)
        inputs, labels = ep_example.make_dataset(prototypes, 6, 1, seed=8)
        model = ep_example.EquilibriumPropagation(layer_sizes=[16, 6, 4])
        sampler = ep_example.ExactIsingSampler()
        history = ep_example.train(
            model,
            sampler,
            inputs,
            labels,
            epochs=5,
            beta=1.0,
            learning_rate=0.1,
            batch_size=16,
            seed=7,
        )
        return history, ep_example.accuracy(model, sampler, inputs, labels)

    first_history, first_accuracy = run_once()
    second_history, second_accuracy = run_once()

    assert first_history == second_history
    assert first_accuracy == second_accuracy
