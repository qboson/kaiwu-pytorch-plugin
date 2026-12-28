"""Contract tests for the sampler argument of ``AbstractBoltzmannMachine.sample``."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


class _StubSampler:
    """Minimal solver that records the Ising matrix it receives."""

    def __init__(self, rows):
        self.rows = rows
        self.matrices = []

    def solve(self, ising_matrix):
        """Record the matrix and return the canned spin rows."""
        self.matrices.append(np.asarray(ising_matrix))
        return self.rows

    def call_count(self):
        """Return how many matrices the model handed to the sampler."""
        return len(self.matrices)


def _model():
    """Build a small RBM with fixed parameters."""
    model = RestrictedBoltzmannMachine(3, 2)
    model.linear_bias.data = torch.tensor([0.1, -0.2, 0.3, 0.4, -0.5])
    model.quadratic_coef.data = torch.tensor(
        [[0.5, -0.5], [0.0, 1.0], [-1.0, 0.25]]
    )
    return model


def test_sample_rejects_none():
    """A missing sampler is reported as a TypeError, not an AttributeError."""
    with pytest.raises(TypeError, match="solve"):
        _model().sample(None)


def test_sample_rejects_objects_without_solve():
    """An object without a solve method fails with the same clear error."""
    with pytest.raises(TypeError, match="solve"):
        _model().sample(object())


def test_sample_converts_spin_rows_to_binary_states():
    """Spin rows are decoded to 0/1 states and the matrix reaches the sampler."""
    rows = np.array([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])
    sampler = _StubSampler(rows)

    states = _model().sample(sampler)

    assert len(sampler.matrices) == 1
    assert sampler.matrices[0].shape == (6, 6)
    assert states.dtype == torch.float32
    assert states.shape == (1, 5)
    assert torch.equal(states, torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]]))
