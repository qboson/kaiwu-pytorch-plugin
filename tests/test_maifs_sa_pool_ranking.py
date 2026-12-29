"""Rank SA candidates with the original QUBO, independent of pool order."""

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


def test_sa_decodes_the_best_candidate_even_in_another_gauge(monkeypatch):
    class Sampler:
        def __init__(self, **kwargs):
            assert kwargs["size_limit"] == 2

        def solve(self, matrix):
            matrix[:] = 0
            return np.array([[-1, -1, 1], [-1, 1, -1]])

    monkeypatch.setattr(qubo.kw.classical, "SimulatedAnnealingOptimizer", Sampler)
    result = qubo.solve_qubo(np.zeros((2, 2)), [-3., 2.], [0, 0], solver="sa", size_limit=2)
    np.testing.assert_array_equal(result, [1, 0])


def test_sa_does_not_truncate_invalid_spins_to_integers(monkeypatch):
    class Sampler:
        def __init__(self, **_kwargs):
            pass

        def solve(self, _matrix):
            return [[-1.4, 1.1, 1]]

    monkeypatch.setattr(qubo.kw.classical, "SimulatedAnnealingOptimizer", Sampler)
    with pytest.raises(RuntimeError, match="spin rows must contain"):
        qubo.solve_qubo(np.zeros((2, 2)), [-3., 2.], [0, 0], solver="sa")
