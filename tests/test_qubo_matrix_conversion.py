"""QUBO-to-Ising conversion must preserve x^T M x for any square M."""
from itertools import product

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import QuadraticLinearSolver


def _objective_gap_spread(matrix):
    ising = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(matrix)
    gaps = []
    for bits in product((0, 1), repeat=len(matrix)):
        x = np.array(bits, dtype=float)
        spins = np.r_[2 * x - 1, 1]
        gaps.append(spins @ ising @ spins - x @ matrix @ x)
    return max(gaps) - min(gaps)


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 2.0], [3.0, -1.0]]),
        np.array([[1.0, 2.0], [2.0, -1.0]]),  # symmetric representation
        np.array([[1.0, 5.0], [0.0, -1.0]]),  # upper-triangular representation
        np.array([[0.0, 0.0], [-4.0, 0.0]]),  # lower triangle only
    ],
)
def test_conversion_preserves_objective_up_to_constant(matrix):
    assert _objective_gap_spread(matrix) == pytest.approx(0.0, abs=1e-12)


def test_representations_of_same_quadratic_form_agree():
    general = np.array([[1.0, 2.0, -1.0], [3.0, -2.0, 0.5], [0.25, -1.5, 2.0]])
    upper = np.triu(general) + np.tril(general, -1).T
    symmetric = (general + general.T) / 2
    np.fill_diagonal(symmetric, np.diag(general))
    expected = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(general)
    for representation in (upper, symmetric):
        result = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(representation)
        np.testing.assert_allclose(result, expected)


def test_random_general_matrices_preserve_objective():
    rng = np.random.default_rng(20261208)
    for size in (1, 2, 3, 5):
        for _ in range(10):
            matrix = rng.normal(size=(size, size))
            assert _objective_gap_spread(matrix) == pytest.approx(0.0, abs=1e-9)
