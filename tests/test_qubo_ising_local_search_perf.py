"""Regression and performance tests for vectorized QUBO-to-Ising and local search."""

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import (
    QuadraticLinearSolver,
    _solve_ising_local_search,
    solve_qubo,
)


def _reference_qubo_to_ising_scalar(qubo_matrix: np.ndarray) -> np.ndarray:
    """Reference O(n^2) scalar-loop conversion matching the original implementation."""
    qubo_matrix = np.asarray(qubo_matrix, dtype=float)
    num_variables = qubo_matrix.shape[0]
    auxiliary_index = num_variables
    ising_matrix = np.zeros((num_variables + 1, num_variables + 1), dtype=float)

    for row in range(num_variables):
        diagonal = float(qubo_matrix[row, row])
        ising_matrix[row, auxiliary_index] += 0.5 * diagonal
        for col in range(row + 1, num_variables):
            coefficient = float(qubo_matrix[row, col])
            pair_weight = 0.25 * coefficient
            ising_matrix[row, col] += pair_weight
            ising_matrix[row, auxiliary_index] += pair_weight
            ising_matrix[col, auxiliary_index] += pair_weight

    return ising_matrix


def _reference_local_search_matvec(
    ising_matrix: np.ndarray,
    initial_binary: np.ndarray | None = None,
    max_iter: int = 2000,
) -> np.ndarray:
    """Reference local search recomputing coupling @ spins on every iteration."""
    matrix = np.asarray(ising_matrix, dtype=float)
    if initial_binary is None:
        spins = np.ones(matrix.shape[0], dtype=int)
    else:
        binary = np.asarray(initial_binary, dtype=int)
        spins = np.r_[2 * binary - 1, 1].astype(int)

    weights = np.triu(matrix)
    coupling = weights + weights.T
    np.fill_diagonal(coupling, 0.0)

    for _ in range(int(max_iter)):
        if spins.size == 0:
            break
        deltas = -2.0 * spins * (coupling @ spins)
        best_index = int(np.argmin(deltas))
        if deltas[best_index] >= 0.0:
            break
        spins[best_index] *= -1

    return spins.reshape(1, -1).astype(int)


@pytest.mark.parametrize("size", [0, 1, 2, 7, 35, 128])
def test_vectorized_qubo_to_ising_matches_scalar_reference(size):
    """Vectorized qubo_matrix_to_ising_matrix matches scalar reference on all sizes."""
    rng = np.random.default_rng(1000 + size)
    qubo = np.triu(rng.normal(size=(size, size)))
    actual = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(qubo)
    expected = _reference_qubo_to_ising_scalar(qubo)
    assert actual.shape == (size + 1, size + 1)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    # Lower triangle and diagonal must remain strictly zero.
    np.testing.assert_array_equal(np.tril(actual), 0.0)


def test_vectorized_qubo_to_ising_ignores_lower_triangle():
    """Only diagonal and strict upper triangle contribute, matching scalar loop."""
    rng = np.random.default_rng(2026)
    dense = rng.normal(size=(25, 25))
    actual = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(dense)
    expected = _reference_qubo_to_ising_scalar(dense)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("size", [1, 2, 12, 64, 150])
def test_incremental_local_search_exact_on_integers(size):
    """Incremental field updates reproduce the exact integer-matrix trajectory."""
    rng = np.random.default_rng(3000 + size)
    ising = np.triu(rng.integers(-7, 8, size=(size + 1, size + 1)).astype(float))
    init_bin = rng.integers(0, 2, size=size)

    actual = _solve_ising_local_search(ising, initial_binary=init_bin, max_iter=2000)
    expected = _reference_local_search_matvec(
        ising, initial_binary=init_bin, max_iter=2000
    )
    np.testing.assert_array_equal(actual, expected)


def test_incremental_local_search_handles_empty_matrix():
    """Empty Ising matrix exits cleanly without indexing errors."""
    empty = np.zeros((0, 0), dtype=float)
    result = _solve_ising_local_search(empty, max_iter=10)
    assert result.shape == (1, 0)
    assert result.dtype == int


def test_incremental_local_search_handles_ill_conditioned_floats():
    """Exact single-spin guard prevents float64 drift from stalling or cycling."""
    rng = np.random.default_rng(77)
    size = 80
    # Mix huge and tiny couplings so incremental sums accumulate rounding error.
    ising = np.triu(rng.normal(size=(size + 1, size + 1)), 1)
    ising[:10, 10:] *= 1e8
    ising[10:, 10:] *= 1e-6

    spins = _solve_ising_local_search(ising, max_iter=2000)[0]
    weights = np.triu(ising)
    coupling = weights + weights.T
    np.fill_diagonal(coupling, 0.0)
    exact_deltas = -2.0 * spins * (coupling @ spins)
    assert float(np.min(exact_deltas)) >= -1e-12


def test_solve_qubo_local_search_end_to_end():
    """solve_qubo(..., solver='local_search') reaches a valid binary local minimum."""
    rng = np.random.default_rng(99)
    size = 100
    raw = rng.normal(size=(size, size))
    quadratic = 0.5 * (raw + raw.T)
    linear = rng.normal(size=size)
    initial = rng.integers(0, 2, size=size)

    solution = solve_qubo(quadratic, linear, initial, solver="local_search")
    assert solution.shape == (size,)
    assert set(np.unique(solution)).issubset({0, 1})

    base_obj = float(0.5 * solution @ quadratic @ solution + linear @ solution)
    for idx in range(size):
        candidate = solution.copy()
        candidate[idx] ^= 1
        cand_obj = float(0.5 * candidate @ quadratic @ candidate + linear @ candidate)
        assert cand_obj >= base_obj - 1e-9
