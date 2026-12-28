"""Local search scores flips by delta; results must match brute force.

The solver used to re-evaluate the full O(n^2) objective for every candidate
flip (O(n^3) per iteration). It now derives all flip deltas from one
matrix-vector product (O(n^2) per iteration). On integer matrices the
arithmetic is exact, so the greedy trajectory -- including first-index
tie-breaking -- must be identical to the brute-force reference below.
"""
import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import _solve_ising_local_search


def _brute_force(matrix, initial_binary=None, max_iter=2000):
    weights = np.triu(np.asarray(matrix, dtype=float))
    if initial_binary is None:
        spins = np.ones(weights.shape[0], dtype=int)
    else:
        spins = np.r_[2 * np.asarray(initial_binary, dtype=int) - 1, 1]

    def objective(candidate):
        return float(np.sum(weights * np.outer(candidate, candidate)))

    current = objective(spins)
    for _ in range(max_iter):
        best_delta, best_index, best_value = 0.0, -1, current
        for index in range(spins.size):
            candidate = spins.copy()
            candidate[index] *= -1
            value = objective(candidate)
            if value - current < best_delta:
                best_delta, best_index, best_value = value - current, index, value
        if best_index < 0:
            break
        spins[best_index] *= -1
        current = best_value
    return spins.reshape(1, -1)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("size", [1, 2, 5, 17, 40])
def test_delta_search_matches_brute_force(seed, size):
    rng = np.random.default_rng(seed)
    matrix = rng.integers(-5, 6, size=(size, size)).astype(float)
    np.testing.assert_array_equal(
        _solve_ising_local_search(matrix), _brute_force(matrix)
    )


@pytest.mark.parametrize("seed", range(4))
def test_delta_search_matches_brute_force_with_initial_state(seed):
    rng = np.random.default_rng(100 + seed)
    matrix = rng.integers(-5, 6, size=(21, 21)).astype(float)
    initial = rng.integers(0, 2, size=20)
    np.testing.assert_array_equal(
        _solve_ising_local_search(matrix, initial_binary=initial),
        _brute_force(matrix, initial_binary=initial),
    )


def test_delta_search_respects_max_iter():
    rng = np.random.default_rng(7)
    matrix = rng.integers(-5, 6, size=(30, 30)).astype(float)
    np.testing.assert_array_equal(
        _solve_ising_local_search(matrix, max_iter=1),
        _brute_force(matrix, max_iter=1),
    )


def test_diagonal_does_not_affect_flip_choice():
    # Diagonal terms are s[i]^2 == 1 constants; changing them must not
    # change which spins flip.
    rng = np.random.default_rng(3)
    matrix = np.triu(rng.integers(-5, 6, size=(15, 15)).astype(float), 1)
    shifted = matrix + np.diag(rng.integers(-100, 101, size=15).astype(float))
    np.testing.assert_array_equal(
        _solve_ising_local_search(matrix), _solve_ising_local_search(shifted)
    )


def test_result_is_a_local_optimum():
    rng = np.random.default_rng(11)
    matrix = rng.normal(size=(60, 60))
    spins = _solve_ising_local_search(matrix)[0]
    weights = np.triu(matrix)
    objective = float(np.sum(weights * np.outer(spins, spins)))
    for index in range(spins.size):
        candidate = spins.copy()
        candidate[index] *= -1
        assert float(np.sum(weights * np.outer(candidate, candidate))) >= objective - 1e-9
