"""Compare independent Ising solves with brute-force global enumeration."""

from itertools import product

import numpy as np
import pytest

from kaiwu.torch_plugin import ComponentwiseIsingSolver


class Enumerator:
    """Return every assignment, with the best assigned to the end of the pool."""

    def __init__(self):
        self.sizes = []

    def solve(self, matrix):
        self.sizes.append(len(matrix))
        candidates = _all_spins(len(matrix))
        order = np.argsort(_scores(matrix, candidates))
        return candidates[order]


def _all_spins(count):
    return np.array(list(product((-1.0, 1.0), repeat=count)))


def _scores(matrix, candidates):
    return np.sum((candidates @ matrix) * candidates, axis=1)


def test_splits_disconnected_ising_components():
    # Interleaved indices ensure assignments are scattered back to original order.
    matrix = np.diag([2.0, -3.0, 4.0, 2.0, 5.0])
    matrix[0, 3] = matrix[3, 0] = -2
    matrix[1, 4] = matrix[4, 1] = 3
    backend = Enumerator()
    original = matrix.copy()

    result = ComponentwiseIsingSolver(backend).solve(matrix)

    assert backend.sizes == [2, 2]
    assert result.shape == (1, len(matrix))
    assert _scores(matrix, result)[0] == _scores(matrix, _all_spins(len(matrix))).max()
    np.testing.assert_array_equal(matrix, original)


def test_reference_fields_do_not_join_independent_components():
    matrix = np.zeros((6, 6))
    matrix[0, 1] = matrix[1, 0] = 2
    matrix[2, 4] = matrix[4, 2] = -3
    matrix[-1, :-1] = matrix[:-1, -1] = [3, -5, 1, -7, 6]
    backend = Enumerator()

    result = ComponentwiseIsingSolver(backend, reference_spin=True).solve(matrix)

    assert backend.sizes == [3, 3]
    assert result[0, -1] == 1
    assert result[0, 3] == -1
    assert _scores(matrix, result)[0] == _scores(matrix, _all_spins(len(matrix))).max()


@pytest.mark.parametrize("matrix", [
    np.array([[0, 1], [2, 0]]), np.array([[np.inf]]), np.ones((2, 3)),
])
def test_invalid_matrix_fails_before_solving(matrix):
    backend = Enumerator()
    with pytest.raises(ValueError, match="Ising matrix"):
        ComponentwiseIsingSolver(backend).solve(matrix)
    assert backend.sizes == []


def test_non_spin_candidate_fails():
    class InvalidSampler:
        def solve(self, _matrix):
            return [0, 1]

    with pytest.raises(ValueError, match="spin rows"):
        ComponentwiseIsingSolver(InvalidSampler()).solve(np.array([[0, 1], [1, 0]]))
