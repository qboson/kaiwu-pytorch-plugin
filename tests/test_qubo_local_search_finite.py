"""Local-search Ising solver must reject non-finite matrices.

Without a finite check, NaN/inf objectives make every flip delta NaN, so no
flip is ever accepted and the solver silently returns the initial state as if
it were optimal. The simulated-annealing backend already rejects non-finite
matrices; local search must behave the same way.
"""
import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import _solve_ising_local_search


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[np.nan, 0.0], [0.0, 0.0]]),
        np.array([[np.inf, 0.0], [0.0, 0.0]]),
        np.array([[0.0, -np.inf], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [np.nan, 0.0]]),
    ],
)
def test_local_search_rejects_nonfinite_matrix(matrix):
    with pytest.raises(ValueError, match="finite"):
        _solve_ising_local_search(matrix, initial_binary=np.array([0]))


def test_local_search_rejects_nonfinite_without_initial_state():
    with pytest.raises(ValueError, match="finite"):
        _solve_ising_local_search(np.array([[np.nan]]))


def test_local_search_still_solves_finite_matrix():
    # Objective s0*s1 is minimized by opposite spins; starting from x=[1]
    # (spins [1, 1]) the solver must flip one spin.
    result = _solve_ising_local_search(
        np.array([[0.0, 1.0], [0.0, 0.0]]),
        initial_binary=np.array([1]),
    )
    assert result.shape == (1, 2)
    assert result[0, 0] * result[0, 1] == -1
