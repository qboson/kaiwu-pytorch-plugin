"""Regression tests for QUBO initial-state validation."""

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import (
    _solve_ising_local_search,
    _solve_ising_sa,
    solve_qubo,
)


@pytest.mark.parametrize("state", [[0.9, 1], [-0.5, 1], [1.9, 0], [float('nan'), 0]])
def test_solve_qubo_rejects_fractional_initial_state(state):
    with pytest.raises(ValueError, match="binary"):
        solve_qubo(np.zeros((2, 2)), np.zeros(2), state)


@pytest.mark.parametrize("state", [[0, 1], [0.0, 1.0], [False, True]])
def test_solve_qubo_accepts_binary_initial_state(state):
    result = solve_qubo(np.zeros((2, 2)), np.zeros(2), state)
    np.testing.assert_array_equal(result, [0, 1])


@pytest.mark.parametrize("solver", [_solve_ising_local_search, _solve_ising_sa])
def test_internal_solvers_reject_fractional_initial_state(solver):
    with pytest.raises(ValueError, match="0/1"):
        solver(np.zeros((3, 3)), initial_binary=[0.9, 1])
