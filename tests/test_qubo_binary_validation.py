"""Binary-state inputs must not be silently truncated by int conversion."""
import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


@pytest.mark.parametrize(
    "initial",
    [
        np.array([0.5, 1.0]),
        np.array([0.0, 1.9]),
        np.array([0.0, np.nan]),
        np.array([0.0, np.inf]),
        np.array(["0", "1"]),
        np.array([0.0, 1.0 + 1.0j]),
    ],
)
def test_solve_qubo_rejects_non_binary_initial_state(initial):
    with pytest.raises(ValueError, match="binary 0/1"):
        qubo.solve_qubo(
            np.zeros((2, 2)), np.array([-1.0, 1.0]), initial
        )


@pytest.mark.parametrize(
    "initial",
    [np.array([True, False]), np.array([1.0, 0.0]), [1, 0]],
)
def test_solve_qubo_accepts_exact_binary_initial_state(initial):
    result = qubo.solve_qubo(
        np.zeros((2, 2)), np.array([-1.0, 1.0]), initial
    )
    assert result.tolist() == [1, 0]


@pytest.mark.parametrize("matrix", [np.nan, np.inf, -np.inf])
def test_local_search_rejects_non_finite_matrix(matrix):
    with pytest.raises(ValueError, match="finite"):
        qubo._solve_ising_local_search(np.array([[matrix, 0.0], [0.0, 0.0]]))


@pytest.mark.parametrize("max_iter", [0, -1, 1.5, True, "10"])
def test_local_search_rejects_non_integer_max_iter(max_iter):
    with pytest.raises(ValueError, match="positive integer"):
        qubo._solve_ising_local_search(np.eye(2), max_iter=max_iter)


def test_local_search_rejects_fractional_initial_binary():
    with pytest.raises(ValueError, match="binary 0/1"):
        qubo._solve_ising_local_search(
            np.eye(3), initial_binary=np.array([0.5, 1.0])
        )
