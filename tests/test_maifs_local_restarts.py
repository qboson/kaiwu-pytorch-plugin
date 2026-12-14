"""Use deterministic restarts to escape a single-flip local minimum."""

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import solve_qubo


def test_seeded_restarts_improve_a_stuck_initial_solution():
    quadratic = np.array([[0, -4, 0], [-4, 0, 0], [0, 0, 0]])
    linear = np.array([1, 1, 5])
    initial = np.zeros(3, dtype=int)
    before = np.random.get_state()

    np.testing.assert_array_equal(solve_qubo(quadratic, linear, initial), [0, 0, 0])
    found = solve_qubo(quadratic, linear, initial, restarts=12, random_state=42)
    np.testing.assert_array_equal(found, [1, 1, 0])
    np.testing.assert_array_equal(
        solve_qubo(quadratic, linear, initial, restarts=12, random_state=42), found
    )
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], before[1])
    assert after[2:] == before[2:]


@pytest.mark.parametrize("restarts", [-1, 1.5])
def test_restarts_requires_a_nonnegative_integer(restarts):
    with pytest.raises(ValueError, match="nonnegative integer"):
        solve_qubo(np.zeros((1, 1)), [1.], [0], restarts=restarts)
