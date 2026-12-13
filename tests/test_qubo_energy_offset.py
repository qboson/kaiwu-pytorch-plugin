"""Recover the full original QUBO score, not just the ordering of solutions."""

from itertools import product

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import QuadraticLinearSolver


@pytest.mark.parametrize("quadratic, linear", [
    (np.array([[3., 2., -4.], [5., -1., 2.], [0., -7., 4.]]),
     np.array([2.5, -3., 1.])),
    (np.zeros((2, 2)), np.array([3., -1.])),
])
def test_absolute_cost_for_both_auxiliary_gauges(quadratic, linear):
    solver = QuadraticLinearSolver()
    matrix, offset = solver.solve_with_offset(quadratic, linear)
    assert matrix.tobytes() == solver.solve(quadratic, linear).tobytes()
    sdk = -(matrix + matrix.T) / 2
    for bits in product((0., 1.), repeat=len(linear)):
        x = np.array(bits)
        expected = 0.5 * x @ quadratic @ x + linear @ x
        for gauge in (-1, 1):
            spins = gauge * np.r_[2 * x - 1, 1.]
            assert spins @ matrix @ spins + offset == pytest.approx(expected)
            assert -(spins @ sdk @ spins) + offset == pytest.approx(expected)


def test_existing_validation_applies_to_offset_conversion():
    with pytest.raises(ValueError, match="finite"):
        QuadraticLinearSolver().solve_with_offset(np.zeros((1, 1)), np.array([np.nan]))
