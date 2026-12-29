"""Check the AIFS auxiliary fields before any spin solver runs."""

from math import fsum

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import QuadraticLinearSolver


@pytest.mark.parametrize("shift", [0, 12, 24])
@pytest.mark.parametrize("sign", [-1, 1])
def test_small_mask_improvement_survives_opposite_pair_terms(shift, sign):
    """Compensating features must not turn a strict loss change into a tie."""
    scale = sign * 2.0 ** (shift + 2)
    offset = 2.0 ** (shift - 53)
    features = np.array([
        [1, scale, 0.5 + 2 * offset, -scale],
        [0, scale, 0, 0],
        [0, 0, 0, scale],
    ])
    target = np.array([0.5 - offset, 0, 0])
    # The squared loss is exactly quadratic in the four binary feature gates.
    quadratic = 2 * features.T @ features
    linear = -2 * features.T @ target
    matrix = QuadraticLinearSolver().solve(quadratic, linear)

    # Start from 1000. Turning off the first feature lowers the true loss by
    # (1 - target[0])**2 - target[0]**2 = 2 * offset. Compute the same
    # energy change from the exported couplings independently of BLAS order.
    assert matrix[0, -1] == 0.25 + 2 * offset
    spins = np.array([1, -1, -1, -1, 1])
    gain = 2 * fsum(matrix[0] * spins)
    assert gain == 2 * offset


def test_field_preserves_small_diagonal_after_large_opposite_terms():
    """An intermediate overflow must not mask a representable field."""
    upper = np.zeros((17, 17))
    upper[0, 0] = 2
    upper[0, 1:9] = 2.0**1023
    upper[0, 9:] = -(2.0**1023)
    matrix = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(upper)
    assert matrix[0, -1] == 1

    upper[0, 9:] = 0
    with pytest.raises(ValueError, match="field"):
        QuadraticLinearSolver.qubo_matrix_to_ising_matrix(upper)
