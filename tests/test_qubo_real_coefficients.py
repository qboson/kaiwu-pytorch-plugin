"""An Ising conversion must not silently solve a different real objective."""

import warnings

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import QuadraticLinearSolver, solve_qubo


@pytest.mark.parametrize("imag", [1.0, np.nan, np.inf])
def test_imaginary_terms_rejected_at_conversion(imag):
    solver = QuadraticLinearSolver()
    coefficients = np.array([[complex(-1, imag)]])
    with pytest.raises(ValueError, match="qubo_matrix.*real"):
        solver.qubo_matrix_to_ising_matrix(coefficients)
    with pytest.raises(ValueError, match="quadratic_matrix.*real"):
        solver.solve(coefficients, np.zeros(1))
    with pytest.raises(ValueError, match="linear_vector.*real"):
        solve_qubo(np.zeros((1, 1)), coefficients[0], np.zeros(1))


def test_real_payload_in_complex_storage():
    solver = QuadraticLinearSolver()
    matrix = np.array([[1, 2], [3, 4]])
    linear = np.array([0.25, -0.5])
    reference = solver.solve(matrix, linear)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = solver.solve(matrix.astype(complex), linear.astype(complex))
    np.testing.assert_array_equal(result, reference)
