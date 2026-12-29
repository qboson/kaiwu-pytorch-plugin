"""Regression tests for symmetric/general QUBO matrices in qubo_matrix_to_ising_matrix."""

import itertools
import numpy as np

from kaiwu.torch_plugin.optimization.qubo import QuadraticLinearSolver


def _check_qubo_ising_equivalence(qubo_matrix: np.ndarray) -> None:
    ising = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(qubo_matrix)
    n = qubo_matrix.shape[0]
    diffs = []
    for bits in itertools.product((0, 1), repeat=n):
        x = np.array(bits, dtype=float)
        s = np.append(2.0 * x - 1.0, 1.0)
        q_val = float(x @ qubo_matrix @ x)
        i_val = float(s @ ising @ s)
        diffs.append(q_val - i_val)
    assert np.allclose(diffs, diffs[0], atol=1e-12)


def test_qubo_to_ising_handles_symmetric_and_general_qubo():
    """Symmetric, general, and upper-triangular QUBO matrices must all preserve objective."""
    rng = np.random.default_rng(0)
    general = rng.normal(size=(4, 4))
    symmetric = 0.5 * (general + general.T)
    upper = np.triu(general)

    _check_qubo_ising_equivalence(general)
    _check_qubo_ising_equivalence(symmetric)
    _check_qubo_ising_equivalence(upper)
