"""Regression tests for avoiding float64 overflow in QUBO/Ising symmetrization."""

import numpy as np

from kaiwu.torch_plugin.optimization.qubo import (
    QuadraticLinearSolver,
    _to_kaiwu_ising_matrix,
)


def test_symmetrization_large_float64_values_stay_finite():
    """Large finite float64 values (~1e308) must not overflow intermediate sums."""
    large = 1.0e308
    mat = np.array([[large, large], [large, large]], dtype=np.float64)

    ising = _to_kaiwu_ising_matrix(mat)
    assert np.all(np.isfinite(ising))
    np.testing.assert_allclose(ising, -mat)

    q = np.array([[large, 0.0], [0.0, large]], dtype=np.float64)
    lin = np.zeros(2, dtype=np.float64)
    out = QuadraticLinearSolver().solve(q, lin)
    assert np.all(np.isfinite(out))
