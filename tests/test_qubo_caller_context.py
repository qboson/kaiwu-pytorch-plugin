"""Regression tests for kpp_caller_context attribution in AIFS Ising solvers."""

import contextlib
import numpy as np

from kaiwu.torch_plugin.optimization import qubo


def test_solve_ising_sa_enters_kpp_caller_context(monkeypatch):
    """_solve_ising_sa must invoke optimizer.solve inside kpp_caller_context."""
    entered = []

    @contextlib.contextmanager
    def _spy_context():
        entered.append(True)
        yield

    class _DummyOptimizer:
        def __init__(self, **kwargs):
            del kwargs

        def solve(self, mat):
            assert len(entered) == 1
            return np.ones((1, mat.shape[0]), dtype=int)

    monkeypatch.setattr(qubo, "kpp_caller_context", _spy_context)
    monkeypatch.setattr(qubo.kw.classical, "SimulatedAnnealingOptimizer", _DummyOptimizer)

    mat = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=float)
    out = qubo._solve_ising_sa(mat, seed=0)
    assert out.shape == (1, 2)
    assert entered == [True]
