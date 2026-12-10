"""SA solves must be reproducible without resetting the caller's global RNG."""
import numpy as np
import pytest

import kaiwu as kw
from kaiwu.torch_plugin.optimization import qubo


QUADRATIC = np.array([[1.0, 0.5], [0.5, -2.0]])
LINEAR = np.array([-3.0, 4.0])
INITIAL = np.array([1, 0])


def _assert_rng_state_equal(left, right):
    """Compare full NumPy legacy RNG states without relying on tuple equality."""
    assert left[0] == right[0]
    np.testing.assert_array_equal(left[1], right[1])
    assert left[2:] == right[2:]


class _RecordingSA:
    """Stand-in that consumes the global RNG the way a real annealer does."""

    draws = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def solve(self, ising_matrix):
        _RecordingSA.draws.append(np.random.random())
        return np.array([[1, -1, 1]])


@pytest.fixture(autouse=True)
def preserve_caller_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.fixture
def fake_sa(monkeypatch):
    _RecordingSA.draws = []
    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", _RecordingSA)
    return _RecordingSA


def _solve(random_state=7):
    return qubo.solve_qubo(
        QUADRATIC,
        LINEAR,
        INITIAL,
        solver="sa",
        solver_kwargs={"random_state": random_state},
    )


def test_sa_solve_preserves_caller_rng_state(fake_sa):
    np.random.seed(20261210)
    state_before = np.random.get_state()

    _solve(random_state=7)

    _assert_rng_state_equal(state_before, np.random.get_state())


def test_sa_solve_restores_rng_when_solver_raises(monkeypatch, fake_sa):
    class _RaisingSA(fake_sa):
        def solve(self, ising_matrix):
            np.random.random()
            raise RuntimeError("solver failed")

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", _RaisingSA)
    np.random.seed(99)
    state_before = np.random.get_state()

    with pytest.raises(RuntimeError, match="solver failed"):
        _solve(random_state=7)

    _assert_rng_state_equal(state_before, np.random.get_state())


def test_sa_solve_keeps_local_reproducibility(fake_sa):
    def draws():
        fake_sa.draws = []
        _solve(random_state=7)
        return list(fake_sa.draws)

    assert draws() == draws()
