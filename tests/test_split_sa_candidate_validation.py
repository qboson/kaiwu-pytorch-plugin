"""Regression tests for split_sa candidate validation and restored spin filtering."""

from __future__ import annotations

import numpy as np
import pytest

import kaiwu as kw
from kaiwu.torch_plugin.aifs import qubo


@pytest.fixture(autouse=True)
def _preserve_numpy_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _mock_sa_return(monkeypatch, payload_fn) -> None:
    """Replace SimulatedAnnealingOptimizer.solve with a deterministic stub."""

    class _StubSA:
        def __init__(self, **_kwargs):
            pass

        def solve(self, matrix):
            return payload_fn(matrix)

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", _StubSA)


def test_split_sa_skips_invalid_restored_candidate_with_lower_raw_score(
    monkeypatch,
) -> None:
    """A tied/non-spin restored row (with 0) must not beat valid +-1 spin rows."""
    # For s = [0, 1, 1], s^T M s = 0.0; for s = [1, 1, 1], s^T M s = +2.0.
    # Without filtering, the invalid row [0, 1, 1] wins min() and fails decoding.
    ising = np.array(
        [
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    _mock_sa_return(
        monkeypatch,
        lambda mat: np.vstack(
            [
                np.ones(mat.shape[0], dtype=int),
                -np.ones(mat.shape[0], dtype=int),
            ]
        ),
    )

    restored_rows = iter(
        [
            np.array([0, 1, 1], dtype=int),
            np.array([1, 1, 1], dtype=int),
        ]
    )
    monkeypatch.setattr(
        qubo.PrecisionSplitExplorer,
        "restore_solution",
        lambda self, row, vote=False: next(restored_rows),
    )

    best = qubo._solve_ising_split_sa(
        ising,
        target_precision=4,
        max_precision=4,
        max_bits=32,
        size_limit=2,
    )
    np.testing.assert_array_equal(best, np.array([[1, 1, 1]], dtype=int))

    # Exercise the full public solve_qubo path with an invalid row preceding a valid one.
    restored_rows_public = iter(
        [
            np.array([0, 1, 1], dtype=int),
            np.array([1, 1, 1], dtype=int),
        ]
    )
    monkeypatch.setattr(
        qubo.PrecisionSplitExplorer,
        "restore_solution",
        lambda self, row, vote=False: next(restored_rows_public),
    )
    binary = qubo.solve_qubo(
        np.array([[0.0, 8.0], [8.0, 0.0]]),
        np.zeros(2),
        np.array([0, 0], dtype=int),
        solver="split_sa",
        target_precision=4,
        max_precision=4,
        max_bits=32,
        size_limit=2,
    )
    np.testing.assert_array_equal(binary, np.array([1, 1], dtype=int))


def test_split_sa_raises_when_all_restored_candidates_are_invalid(
    monkeypatch,
) -> None:
    """When every restored candidate is invalid, raise a clear RuntimeError."""
    ising = qubo.QuadraticLinearSolver().solve(
        np.zeros((2, 2)),
        np.array([-2.0, 4.0]),
    )
    _mock_sa_return(monkeypatch, lambda mat: np.ones((2, mat.shape[0]), dtype=int))
    monkeypatch.setattr(
        qubo.PrecisionSplitExplorer,
        "restore_solution",
        lambda self, row, vote=False: np.array([0, 1, 1], dtype=int),
    )

    with pytest.raises(RuntimeError, match="no valid restored spin solutions"):
        qubo._solve_ising_split_sa(
            ising,
            target_precision=4,
            max_precision=4,
            max_bits=32,
            size_limit=2,
        )


@pytest.mark.parametrize(
    "bad_result_fn, match",
    [
        (lambda mat: np.empty((0, mat.shape[0])), "no solutions"),
        (lambda mat: np.ones((1, mat.shape[0] - 1)), "malformed split solutions"),
        (lambda mat: np.ones((1, 1, mat.shape[0])), "malformed split solutions"),
        (lambda mat: np.full((1, mat.shape[0]), 1.5), "non-spin split solutions"),
        (lambda mat: np.zeros((1, mat.shape[0])), "non-spin split solutions"),
    ],
)
def test_split_sa_rejects_malformed_or_non_spin_optimizer_outputs(
    monkeypatch,
    bad_result_fn,
    match: str,
) -> None:
    """Malformed shapes and fractional/non-spin solver rows are rejected cleanly."""
    ising = qubo.QuadraticLinearSolver().solve(
        np.zeros((2, 2)),
        np.array([-2.0, 4.0]),
    )
    _mock_sa_return(monkeypatch, bad_result_fn)

    with pytest.raises(RuntimeError, match=match):
        qubo._solve_ising_split_sa(
            ising,
            target_precision=4,
            max_precision=4,
            max_bits=32,
        )


def test_split_sa_accepts_array_like_ising_matrix(monkeypatch) -> None:
    """Passing a nested Python list to _solve_ising_split_sa does not raise TypeError."""
    ising_list = [
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 0.0],
    ]
    _mock_sa_return(monkeypatch, lambda mat: np.ones((1, mat.shape[0]), dtype=int))

    best = qubo._solve_ising_split_sa(
        ising_list,
        target_precision=4,
        max_precision=4,
        max_bits=32,
    )
    assert best.shape == (1, 3)
    assert np.all((best == -1) | (best == 1))
