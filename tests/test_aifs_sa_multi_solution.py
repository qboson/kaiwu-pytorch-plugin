# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for multi-row SA candidate selection in AIFS QUBO solving."""

from __future__ import annotations

import kaiwu as kw
import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


def _qubo_energy(
    quadratic: np.ndarray, linear: np.ndarray, binary: np.ndarray
) -> float:
    b = np.asarray(binary, dtype=float)
    return float(b @ quadratic @ b + linear @ b)


def test_solve_qubo_sa_selects_lowest_energy_row_when_size_limit_returns_many(
    monkeypatch,
) -> None:
    """solve_qubo(solver='sa') must decode the lowest-energy candidate row."""
    quadratic = np.array([[2.0, 0.0], [0.0, 2.0]])
    linear = np.array([-4.0, 1.0])
    # Optimal binary state is [1, 0] (energy -2.0); [0, 1] has energy +3.0,
    # [1, 1] has energy +1.0, [0, 0] has energy 0.0.
    candidates = np.array(
        [
            [-1, 1, 1],   # [0, 1], energy +3.0 (worst, placed first)
            [1, 1, 1],    # [1, 1], energy +1.0
            [1, -1, 1],   # [1, 0], energy -2.0 (optimal)
        ]
    )

    class _MultiRowSA:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def solve(self, ising_matrix):
            del ising_matrix
            return candidates

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", _MultiRowSA)

    result = qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=np.array([0, 0]),
        solver="sa",
        size_limit=3,
    )

    np.testing.assert_array_equal(result, np.array([1, 0]))
    assert _qubo_energy(quadratic, linear, result) == pytest.approx(-2.0)


def test_solve_qubo_sa_handles_negative_gauge_optimal_candidate(monkeypatch) -> None:
    """Gauge-flipped optimal spins (-s) have identical Ising energy and must win."""
    quadratic = np.array([[2.0, 0.0], [0.0, 2.0]])
    linear = np.array([-4.0, 1.0])
    candidates = np.array(
        [
            [-1, -1, 1],  # [0, 0], energy 0.0
            [-1, 1, -1],  # negative gauge of [1, 0], energy -2.0 (optimal)
        ]
    )

    class _MultiRowSA:
        def __init__(self, **kwargs):
            del kwargs

        def solve(self, ising_matrix):
            del ising_matrix
            return candidates

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", _MultiRowSA)

    result = qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=np.array([0, 0]),
        solver="sa",
        size_limit=2,
    )

    np.testing.assert_array_equal(result, np.array([1, 0]))
    assert _qubo_energy(quadratic, linear, result) == pytest.approx(-2.0)


def test_binary_from_solver_solution_selects_min_energy_row() -> None:
    """_binary_from_solver_solution selects minimum s^T M s when ising_matrix is given."""
    ising = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [-1.0, 1.0, 0.0]])
    # Row 0: [-1, 1, 1] -> s^T M s = +4.0 ([0, 1])
    # Row 1: [1, -1, 1] -> s^T M s = -4.0 ([1, 0], optimal)
    rows = np.array([[-1, 1, 1], [1, -1, 1]])
    decoded = qubo._binary_from_solver_solution(rows, num_variables=2, ising_matrix=ising)
    np.testing.assert_array_equal(decoded, np.array([1, 0]))


def test_binary_from_solver_solution_rejects_invalid_spin_in_later_row() -> None:
    """Invalid spin values in non-first rows must be rejected."""
    ising = np.array([[0.0, -1.0], [-1.0, 0.0]])
    rows = np.array([[1.0, 1.0], [0.5, 1.0]])

    with pytest.raises(RuntimeError, match="-1/1"):
        qubo._binary_from_solver_solution(rows, num_variables=1, ising_matrix=ising)


def test_binary_from_solver_solution_defaults_to_first_row_without_ising_matrix() -> None:
    """Direct callers omitting ising_matrix keep backward-compatible row-0 decoding."""
    rows = np.array([[1, -1, 1], [-1, 1, 1]])
    decoded = qubo._binary_from_solver_solution(rows, num_variables=2)
    np.testing.assert_array_equal(decoded, np.array([1, 0]))
