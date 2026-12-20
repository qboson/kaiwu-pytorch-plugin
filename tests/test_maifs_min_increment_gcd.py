# -*- coding: utf-8 -*-
"""Regression tests for GCD-based min_increment resolution in MAIFS splitting."""

from __future__ import annotations

import inspect
from itertools import product

import kaiwu as kw
import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


def _sdk_minimum(matrix: np.ndarray) -> np.ndarray:
    """Return an exact minimum-energy spin state under Kaiwu's Hamiltonian."""
    spins = np.array(list(product((-1, 1), repeat=len(matrix))))
    energies = kw.common.hamiltonian(matrix, spins)
    return spins[[int(np.argmin(energies))]]


def _qubo_objective(
    binary_state: np.ndarray,
    quadratic_matrix: np.ndarray,
    linear_vector: np.ndarray,
) -> float:
    """Evaluate 0.5 * x^T Q x + l^T x for a binary vector."""
    state = np.asarray(binary_state, dtype=float)
    return float(0.5 * state @ quadratic_matrix @ state + linear_vector @ state)


@pytest.fixture
def offline_cim(monkeypatch):
    """Run real Kaiwu precision/splitting locally while stubbing cloud calls."""
    signature = inspect.signature(kw.cim.CIMOptimizer)
    submitted: list[np.ndarray] = []

    class OfflineCIM:
        def __init__(self, **kwargs):
            signature.bind(**kwargs)

        def solve(self, matrix):
            submitted.append(np.array(matrix, copy=True))
            return _sdk_minimum(matrix)

    monkeypatch.setattr(kw.cim, "CIMOptimizer", OfflineCIM)
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", None)
    return submitted


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[0, 3, 5], [3, 0, 0], [5, 0, 0]], dtype=int),
        np.array([[0, 5, -7], [5, 0, 7], [-7, 7, 0]], dtype=int),
        np.array([[0, 5, 8, -3], [5, 0, 0, 5], [8, 0, 0, -8], [-3, 5, -8, 0]], dtype=int),
        np.array([[0.0, 2.0, 5.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=float),
    ],
    ids=["odd-3-5", "odd-5-7", "mixed-3-5-8", "float-integral-2-5"],
)
def test_resolve_min_increment_uses_gcd_for_coprime_integer_entries(matrix: np.ndarray):
    """Coprime integer Ising entries must resolve to grid step 1, not min pairwise diff."""
    resolved = qubo.PrecisionSplitExplorer._resolve_min_increment(matrix, None)
    assert resolved == 1.0


@pytest.mark.parametrize(
    "matrix, explicit, expected",
    [
        (np.array([[0, 4, 6], [4, 0, -6], [6, -6, 0]], dtype=int), None, 2.0),
        (np.array([[0, -10, 15], [-10, 0, 0], [15, 0, 0]], dtype=int), None, 5.0),
        (np.array([[0, 4], [4, 0]], dtype=int), None, 4.0),
        (np.array([[0, -4], [-4, 0]], dtype=int), None, 4.0),
        (np.zeros((3, 3), dtype=int), None, 1),
        (np.full((2, 2), 5, dtype=int), None, 1),
        (np.array([[0, 3, 5], [3, 0, 0], [5, 0, 0]], dtype=int), 0.5, 0.5),
        (np.array([[0.0, 0.25, 1.0], [0.25, 0.0, 0.0], [1.0, 0.0, 0.0]]), None, 0.25),
    ],
    ids=[
        "common-factor-2",
        "common-factor-5",
        "single-positive",
        "single-negative",
        "all-zero",
        "constant-nonzero",
        "explicit-override",
        "non-integer-float",
    ],
)
def test_resolve_min_increment_preserves_common_divisor_and_edge_cases(
    matrix: np.ndarray,
    explicit: float | None,
    expected: float,
):
    """Common integer factors, explicit overrides, zeros, and non-integral floats stay intact."""
    assert qubo.PrecisionSplitExplorer._resolve_min_increment(matrix, explicit) == expected


def test_precision_split_explorer_preserves_exact_hamiltonian_without_rounding_distortion():
    """Exact 4-bit coprime Ising matrices must not be rounded off their integer grid."""
    ising = np.array(
        [
            [0.0, 3.0, 5.0, 0.0],
            [3.0, 0.0, 0.0, -5.0],
            [5.0, 0.0, 0.0, 3.0],
            [0.0, -5.0, 3.0, 0.0],
        ],
        dtype=float,
    )
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=4,
        max_bits=32,
        max_precision=4,
    )
    plan = explorer.search(ising)

    np.testing.assert_array_equal(plan.split_matrix, plan.adjusted_matrix)
    states = np.array(list(product((-1, 1), repeat=ising.shape[0])))
    expected_energy = kw.common.hamiltonian(plan.adjusted_matrix, states)
    expanded = np.array(
        [
            kw.preprocess.construct_split_solution(state, plan.last_var_idx)
            for state in states
        ]
    )
    split_energy = kw.common.hamiltonian(plan.split_matrix, expanded)
    np.testing.assert_allclose(
        split_energy - split_energy[0],
        expected_energy - expected_energy[0],
        rtol=0.0,
        atol=1e-12,
    )


def test_precision_split_explorer_triggers_splitting_and_preserves_energy_ratios():
    """Matrices exceeding target_precision with coprime entries must split instead of rounding."""
    ising = np.array(
        [
            [0.0, 5.0, 8.0, -3.0],
            [5.0, 0.0, 0.0, 5.0],
            [8.0, 0.0, 0.0, -8.0],
            [-3.0, 5.0, -8.0, 0.0],
        ],
        dtype=float,
    )
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=3,
        max_bits=64,
        max_precision=5,
    )
    plan = explorer.search(ising)

    assert plan.split_size > ising.shape[0]
    states = np.array(list(product((-1, 1), repeat=ising.shape[0])))
    expected_energy = kw.common.hamiltonian(plan.adjusted_matrix, states)
    expanded = np.array(
        [
            kw.preprocess.construct_split_solution(state, plan.last_var_idx)
            for state in states
        ]
    )
    split_energy = kw.common.hamiltonian(plan.split_matrix, expanded)
    np.testing.assert_allclose(
        split_energy - split_energy[0],
        expected_energy - expected_energy[0],
        rtol=0.0,
        atol=1e-12,
    )


def test_solve_qubo_kaiwu_cim_preserves_exact_argmin_on_coprime_couplings(
    offline_cim,
    tmp_path,
):
    """solve_qubo(..., solver='kaiwu_cim') must return a true QUBO minimizer on {-7,-5,0,5,7}."""
    target_sdk_ising = np.array(
        [
            [0.0, 5.0, 5.0, 5.0, -7.0, -7.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 7.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 7.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 7.0],
            [-7.0, 0.0, 0.0, 0.0, 0.0, 7.0],
            [-7.0, 7.0, 7.0, 7.0, 7.0, 0.0],
        ],
        dtype=float,
    )
    num_vars = 5
    quadratic_matrix = np.zeros((num_vars, num_vars), dtype=float)
    for row in range(num_vars):
        for col in range(row + 1, num_vars):
            quadratic_matrix[row, col] = -8.0 * target_sdk_ising[row, col]
            quadratic_matrix[col, row] = quadratic_matrix[row, col]
    linear_vector = np.array(
        [
            -4.0 * target_sdk_ising[row, num_vars] - 0.5 * np.sum(quadratic_matrix[row])
            for row in range(num_vars)
        ],
        dtype=float,
    )

    all_binary = np.array(list(product((0, 1), repeat=num_vars)))
    true_min = min(
        _qubo_objective(state, quadratic_matrix, linear_vector) for state in all_binary
    )

    result = qubo.solve_qubo(
        quadratic_matrix,
        linear_vector,
        np.zeros(num_vars, dtype=int),
        solver="kaiwu_cim",
        save_dir=tmp_path,
        cleanup_records=False,
        target_precision=4,
        max_precision=4,
        max_bits=64,
    )

    assert len(offline_cim) == 1
    np.testing.assert_array_equal(offline_cim[0], target_sdk_ising.astype(int))
    assert _qubo_objective(result, quadratic_matrix, linear_vector) == pytest.approx(true_min)
