"""Regression tests for normalizing split_matrix by min_increment in MAIFS."""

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


def _qubo_from_sdk_ising(sdk_ising: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert QuadraticLinearSolver + _to_kaiwu_ising_matrix for a zero-diag symmetric matrix."""
    num_vars = sdk_ising.shape[0] - 1
    quadratic_matrix = np.zeros((num_vars, num_vars), dtype=float)
    for row in range(num_vars):
        for col in range(row + 1, num_vars):
            quadratic_matrix[row, col] = -8.0 * sdk_ising[row, col]
            quadratic_matrix[col, row] = quadratic_matrix[row, col]
    linear_vector = np.array(
        [
            -4.0 * sdk_ising[row, num_vars] - 0.5 * np.sum(quadratic_matrix[row])
            for row in range(num_vars)
        ],
        dtype=float,
    )
    return quadratic_matrix, linear_vector


@pytest.fixture
def offline_cim(monkeypatch):
    """Run real Kaiwu precision/splitting locally while capturing submitted matrices."""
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
    "matrix, target_precision, start_precision, max_precision, precision_step",
    [
        (
            np.array(
                [
                    [0.0, 1.0, 2.0, 3.0, 1e-4],
                    [1.0, 0.0, -3.0, 0.0, 0.0],
                    [2.0, -3.0, 0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0, 0.0, 0.0],
                    [1e-4, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            8,
            9,
            9,
            1,
        ),
        (
            np.array(
                [
                    [0.0, 1.0, 7.0, 1e-8],
                    [1.0, 0.0, -7.0, 0.0],
                    [7.0, -7.0, 0.0, 0.0],
                    [1e-8, 0.0, 0.0, 0.0],
                ]
            ),
            qubo.DEFAULT_CIM_TARGET_PRECISION,
            qubo.DEFAULT_CIM_TARGET_PRECISION,
            22,
            qubo.DEFAULT_CIM_PRECISION_STEP,
        ),
        (
            np.array(
                [
                    [0.0, 1.0, 2.0, 3.0, 1e-6],
                    [1.0, 0.0, -3.0, 0.0, 0.0],
                    [2.0, -3.0, 0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0, 0.0, 0.0],
                    [1e-6, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            8,
            15,
            15,
            1,
        ),
    ],
    ids=[
        "composite-9bit-85-grid-vs-8bit-target",
        "default-14bit-coarse-step-22bit-299593-grid",
        "composite-15bit-5461-grid-vs-8bit-target",
    ],
)
def test_split_matrix_fits_within_target_precision_signed_integer_range(
    matrix,
    target_precision,
    start_precision,
    max_precision,
    precision_step,
):
    """Normalized split_matrix entries must fit in target_precision signed bits."""
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=target_precision,
        max_bits=64,
        start_precision=start_precision,
        max_precision=max_precision,
        precision_step=precision_step,
    )
    plan = explorer.search(matrix)

    max_signed = (1 << (target_precision - 1)) - 1
    assert np.all(plan.split_matrix == np.rint(plan.split_matrix))
    assert float(np.abs(plan.split_matrix).max()) <= max_signed

    # Exact Hamiltonian scaling relative to adjusted_matrix must be preserved.
    min_inc = explorer._resolve_min_increment(plan.adjusted_matrix, explorer.min_increment)
    states = np.array(list(product((-1, 1), repeat=matrix.shape[0])))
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
        (expected_energy - expected_energy[0]) / min_inc,
        rtol=0.0,
        atol=1e-9,
    )


def test_variable_splitting_with_common_divisor_respects_target_bit_bound():
    """When variable splitting triggers on a common-divisor matrix, split entries fit target bits."""
    matrix = np.array(
        [
            [0.0, 1.0, 2.0, 3.0, 1e-4],
            [1.0, 0.0, -3.0, 0.0, 0.0],
            [2.0, -3.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0, 0.0],
            [1e-4, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    # source_precision=9 quantizes to {-255, 0, 85, 170, 255} (gcd=85);
    # target_precision=2 allows only signed 2-bit integers {-1, 0, +1} and forces splitting.
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=2,
        max_bits=64,
        start_precision=9,
        max_precision=9,
    )
    plan = explorer.search(matrix)

    assert plan.split_size > matrix.shape[0]
    assert np.all(plan.split_matrix == np.rint(plan.split_matrix))
    assert float(np.abs(plan.split_matrix).max()) <= 1.0

    states = np.array(list(product((-1, 1), repeat=matrix.shape[0])))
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
        (expected_energy - expected_energy[0]) / 85.0,
        rtol=0.0,
        atol=1e-9,
    )


def test_fractional_min_increment_produces_exact_integers_without_round_distortion():
    """Explicit fractional min_increment must scale to exact target-bit integers."""
    matrix = np.array(
        [
            [0.0, 1.0, 3.0, 5.0],
            [1.0, 0.0, -5.0, 0.0],
            [3.0, -5.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
        ]
    )
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=4,
        max_bits=64,
        start_precision=4,
        max_precision=4,
        min_increment=0.5,
    )
    plan = explorer.search(matrix)

    max_signed = (1 << (4 - 1)) - 1
    assert np.all(plan.split_matrix == np.rint(plan.split_matrix))
    assert float(np.abs(plan.split_matrix).max()) <= max_signed
    # Rounding split_matrix to int for CIM submission must be a no-op.
    np.testing.assert_array_equal(np.round(plan.split_matrix), plan.split_matrix)

    states = np.array(list(product((-1, 1), repeat=matrix.shape[0])))
    expected_energy = kw.common.hamiltonian(plan.adjusted_matrix, states)
    expanded = np.array(
        [
            kw.preprocess.construct_split_solution(state, plan.last_var_idx)
            for state in states
        ]
    )
    split_energy = kw.common.hamiltonian(plan.split_matrix, expanded)
    scale = float(plan.precision_info["multiplier"])
    assert np.isfinite(scale) and scale == pytest.approx(2.0)
    np.testing.assert_allclose(
        split_energy - split_energy[0],
        scale * (expected_energy - expected_energy[0]),
        rtol=0.0,
        atol=1e-9,
    )


def test_solve_qubo_kaiwu_cim_submits_matrix_within_target_precision_bits(
    offline_cim,
    tmp_path,
):
    """End-to-end solve_qubo(..., solver='kaiwu_cim') must submit target_precision-bit integers."""
    sdk_ising = np.array(
        [
            [0.0, 1.0, 7.0, 1e-8],
            [1.0, 0.0, -7.0, 0.0],
            [7.0, -7.0, 0.0, 0.0],
            [1e-8, 0.0, 0.0, 0.0],
        ]
    )
    quadratic_matrix, linear_vector = _qubo_from_sdk_ising(sdk_ising)
    all_binary = np.array(list(product((0, 1), repeat=3)))
    expected_objectives = np.array(
        [
            float(0.5 * x @ quadratic_matrix @ x + linear_vector @ x)
            for x in all_binary
        ]
    )

    result = qubo.solve_qubo(
        quadratic_matrix,
        linear_vector,
        np.zeros(3, dtype=int),
        solver="kaiwu_cim",
        target_precision=qubo.DEFAULT_CIM_TARGET_PRECISION,
        max_bits=64,
        max_precision=22,
        precision_step=qubo.DEFAULT_CIM_PRECISION_STEP,
        save_dir=tmp_path,
        cleanup_records=False,
    )

    assert len(offline_cim) == 1
    submitted = offline_cim[0]
    max_signed_14bit = (1 << (qubo.DEFAULT_CIM_TARGET_PRECISION - 1)) - 1
    assert submitted.dtype.kind in "iu"
    assert int(np.abs(submitted).max()) <= max_signed_14bit
    actual_obj = float(0.5 * result @ quadratic_matrix @ result + linear_vector @ result)
    assert actual_obj == pytest.approx(expected_objectives.min(), abs=1e-6)


def test_unit_min_increment_leaves_plan_and_multiplier_unchanged():
    """Unit min_increment matrices must retain exact existing split_matrix and multiplier."""
    matrix = np.array(
        [
            [0.0, 1.0, -2.0],
            [1.0, 0.0, 3.0],
            [-2.0, 3.0, 0.0],
        ]
    )
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=4,
        max_bits=32,
        start_precision=4,
        max_precision=4,
    )
    plan = explorer.search(matrix)

    assert plan.precision_info["multiplier"] == pytest.approx(1.0)
    np.testing.assert_array_equal(plan.split_matrix, plan.adjusted_matrix)
