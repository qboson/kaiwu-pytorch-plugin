"""Mathematical and boundary contract tests for ``optimization.qubo``.

Every test runs purely on CPU using NumPy and public APIs
(``AVAILABLE_SOLVERS``, ``QuadraticLinearSolver``, and ``solve_qubo``).
The suite verifies upper-triangular Ising structure, linearity and additivity,
exact QUBO-to-Ising equivalence across all binary states under both auxiliary
spin gauges, asymmetric quadratic symmetrization invariance, local-search
monotonic descent and global optimality on small problems, determinism, and
strict input validation.
"""

import itertools
from typing import List, Tuple

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import (
    AVAILABLE_SOLVERS,
    QuadraticLinearSolver,
    solve_qubo,
)


def _evaluate_qubo_matrix(qubo_matrix: np.ndarray, binary_vec: np.ndarray) -> float:
    """Evaluate ``x^T @ Q @ x`` for an upper-triangular QUBO matrix."""
    vec = np.asarray(binary_vec, dtype=float)
    return float(vec @ qubo_matrix @ vec)


def _evaluate_quadratic_linear(
    quadratic_matrix: np.ndarray,
    linear_vector: np.ndarray,
    binary_vec: np.ndarray,
) -> float:
    """Evaluate ``0.5 * x^T @ Q @ x + c^T @ x`` for a binary vector."""
    vec = np.asarray(binary_vec, dtype=float)
    return float(0.5 * (vec @ quadratic_matrix @ vec) + linear_vector @ vec)


def _evaluate_ising_objective(ising_matrix: np.ndarray, spins: np.ndarray) -> float:
    """Evaluate the positive Ising objective ``s^T @ M @ s``."""
    vec = np.asarray(spins, dtype=float)
    return float(vec @ ising_matrix @ vec)


def _brute_force_qubo_min(
    quadratic_matrix: np.ndarray,
    linear_vector: np.ndarray,
) -> Tuple[float, List[np.ndarray]]:
    """Return the exact minimum energy and all minimizing binary states."""
    num_vars = linear_vector.shape[0]
    best_energy = float("inf")
    best_states: List[np.ndarray] = []
    for bits in itertools.product((0, 1), repeat=num_vars):
        state = np.array(bits, dtype=int)
        energy = _evaluate_quadratic_linear(quadratic_matrix, linear_vector, state)
        if energy < best_energy - 1e-12:
            best_energy = energy
            best_states = [state]
        elif abs(energy - best_energy) <= 1e-12:
            best_states.append(state)
    return best_energy, best_states


def test_available_solvers_contract() -> None:
    """AVAILABLE_SOLVERS exposes the documented built-in solver names."""
    assert "local_search" in AVAILABLE_SOLVERS
    assert "sa" in AVAILABLE_SOLVERS
    assert "kaiwu_cim" in AVAILABLE_SOLVERS
    assert len(AVAILABLE_SOLVERS) == len(set(AVAILABLE_SOLVERS))


def test_qubo_matrix_to_ising_structure_and_gauge_equivalence() -> None:
    """Ising matrix is upper-triangular with zero diagonal and matches QUBO up to constant."""
    qubo_matrix = np.array(
        [
            [-1.5, 2.0, -0.75, 1.25],
            [0.0, 0.8, 1.6, -2.2],
            [0.0, 0.0, -0.4, 0.9],
            [0.0, 0.0, 0.0, 1.1],
        ],
        dtype=float,
    )
    ising_matrix = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(qubo_matrix)

    assert ising_matrix.shape == (5, 5)
    assert ising_matrix.dtype == float
    np.testing.assert_array_equal(np.diag(ising_matrix), np.zeros(5, dtype=float))
    np.testing.assert_array_equal(np.tril(ising_matrix, k=-1), np.zeros((5, 5), dtype=float))

    offsets: List[float] = []
    for bits in itertools.product((0, 1), repeat=4):
        binary_vec = np.array(bits, dtype=float)
        qubo_val = _evaluate_qubo_matrix(qubo_matrix, binary_vec)
        base_spins = np.r_[2.0 * binary_vec - 1.0, 1.0]
        for gauge in (1.0, -1.0):
            ising_val = _evaluate_ising_objective(ising_matrix, gauge * base_spins)
            offsets.append(ising_val - qubo_val)

    np.testing.assert_allclose(offsets, offsets[0], atol=1e-12, rtol=1e-12)


def test_qubo_matrix_to_ising_linearity_and_additivity() -> None:
    """qubo_matrix_to_ising_matrix is strictly linear in the input QUBO matrix."""
    qubo_a = np.array(
        [[1.0, -2.0, 0.5], [0.0, 0.25, 1.5], [0.0, 0.0, -0.75]],
        dtype=float,
    )
    qubo_b = np.array(
        [[-0.5, 1.25, -1.0], [0.0, 2.0, -0.5], [0.0, 0.0, 0.4]],
        dtype=float,
    )
    ising_a = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(qubo_a)
    ising_b = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(qubo_b)
    ising_combined = QuadraticLinearSolver.qubo_matrix_to_ising_matrix(
        2.5 * qubo_a - 1.5 * qubo_b
    )
    np.testing.assert_allclose(
        ising_combined,
        2.5 * ising_a - 1.5 * ising_b,
        atol=1e-12,
        rtol=1e-12,
    )


def test_qubo_matrix_to_ising_rejects_invalid_matrices() -> None:
    """qubo_matrix_to_ising_matrix rejects non-square and non-finite inputs."""
    with pytest.raises(ValueError, match="square matrix"):
        QuadraticLinearSolver.qubo_matrix_to_ising_matrix(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="square matrix"):
        QuadraticLinearSolver.qubo_matrix_to_ising_matrix(np.ones((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        QuadraticLinearSolver.qubo_matrix_to_ising_matrix(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="finite"):
        QuadraticLinearSolver.qubo_matrix_to_ising_matrix(np.array([[1.0, np.inf], [0.0, 1.0]]))


def test_solver_symmetrization_and_general_qubo_equivalence() -> None:
    """solve() symmetrizes asymmetric Q and matches 0.5*x^T Q x + c^T x up to constant."""
    asym_q = np.array(
        [
            [1.2, 3.0, -1.4, 0.6],
            [-1.0, -0.8, 2.2, -0.4],
            [0.4, 0.2, 1.5, 1.8],
            [-0.2, 1.0, -0.6, -1.1],
        ],
        dtype=float,
    )
    sym_q = 0.5 * (asym_q + asym_q.T)
    linear_vec = np.array([0.7, -1.3, 0.4, -0.9], dtype=float)

    solver = QuadraticLinearSolver()
    ising_asym = solver.solve(asym_q, linear_vec)
    ising_sym = solver.solve(sym_q, linear_vec)
    ising_transposed = solver.solve(asym_q.T, linear_vec)

    np.testing.assert_allclose(ising_asym, ising_sym, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(ising_asym, ising_transposed, atol=1e-12, rtol=1e-12)

    offsets: List[float] = []
    for bits in itertools.product((0, 1), repeat=4):
        binary_vec = np.array(bits, dtype=float)
        expected_val = _evaluate_quadratic_linear(asym_q, linear_vec, binary_vec)
        spins = np.r_[2.0 * binary_vec - 1.0, 1.0]
        ising_val = _evaluate_ising_objective(ising_asym, spins)
        offsets.append(ising_val - expected_val)

    np.testing.assert_allclose(offsets, offsets[0], atol=1e-12, rtol=1e-12)


def test_solver_rejects_mismatched_and_non_finite_terms() -> None:
    """QuadraticLinearSolver.solve validates square Q, matching 1D c, and finiteness."""
    solver = QuadraticLinearSolver()
    with pytest.raises(ValueError, match="square matrix"):
        solver.solve(np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError, match="matching quadratic_matrix"):
        solver.solve(np.eye(3), np.ones(2))
    with pytest.raises(ValueError, match="matching quadratic_matrix"):
        solver.solve(np.eye(2), np.ones((2, 1)))
    with pytest.raises(ValueError, match="finite"):
        solver.solve(np.array([[1.0, np.nan], [0.0, 1.0]]), np.zeros(2))
    with pytest.raises(ValueError, match="finite"):
        solver.solve(np.eye(2), np.array([0.0, -np.inf]))


def test_solve_qubo_local_search_separable_global_optimum() -> None:
    """local_search recovers the exact optimum of a separable linear QUBO from any start."""
    zero_q = np.zeros((5, 5), dtype=float)
    linear_vec = np.array([-2.0, 1.5, -0.4, 3.2, -1.1], dtype=float)
    expected = np.array([1, 0, 1, 0, 1], dtype=int)

    for init_state in (
        np.zeros(5, dtype=int),
        np.ones(5, dtype=int),
        np.array([0, 1, 0, 1, 0], dtype=int),
    ):
        solution = solve_qubo(zero_q, linear_vec, init_state, solver="local_search")
        assert solution.shape == (5,)
        assert np.issubdtype(solution.dtype, np.integer)
        np.testing.assert_array_equal(solution, expected)


def test_solve_qubo_local_search_coupled_descent_and_determinism() -> None:
    """local_search finds global optimum on a coupled QUBO and is strictly deterministic."""
    coupled_q = np.array(
        [
            [0.0, -3.0, 0.0, 0.0],
            [-3.0, 0.0, -3.0, 0.0],
            [0.0, -3.0, 0.0, -3.0],
            [0.0, 0.0, -3.0, 0.0],
        ],
        dtype=float,
    )
    linear_vec = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)
    best_energy, _ = _brute_force_qubo_min(coupled_q, linear_vec)

    init_state = np.array([1, 0, 1, 0], dtype=int)
    init_energy = _evaluate_quadratic_linear(coupled_q, linear_vec, init_state)
    sol_first = solve_qubo(coupled_q, linear_vec, init_state, solver="local_search")
    sol_second = solve_qubo(coupled_q, linear_vec, init_state, solver="local_search")

    np.testing.assert_array_equal(sol_first, sol_second)
    assert set(sol_first.tolist()).issubset({0, 1})
    sol_energy = _evaluate_quadratic_linear(coupled_q, linear_vec, sol_first)
    assert sol_energy <= init_energy + 1e-12
    assert np.isclose(sol_energy, best_energy, atol=1e-12)


def test_solve_qubo_local_search_zero_objective_and_single_iteration_bound() -> None:
    """Zero objective keeps initial state; max_iter=1 never increases objective energy."""
    zero_q = np.zeros((4, 4), dtype=float)
    zero_c = np.zeros(4, dtype=float)
    init_state = np.array([1, 0, 1, 0], dtype=int)
    preserved = solve_qubo(zero_q, zero_c, init_state, solver="local_search")
    np.testing.assert_array_equal(preserved, init_state)

    linear_vec = np.array([-4.0, -3.0, -2.0, -1.0], dtype=float)
    start = np.zeros(4, dtype=int)
    one_step = solve_qubo(zero_q, linear_vec, start, solver="local_search", max_iter=1)
    assert _evaluate_quadratic_linear(zero_q, linear_vec, one_step) < 0.0
    assert int(np.sum(one_step != start)) in (1, 4)


def test_solve_qubo_rejects_invalid_initial_state_and_solver() -> None:
    """solve_qubo validates initial_state shape/values, max_iter, and solver name."""
    eye_q = np.eye(3, dtype=float)
    linear_vec = np.zeros(3, dtype=float)

    with pytest.raises(ValueError, match="variable size"):
        solve_qubo(eye_q, linear_vec, np.array([0, 1]), solver="local_search")

    with pytest.raises(ValueError, match="binary 0/1"):
        solve_qubo(eye_q, linear_vec, np.array([0, 2, 1]), solver="local_search")

    with pytest.raises(ValueError, match="binary 0/1"):
        solve_qubo(eye_q, linear_vec, np.array([-1, 0, 1]), solver="local_search")

    with pytest.raises(ValueError, match="positive integer"):
        solve_qubo(eye_q, linear_vec, np.array([0, 1, 0]), solver="local_search", max_iter=0)

    with pytest.raises(ValueError, match="Unsupported solver"):
        solve_qubo(eye_q, linear_vec, np.array([0, 1, 0]), solver="unknown_backend")
