"""QUBO and Ising helpers for Alternating Ising Feature Selection (AIFS)."""

from __future__ import annotations

import hashlib
import importlib
import math
import shutil
import tempfile
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from threading import Lock
from time import time_ns
from typing import Any, Callable, cast

import numpy as np

import kaiwu as kw

from .._kaiwu_compat import normalize_task_mode

AVAILABLE_SOLVERS = (
    "local_search",
    "sa",
    "split_sa",
    "kaiwu_cim",
)

DEFAULT_CIM_TARGET_PRECISION = 14
DEFAULT_CIM_MAX_BITS = 1000
DEFAULT_CIM_MAX_PRECISION = 32
DEFAULT_CIM_PRECISION_STEP = 4
DEFAULT_CIM_SAMPLE_NUMBER = 1
DEFAULT_CIM_TASK_MODE = "optimization"

_CIM_CHECKPOINT_LOCK = Lock()


def _get_kaiwu_precision_helpers() -> tuple[Any, Any]:
    """Return Kaiwu precision helpers from the available module path."""
    for module_name in ("kaiwu.preprocess", "kaiwu.ising"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        adjust_precision = getattr(module, "adjust_ising_matrix_precision", None)
        calculate_bit_width = getattr(
            module,
            "calculate_ising_matrix_bit_width",
            None,
        )
        if adjust_precision is not None and calculate_bit_width is not None:
            return adjust_precision, calculate_bit_width
    raise ImportError("Kaiwu precision helpers are unavailable.")


def _get_kaiwu_split_helper() -> Any:
    """Return the Kaiwu precision-adaption split helper."""
    preprocess_module = importlib.import_module("kaiwu.preprocess")
    return getattr(preprocess_module, "perform_precision_adaption_split")


@dataclass
class PrecisionSplitPlan:
    """Store a Kaiwu CIM precision-adjustment and variable-splitting plan.

    The plan records one precision search result. It does not execute the CIM
    solver by itself.

    Args:
        source_precision: Source precision used to adjust the original Ising
            matrix.
        target_precision: Target precision for the split matrix submitted to
            Kaiwu CIM.
        max_bits: Maximum allowed variable count after splitting.
        adjusted_matrix: Ising matrix after precision adjustment.
        split_matrix: Ising matrix after variable splitting.
        last_var_idx: Mapping from split variables back to original variables.
        split_size: Variable count after splitting.
        precision_info: Metadata returned by Kaiwu precision calculation.
        history: Precision search attempt history.
    """

    source_precision: int
    target_precision: int
    max_bits: int
    adjusted_matrix: np.ndarray
    split_matrix: np.ndarray
    last_var_idx: np.ndarray
    split_size: int
    precision_info: dict[str, Any]
    history: list[dict[str, Any]]


def _validate_split_options(min_increment, penalty, round_to_increment):
    """Validate the splitting options forwarded to Kaiwu's split helper.

    Args:
        min_increment: User minimum increment, or None to resolve it from data.
        penalty: Splitting penalty coefficient, or None for the helper default.
        round_to_increment: Whether the helper should round to the increment.

    Returns:
        tuple: The validated ``(min_increment, penalty, round_to_increment)``
        with numpy booleans normalized to ``bool``.

    Raises:
        TypeError: If a value is not a real number (or bool, for
            ``round_to_increment``); bools are rejected for numeric options.
        ValueError: If ``min_increment`` is not positive and finite, or
            ``penalty`` is negative or not finite.
    """
    if min_increment is not None:
        if isinstance(min_increment, bool) or not isinstance(min_increment, Real):
            raise TypeError(
                "min_increment must be a positive finite number or None, got "
                f"{type(min_increment).__name__}: {min_increment!r}"
            )
        if not math.isfinite(min_increment) or min_increment <= 0:
            raise ValueError(
                "min_increment must be a positive finite number or None, got "
                f"{min_increment!r}"
            )
    if penalty is not None:
        if isinstance(penalty, bool) or not isinstance(penalty, Real):
            raise TypeError(
                "penalty must be a non-negative finite number or None, got "
                f"{type(penalty).__name__}: {penalty!r}"
            )
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError(
                "penalty must be a non-negative finite number or None, got "
                f"{penalty!r}"
            )
    if not isinstance(round_to_increment, (bool, np.bool_)):
        raise TypeError(
            "round_to_increment must be a bool, got "
            f"{type(round_to_increment).__name__}: {round_to_increment!r}"
        )
    return min_increment, penalty, bool(round_to_increment)


class PrecisionSplitExplorer:
    """Find a feasible Kaiwu precision/split plan under a bit-size limit.

    This is a local copy of the helper used in ``kaiwu_test``. It delays Kaiwu
    imports until use, so the default non-CIM QUBO backends do not require Kaiwu.

    Args:
        target_precision: Target precision after variable splitting.
        max_bits: Maximum allowed variable count after splitting.
        max_precision: Maximum source precision to test during search.
        min_precision: Backward-compatible alias for the starting precision.
        min_increment: Optional minimum increment passed to Kaiwu splitting.
        penalty: Optional splitting penalty coefficient.
        round_to_increment: Whether Kaiwu should round values to the increment.
        start_precision: Starting source precision for the search.
        precision_step: Coarse-search precision step.

    Raises:
        ValueError: If precision bounds, precision step, bit limit, or a
            splitting option value are invalid.
        TypeError: If a splitting option has the wrong type (``min_increment``
            and ``penalty`` must be real numbers or None without being bools,
            and ``round_to_increment`` must be a bool).
    """

    def __init__(
        self,
        target_precision: int = 8,
        max_bits: int | None = None,
        max_precision: int = 32,
        min_precision: int | None = None,
        min_increment: float | None = None,
        penalty: float | None = None,
        round_to_increment: bool = True,
        start_precision: int | None = None,
        precision_step: int = 4,
    ) -> None:
        """Initialize a Kaiwu precision-split explorer.

        Args:
            target_precision: Target precision after variable splitting.
            max_bits: Maximum allowed variable count after splitting.
            max_precision: Maximum source precision to test during search.
            min_precision: Backward-compatible alias for the starting precision.
            min_increment: Optional minimum increment passed to Kaiwu splitting.
            penalty: Optional splitting penalty coefficient.
            round_to_increment: Whether Kaiwu should round values to the
                increment.
            start_precision: Starting source precision for the search.
            precision_step: Coarse-search precision step.

        Raises:
            ValueError: If precision, bit-count, or splitting option values
                are invalid.
            TypeError: If ``precision_step`` is not an integer, or a splitting
                option has the wrong type.
        """
        if max_bits is None:
            raise ValueError("max_bits is required")
        if target_precision < 2:
            raise ValueError("target_precision must be at least 2")
        if start_precision is None:
            start_precision = min_precision
        if start_precision is None:
            start_precision = target_precision
        if start_precision < 2:
            raise ValueError("start_precision must be at least 2")
        if max_precision < start_precision:
            raise ValueError("max_precision must be no smaller than start_precision")
        if not isinstance(precision_step, Integral) or isinstance(precision_step, bool):
            raise TypeError("precision_step must be an integer")
        if precision_step < 1:
            raise ValueError("precision_step must be at least 1")
        min_increment, penalty, round_to_increment = _validate_split_options(
            min_increment,
            penalty,
            round_to_increment,
        )

        self.target_precision = int(target_precision)
        self.max_bits = int(max_bits)
        self.max_precision = int(max_precision)
        self.start_precision = int(start_precision)
        self.min_precision = self.start_precision
        self.precision_step = int(precision_step)
        self.min_increment = min_increment
        self.penalty = penalty
        self.round_to_increment = round_to_increment

        self.plan: PrecisionSplitPlan | None = None
        self.history: list[dict[str, Any]] = []

    @staticmethod
    def _resolve_min_increment(
        ising_matrix: np.ndarray,
        min_increment: float | None,
    ) -> float:
        """Resolve the minimum increment used during precision splitting.

        Args:
            ising_matrix: Input Ising matrix.
            min_increment: User-provided minimum increment, if any.

        Returns:
            Minimum increment passed to Kaiwu splitting.
        """
        if min_increment is not None:
            return min_increment
        params = np.unique(ising_matrix)
        if params.shape[0] < 2:
            return 1
        diff = np.diff(params)
        positive_diff = diff[diff > 0]
        if positive_diff.shape[0] == 0:
            return 1
        return float(positive_diff.min())

    @staticmethod
    def _adjust_to_precision(
        ising_matrix: np.ndarray,
        precision: int,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Adjust an Ising matrix to a target integer precision.

        Args:
            ising_matrix: Original Ising matrix.
            precision: Target integer precision.

        Returns:
            A tuple containing the adjusted matrix and Kaiwu precision metadata.

        Raises:
            ImportError: If the Kaiwu precision helpers are unavailable.
        """
        adjust_ising_matrix_precision, calculate_ising_matrix_bit_width = (
            _get_kaiwu_precision_helpers()
        )
        precision_info = calculate_ising_matrix_bit_width(ising_matrix, precision)
        if precision_info.get("multiplier") != float("inf"):
            adjusted_matrix = ising_matrix * precision_info.get("multiplier")
        else:
            adjusted_matrix = adjust_ising_matrix_precision(ising_matrix, precision)
        adjusted_matrix = np.round(adjusted_matrix).astype(int)
        return adjusted_matrix, precision_info

    def _build_plan(
        self,
        ising_matrix: np.ndarray,
        source_precision: int,
    ) -> PrecisionSplitPlan:
        """Build one precision-adjustment and variable-splitting plan.

        Args:
            ising_matrix: Original Ising matrix.
            source_precision: Source precision for this attempt.

        Returns:
            The split matrix, variable mapping, and related search metadata.

        Raises:
            ImportError: If the Kaiwu splitting helper is unavailable.
        """
        perform_precision_adaption_split = _get_kaiwu_split_helper()
        adjusted_matrix, precision_info = self._adjust_to_precision(
            ising_matrix,
            source_precision,
        )
        min_increment = self._resolve_min_increment(
            adjusted_matrix,
            self.min_increment,
        )
        split_matrix, last_var_idx = perform_precision_adaption_split(
            adjusted_matrix,
            param_bit=self.target_precision,
            min_increment=min_increment,
            penalty=self.penalty,
            round_to_increment=self.round_to_increment,
        )
        return PrecisionSplitPlan(
            source_precision=int(source_precision),
            target_precision=self.target_precision,
            max_bits=self.max_bits,
            adjusted_matrix=adjusted_matrix,
            split_matrix=split_matrix,
            last_var_idx=last_var_idx,
            split_size=int(split_matrix.shape[0]),
            precision_info=precision_info,
            history=list(self.history),
        )

    def _evaluate(
        self,
        ising_matrix: np.ndarray,
        source_precision: int,
        phase: str,
    ) -> PrecisionSplitPlan:
        """Build a split plan and record the precision-search attempt.

        Args:
            ising_matrix: Original Ising matrix.
            source_precision: Source precision for this attempt.
            phase: Search phase name, such as ``"coarse"`` or ``"fine"``.

        Returns:
            The precision-split plan produced by this attempt.

        Raises:
            ValueError: If the Ising matrix or precision arguments are invalid.
            RuntimeError: If a Kaiwu preprocessing helper fails.
        """
        plan = self._build_plan(ising_matrix, source_precision)
        attempt = {
            "source_precision": int(source_precision),
            "split_size": int(plan.split_size),
            "phase": phase,
            "precision_info": plan.precision_info,
        }
        self.history.append(attempt)
        plan.history = list(self.history)
        return plan

    def search(
        self,
        ising_matrix: np.ndarray,
    ) -> PrecisionSplitPlan:
        """Search for the highest feasible split precision under ``max_bits``.

        Args:
            ising_matrix: Original Ising matrix.

        Returns:
            The best feasible precision-split plan found by the search.

        Raises:
            ValueError: If the original matrix is not square or already exceeds
                ``max_bits``.
            RuntimeError: If no feasible precision is found.
        """
        ising_matrix = np.asarray(ising_matrix)
        if ising_matrix.ndim != 2 or ising_matrix.shape[0] != ising_matrix.shape[1]:
            raise ValueError("ising_matrix must be a square matrix")
        if ising_matrix.shape[0] > self.max_bits:
            raise ValueError("The original matrix size cannot be larger than max_bits")

        self.history = []
        best_plan = None
        previous_coarse_precision = None
        source_precision = self.start_precision

        while True:
            plan = self._evaluate(
                ising_matrix,
                source_precision,
                "coarse",
            )
            if plan.split_size <= self.max_bits:
                best_plan = plan
                previous_coarse_precision = source_precision
                if source_precision == self.max_precision:
                    self.plan = best_plan
                    return best_plan
                source_precision = min(
                    source_precision + self.precision_step,
                    self.max_precision,
                )
                continue

            if previous_coarse_precision is not None:
                for fine_precision in range(
                    previous_coarse_precision + 1,
                    source_precision,
                ):
                    fine_plan = self._evaluate(
                        ising_matrix,
                        fine_precision,
                        "fine",
                    )
                    if fine_plan.split_size <= self.max_bits:
                        best_plan = fine_plan
                    else:
                        break

            if best_plan is not None:
                best_plan.history = list(self.history)
                self.plan = best_plan
                return best_plan
            break

        msg = (
            "No feasible precision found: split matrix size exceeds max_bits "
            f"for source_precision in [{self.start_precision}, {self.max_precision}]"
        )
        if self.history:
            msg += (
                "; first attempted precision produced size "
                f"{self.history[0]['split_size']}"
            )
        raise RuntimeError(msg)

    def restore_solution(self, solution: np.ndarray, vote: bool = False) -> np.ndarray:
        """Restore a split-problem solution to the original variable space.

        Args:
            solution: Solution vector for the split problem.
            vote: Whether to use Kaiwu voting restoration when supported.

        Returns:
            Restored solution over the original variables.

        Raises:
            ValueError: If ``search`` has not been called.
            ImportError: If the Kaiwu restoration helper is unavailable.
        """
        if self.plan is None:
            raise ValueError("search or fit must be called before restoring")
        return _restore_kaiwu_split_solution(solution, self.plan.last_var_idx, vote)


def _restore_kaiwu_split_solution(
    solution: np.ndarray,
    last_var_idx: Any,
    vote: bool,
) -> np.ndarray:
    """Restore a split Kaiwu solution across supported Kaiwu versions."""
    preprocess_module = importlib.import_module("kaiwu.preprocess")
    restore_with_vote = cast(
        Callable[[np.ndarray, Any, bool], np.ndarray] | None,
        getattr(preprocess_module, "restore_splitted_solution", None),
    )
    if restore_with_vote is not None:
        return restore_with_vote(solution, last_var_idx, vote)

    restore_without_vote = cast(
        Callable[[np.ndarray, Any], np.ndarray],
        getattr(preprocess_module, "restore_split_solution"),
    )
    return restore_without_vote(solution, last_var_idx)


class QuadraticLinearSolver:
    """Convert QUBO quadratic and linear terms to an Ising matrix."""

    @staticmethod
    def qubo_matrix_to_ising_matrix(qubo_matrix: np.ndarray) -> np.ndarray:
        """Convert an upper-triangular QUBO matrix to an auxiliary-spin Ising matrix.

        The returned upper-triangular matrix ``M`` represents the positive
        objective ``s.T @ M @ s``. With ``x = (s[:-1] * s[-1] + 1) / 2``,
        this equals ``x.T @ qubo_matrix @ x`` up to a state-independent constant.
        SDK adapters convert it to ``-(M + M.T) / 2`` for submission.

        Args:
            qubo_matrix: Upper-triangular QUBO matrix.

        Returns:
            Ising matrix with one auxiliary spin appended.

        Raises:
            ValueError: If ``qubo_matrix`` is not a finite square matrix.
        """
        qubo_matrix = np.asarray(qubo_matrix, dtype=float)
        if qubo_matrix.ndim != 2 or qubo_matrix.shape[0] != qubo_matrix.shape[1]:
            raise ValueError("qubo_matrix must be a square matrix")
        if not np.all(np.isfinite(qubo_matrix)):
            raise ValueError("qubo_matrix must contain only finite values")

        num_variables = qubo_matrix.shape[0]
        auxiliary_index = num_variables
        ising_matrix = np.zeros((num_variables + 1, num_variables + 1), dtype=float)

        for row in range(num_variables):
            diagonal = float(qubo_matrix[row, row])
            ising_matrix[row, auxiliary_index] += 0.5 * diagonal
            for col in range(row + 1, num_variables):
                coefficient = float(qubo_matrix[row, col])
                pair_weight = 0.25 * coefficient
                ising_matrix[row, col] += pair_weight
                ising_matrix[row, auxiliary_index] += pair_weight
                ising_matrix[col, auxiliary_index] += pair_weight

        return ising_matrix

    def solve(
        self,
        quadratic_matrix: np.ndarray,
        linear_vector: np.ndarray,
    ) -> np.ndarray:
        """Convert QUBO terms to the equivalent Ising matrix.

        Args:
            quadratic_matrix: QUBO quadratic term ``Q`` in
                ``0.5 * x.T @ Q @ x + linear_vector @ x``.
            linear_vector: QUBO linear term.

        Returns:
            Upper-triangular positive Ising objective with one auxiliary spin
            appended, using the convention of ``qubo_matrix_to_ising_matrix``.

        Raises:
            ValueError: If terms have incompatible shapes or non-finite values.
        """
        quadratic_matrix = np.asarray(quadratic_matrix, dtype=float)
        linear_vector = np.asarray(linear_vector, dtype=float)
        if quadratic_matrix.ndim != 2 or (
            quadratic_matrix.shape[0] != quadratic_matrix.shape[1]
        ):
            raise ValueError("quadratic_matrix must be a square matrix")
        if (
            linear_vector.ndim != 1
            or linear_vector.shape[0] != quadratic_matrix.shape[0]
        ):
            raise ValueError(
                "linear_vector must be a vector with length matching quadratic_matrix"
            )
        if not np.all(np.isfinite(quadratic_matrix)) or not np.all(
            np.isfinite(linear_vector)
        ):
            raise ValueError(
                "quadratic_matrix and linear_vector must contain only finite values"
            )

        symmetric_quadratic = 0.5 * (quadratic_matrix + quadratic_matrix.T)
        qubo_matrix = np.triu(symmetric_quadratic, 1)
        np.fill_diagonal(
            qubo_matrix,
            linear_vector + 0.5 * np.diag(symmetric_quadratic),
        )
        return self.qubo_matrix_to_ising_matrix(qubo_matrix)


def _to_kaiwu_ising_matrix(ising_matrix: np.ndarray) -> np.ndarray:
    """Map the positive spin objective to the SDK's symmetric negative Hamiltonian."""
    matrix = np.asarray(ising_matrix, dtype=float)
    return -(matrix + matrix.T) / 2


def _solve_ising_local_search(
    ising_matrix: np.ndarray,
    initial_binary: np.ndarray | None = None,
    max_iter: int = 2000,
) -> np.ndarray:
    """Solve an Ising matrix with local greedy spin flips.

    Args:
        ising_matrix: Square Ising matrix with an auxiliary spin.
        initial_binary: Optional initial binary state for the original QUBO
            variables.
        max_iter: Maximum number of greedy-improvement iterations.

    Returns:
        One or more spin solutions encoded as ``-1`` and ``1`` values.

    Raises:
        ValueError: If input shapes or values are invalid.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    matrix = np.asarray(ising_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("ising_matrix must be a square matrix")

    if initial_binary is None:
        spins = np.ones(matrix.shape[0], dtype=int)
    else:
        binary = np.asarray(initial_binary, dtype=int)
        if binary.ndim != 1 or binary.shape[0] != matrix.shape[0] - 1:
            raise ValueError("initial_binary must match the QUBO variable size")
        if not np.all((binary == 0) | (binary == 1)):
            raise ValueError("initial_binary must contain only 0/1 values")
        spins = np.r_[2 * binary - 1, 1].astype(int)

    weights = np.triu(matrix)
    # Objective is sum_{i <= j} weights[i, j] * s[i] * s[j]. Flipping spin k
    # only changes its coupling terms, by delta_k = -2 * s[k] * field[k],
    # where field[k] sums the couplings from k to every other spin. Scoring
    # all flips from one matrix-vector product is O(n^2) per iteration,
    # instead of re-evaluating the O(n^2) objective for each of the n
    # candidates (O(n^3) per iteration).
    coupling = weights + weights.T
    np.fill_diagonal(coupling, 0.0)

    for _ in range(int(max_iter)):
        if spins.size == 0:
            break
        deltas = -2.0 * spins * (coupling @ spins)
        best_index = int(np.argmin(deltas))
        if deltas[best_index] >= 0.0:
            break
        spins[best_index] *= -1

    return spins.reshape(1, -1).astype(int)


def _solve_ising_sa(
    ising_matrix: np.ndarray,
    initial_binary: np.ndarray | None = None,
    max_iter: int = 2000,
    random_state: int = 0,
    **optimizer_kwargs: object,
) -> np.ndarray:
    """Solve a positive spin objective with Kaiwu classical simulated annealing.

    Symmetrize and negate the objective matrix before SDK submission, so its
    negative Hamiltonian has the same minima as the original objective.

    Args:
        ising_matrix: Square Ising matrix with an auxiliary spin.
        initial_binary: Optional initial binary state for the original QUBO
            variables. Kaiwu SA does not consume this state directly, but it is
            validated to keep the solver contract consistent.
        max_iter: Backward-compatible positive iteration hint from the previous
            local SA solver. Kaiwu-specific schedule options should be passed
            through ``optimizer_kwargs``.
        random_state: Seed applied to NumPy before invoking Kaiwu SA. The
            caller's global NumPy RNG state is restored when the solver
            returns or raises.
        **optimizer_kwargs: Keyword arguments passed to
            ``kw.classical.SimulatedAnnealingOptimizer``.

    Returns:
        One or more spin solutions encoded as ``-1`` and ``1`` values.

    Raises:
        ValueError: If input shapes or values are invalid.
        RuntimeError: If Kaiwu SA does not return a solution.
    """
    if max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    matrix = np.asarray(ising_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("ising_matrix must be a square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("ising_matrix must contain only finite values")

    if initial_binary is not None:
        binary = np.asarray(initial_binary, dtype=int)
        if binary.ndim != 1 or binary.shape[0] != matrix.shape[0] - 1:
            raise ValueError("initial_binary must match the QUBO variable size")
        if not np.all((binary == 0) | (binary == 1)):
            raise ValueError("initial_binary must contain only 0/1 values")

    resolved_kwargs = {"size_limit": 1}
    resolved_kwargs.update(optimizer_kwargs)
    optimizer = kw.classical.SimulatedAnnealingOptimizer(**resolved_kwargs)

    # Seeding is process-wide. Save and restore the caller's RNG state so a
    # reproducible SA run does not silently reset every later np.random user.
    rng_state = np.random.get_state()
    try:
        np.random.seed(int(random_state))
        result = optimizer.solve(_to_kaiwu_ising_matrix(matrix))
    finally:
        np.random.set_state(rng_state)

    if result is None:
        raise RuntimeError("SimulatedAnnealingOptimizer did not return a solution.")
    return np.asarray(result, dtype=int)


def _solve_ising_split_sa(
    ising_matrix: np.ndarray,
    target_precision: int = DEFAULT_CIM_TARGET_PRECISION,
    max_bits: int | None = DEFAULT_CIM_MAX_BITS,
    max_precision: int = DEFAULT_CIM_MAX_PRECISION,
    precision_step: int = DEFAULT_CIM_PRECISION_STEP,
    vote: bool = True,
    random_state: int = 0,
    **optimizer_kwargs: object,
) -> np.ndarray:
    """Split an Ising problem and solve it with Kaiwu simulated annealing.

    Args:
        ising_matrix: Square Ising objective with one auxiliary spin.
        target_precision: Target precision after variable splitting.
        max_bits: Maximum number of variables after splitting.
        max_precision: Maximum source precision to try.
        precision_step: Step size for the coarse precision search.
        vote: Whether to use voting when restoring split variables.
        random_state: Seed applied to NumPy before invoking the solver.
        **optimizer_kwargs: Keyword arguments for the Kaiwu optimizer.

    Returns:
        The lowest-energy restored spin solution as a single-row array.

    Raises:
        ValueError: If the Ising objective contains non-finite values or the
            precision settings are invalid.
        RuntimeError: If no feasible split or solver solution is found.
    """
    if not np.all(np.isfinite(ising_matrix)):
        raise ValueError("ising_matrix must contain only finite values")

    explorer = PrecisionSplitExplorer(
        target_precision=target_precision,
        max_bits=max_bits,
        max_precision=max_precision,
        precision_step=precision_step,
    )
    plan = explorer.search(_to_kaiwu_ising_matrix(ising_matrix))
    submit_matrix = np.asarray(np.round(plan.split_matrix), dtype=int)

    resolved_kwargs = {"size_limit": 1}
    resolved_kwargs.update(optimizer_kwargs)
    resolved_kwargs.pop("max_iter", None)
    optimizer = kw.classical.SimulatedAnnealingOptimizer(**resolved_kwargs)

    np.random.seed(int(random_state))
    result = optimizer.solve(submit_matrix)
    if result is None:
        raise RuntimeError("SimulatedAnnealingOptimizer did not return a solution.")
    solutions = np.asarray(result, dtype=int)
    solutions = solutions.reshape(1, -1) if solutions.ndim == 1 else solutions
    if solutions.shape[0] == 0:
        raise RuntimeError("SimulatedAnnealingOptimizer returned no solutions.")

    restored = [
        np.asarray(explorer.restore_solution(row, vote=vote), dtype=int)
        for row in solutions
    ]
    best = min(restored, key=lambda spins: float(spins @ ising_matrix @ spins))
    return best.reshape(1, -1)


def _solve_ising_kaiwu_cim(
    ising_matrix: np.ndarray,
    target_precision: int = DEFAULT_CIM_TARGET_PRECISION,
    max_bits: int | None = DEFAULT_CIM_MAX_BITS,
    max_precision: int = DEFAULT_CIM_MAX_PRECISION,
    precision_step: int = DEFAULT_CIM_PRECISION_STEP,
    sample_number: int = DEFAULT_CIM_SAMPLE_NUMBER,
    save_dir: str | Path | None = None,
    cleanup_records: bool = True,
    project_no: str | None = None,
    task_mode: Any = DEFAULT_CIM_TASK_MODE,
    interval: int | None = None,
) -> np.ndarray:
    """Split Ising precision and solve a positive objective with Kaiwu CIMOptimizer.

    Convert to the SDK's symmetric negative-Hamiltonian convention before
    precision adaptation and splitting, preserving the split penalty direction.

    Args:
        ising_matrix: Ising matrix to submit after precision splitting.
        target_precision: Target precision for the split Ising matrix.
        max_bits: Maximum allowed split variable count.
        max_precision: Maximum source precision to test.
        precision_step: Coarse-search precision step.
        sample_number: Requested solution count for Kaiwu CIM.
        save_dir: Optional checkpoint base directory. Each invocation creates a
            unique child directory for its records. When omitted, uses the
            existing SDK checkpoint directory or a temporary default base.
        cleanup_records: Whether to remove the current job directory after a
            successful solve, restoration and spin validation. Failed-job
            records are retained for inspection, including when this option
            is True.
        project_no: Optional Kaiwu project number.
        task_mode: Kaiwu CIM task mode.
        interval: Optional Kaiwu polling interval.

    Returns:
        Restored spin solutions over the original variables.

    Raises:
        ImportError: If the optional Kaiwu package is unavailable.
        RuntimeError: If Kaiwu CIM does not return a valid spin solution.
    """


    explorer = PrecisionSplitExplorer(
        target_precision=target_precision,
        max_bits=max_bits,
        max_precision=max_precision,
        precision_step=precision_step,
    )
    plan = explorer.search(_to_kaiwu_ising_matrix(ising_matrix))

    submit_matrix = np.asarray(np.round(plan.split_matrix), dtype=int)
    task_hash = hashlib.md5(
        np.ascontiguousarray(submit_matrix).tobytes()
    ).hexdigest()
    task_name = f"feature_selection_qubo_cim_{task_hash[:16]}_{time_ns()}"
    cim_kwargs = {
        "task_name": task_name,
        "wait": True,
        "project_no": None if project_no is None else str(project_no),
        "sample_number": int(sample_number),
    }
    if task_mode is not None:
        cim_kwargs["task_mode"] = normalize_task_mode(task_mode)
    if interval is not None:
        cim_kwargs["interval"] = int(interval)

    # The SDK looks up its process-wide setting while the optimizer runs.
    with _CIM_CHECKPOINT_LOCK:
        checkpoint_manager = kw.common.CheckpointManager
        previous_save_dir = checkpoint_manager.save_dir
        checkpoint_base = save_dir if save_dir is not None else previous_save_dir
        resolved_save_dir = Path(
            checkpoint_base
            if checkpoint_base is not None
            else Path(tempfile.gettempdir()) / "feature_selection_kaiwu_cim"
        ).resolve()
        resolved_save_dir.mkdir(parents=True, exist_ok=True)
        job_save_dir = Path(
            tempfile.mkdtemp(prefix="feature_selection_cim_", dir=resolved_save_dir)
        )
        try:
            checkpoint_manager.save_dir = str(job_save_dir)
            optimizer = kw.cim.CIMOptimizer(**cim_kwargs)
            result = optimizer.solve(submit_matrix)
        finally:
            checkpoint_manager.save_dir = previous_save_dir

    if result is None:
        raise RuntimeError("CIMOptimizer did not return a solution.")
    result = np.asarray(result)
    result = result.reshape(1, -1) if result.ndim == 1 else result
    if result.shape[0] == 0:
        raise RuntimeError("CIMOptimizer returned no solutions.")
    restored = np.asarray(explorer.restore_solution(result[0])).reshape(1, -1)
    _binary_from_solver_solution(restored, ising_matrix.shape[0] - 1)
    if cleanup_records:
        shutil.rmtree(job_save_dir, ignore_errors=True)
    return restored


def _binary_from_solver_solution(
    spin_solutions: np.ndarray,
    num_variables: int,
) -> np.ndarray:
    """Convert the first auxiliary-spin solver solution to a binary QUBO state."""
    spin_array = np.asarray(spin_solutions, dtype=float)
    if spin_array.ndim == 2:
        if spin_array.shape[0] == 0:
            raise RuntimeError("solver must return at least one spin solution")
        spin_solution = spin_array[0]
    elif spin_array.ndim == 1:
        spin_solution = spin_array
    else:
        raise RuntimeError("solver must return a one- or two-dimensional array")

    if spin_solution.shape != (num_variables + 1,):
        raise RuntimeError("spin solution must contain one auxiliary spin")
    if not np.all((spin_solution == -1) | (spin_solution == 1)):
        raise RuntimeError("spin solution must contain only -1/1 values")

    binary = np.rint((spin_solution[:-1] * spin_solution[-1] + 1.0) / 2.0)
    return binary.astype(int)


def solve_qubo(
    quadratic_matrix: np.ndarray,
    linear_vector: np.ndarray,
    initial_state: np.ndarray,
    solver: str = "local_search",
    **solver_kwargs: object,
) -> np.ndarray:
    """Solve one QUBO problem with a built-in optimization backend.

    Args:
        quadratic_matrix: QUBO quadratic term.
        linear_vector: QUBO linear term.
        initial_state: Binary state used as the starting point for local search.
        solver: Built-in solver name. Supported values are listed in
            ``AVAILABLE_SOLVERS``.
        **solver_kwargs: Solver-specific keyword arguments.

    Returns:
        Binary state returned by the selected optimization backend.

    Raises:
        ValueError: If inputs or the solver name are invalid.
        ImportError: If ``solver="kaiwu_cim"`` is requested without Kaiwu.
        RuntimeError: If solver execution fails or returns an invalid solution.
    """
    initial_state = np.asarray(initial_state, dtype=int)
    solver_name = str(solver)

    try:
        ising_matrix = QuadraticLinearSolver().solve(
            quadratic_matrix,
            linear_vector,
        )
        if initial_state.shape != (ising_matrix.shape[0] - 1,):
            raise ValueError("initial_state must match the QUBO variable size")
        if not np.all((initial_state == 0) | (initial_state == 1)):
            raise ValueError("initial_state must contain only binary 0/1 values")

        if solver_name == "local_search":
            spin_solutions = _solve_ising_local_search(
                ising_matrix,
                initial_binary=initial_state,
                max_iter=int(solver_kwargs.get("max_iter", 2000)),
            )
        elif solver_name == "sa":
            sa_kwargs = dict(solver_kwargs)
            max_iter = int(sa_kwargs.pop("max_iter", 2000))
            random_state = int(sa_kwargs.pop("random_state", 0))
            spin_solutions = _solve_ising_sa(
                ising_matrix,
                initial_binary=initial_state,
                max_iter=max_iter,
                random_state=random_state,
                **sa_kwargs,
            )
        elif solver_name == "split_sa":
            split_kwargs = dict(solver_kwargs)
            max_bits = split_kwargs.pop("max_bits", DEFAULT_CIM_MAX_BITS)
            spin_solutions = _solve_ising_split_sa(
                ising_matrix,
                target_precision=int(
                    split_kwargs.pop("target_precision", DEFAULT_CIM_TARGET_PRECISION)
                ),
                max_bits=None if max_bits is None else int(max_bits),
                max_precision=int(
                    split_kwargs.pop("max_precision", DEFAULT_CIM_MAX_PRECISION)
                ),
                precision_step=int(
                    split_kwargs.pop("precision_step", DEFAULT_CIM_PRECISION_STEP)
                ),
                vote=bool(split_kwargs.pop("vote", True)),
                random_state=int(split_kwargs.pop("random_state", 0)),
                **split_kwargs,
            )
        elif solver_name == "kaiwu_cim":
            max_bits = solver_kwargs.get("max_bits", DEFAULT_CIM_MAX_BITS)
            spin_solutions = _solve_ising_kaiwu_cim(
                ising_matrix,
                target_precision=int(
                    solver_kwargs.get(
                        "target_precision",
                        DEFAULT_CIM_TARGET_PRECISION,
                    )
                ),
                max_bits=None if max_bits is None else int(max_bits),
                max_precision=int(
                    solver_kwargs.get("max_precision", DEFAULT_CIM_MAX_PRECISION)
                ),
                precision_step=int(
                    solver_kwargs.get("precision_step", DEFAULT_CIM_PRECISION_STEP)
                ),
                sample_number=int(
                    solver_kwargs.get("sample_number", DEFAULT_CIM_SAMPLE_NUMBER)
                ),
                save_dir=cast(str | Path | None, solver_kwargs.get("save_dir", None)),
                cleanup_records=bool(solver_kwargs.get("cleanup_records", True)),
                project_no=cast(str | None, solver_kwargs.get("project_no", None)),
                task_mode=solver_kwargs.get("task_mode", DEFAULT_CIM_TASK_MODE),
                interval=cast(int | None, solver_kwargs.get("interval", None)),
            )
        else:
            choices = ", ".join(AVAILABLE_SOLVERS)
            raise ValueError(
                f"Unsupported solver {solver_name!r}. Available solvers: {choices}"
            )
    except (ImportError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"AIFS solver '{solver_name}' failed. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc

    return _binary_from_solver_solution(
        spin_solutions,
        initial_state.shape[0],
    )
