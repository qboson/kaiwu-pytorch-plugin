# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Solve encoded models, validate samples and recover from empty SDK pools."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np

from .config import VALID_MODES, SolverConfig
from .modeling import constraints_satisfied
from .util.backends import KaiwuCIMOptimizer, KaiwuSAOptimizer, PreparedIsing, SamplingRun
from .util.types import (
    Budget,
    ModelError,
    RoundContext,
    SolverInput,
    SolverPort,
    SolverResult,
    derive_seed,
)


def validate_bits(bits: Any, size: int) -> list[int]:
    """Validate that ``bits`` is a 1D binary 0/1 vector of length ``size``."""
    values = np.asarray(bits)
    if values.ndim != 1 or len(values) != size:
        raise ModelError("INVALID_BITS: incorrect vector dimension")
    if not np.issubdtype(values.dtype, np.number) and values.dtype != np.bool_:
        raise ModelError("INVALID_BITS: non-numeric vector")
    if not np.all(np.isfinite(values)) or not np.all(
        (values == 0) | (values == 1)
    ):
        raise ModelError("INVALID_BITS: values must be exactly 0 or 1")
    return values.astype(int).tolist()


def is_feasible(model: Any, bits: Any) -> bool:
    """Return True if ``bits`` is binary and satisfies all encoded constraints."""
    try:
        checked = validate_bits(bits, model.layout.total_vars)
        return constraints_satisfied(model, checked)
    except (ValueError, ModelError):
        return False


def decode_spins(spins: Any, num_vars: int) -> list[int]:
    """Decode Kaiwu ``(n + 1)`` Ising spins with auxiliary reference spin."""
    spin_arr = np.asarray(spins)
    if spin_arr.shape != (num_vars + 1,) or not np.all(
        np.isin(spin_arr, (-1, 1))
    ):
        raise ValueError("Invalid Kaiwu Ising sample")
    return ((spin_arr[:-1] * spin_arr[-1] + 1) // 2).astype(int).tolist()


def qubo_to_ising_numpy(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Vectorized QUBO-to-Ising conversion matching Kaiwu maximization convention.

    Kaiwu maximizes ``s^T J s`` so QUBO energy equals ``-s^T J s + bias``.
    """
    symmetric = 0.5 * matrix + 0.5 * matrix.T
    size = len(symmetric)
    ising = np.zeros((size + 1, size + 1), dtype=symmetric.dtype)
    ising[:size, :size] = -0.25 * symmetric
    np.fill_diagonal(ising, 0.0)
    field_vec = -0.25 * symmetric.sum(axis=1)
    ising[size, :size] = field_vec
    ising[:size, size] = field_vec
    bias = float(0.25 * (np.trace(symmetric) + symmetric.sum()))
    return ising, bias


def build_dense_qubo(model: SolverInput) -> np.ndarray:
    """Materialize sparse upper-triangular ``model.qubo_matrix`` as a dense array."""
    size = model.layout.total_vars
    matrix = np.zeros((size, size), dtype=float)
    for (row_idx, col_idx), weight in model.qubo_matrix.items():
        matrix[row_idx, col_idx] += weight
    return matrix


def matrix_descent(
    candidate: list[int],
    diagonal: np.ndarray,
    interactions: np.ndarray,
    budget: Budget | None = None,
) -> list[int]:
    """Run bounded steepest single-bit descent on the QUBO energy matrix."""
    bits = np.array(candidate, dtype=int)
    local_field = diagonal + interactions @ bits
    for _ in range(len(bits)):
        if budget is not None and budget.remaining_ms() <= 0:
            break
        # Flipping bit i changes it by 1 - 2*x_i. The local field includes
        # its diagonal term and all interactions with currently selected bits.
        deltas = (1 - 2 * bits) * local_field
        idx = int(np.argmin(deltas))
        if deltas[idx] >= -1e-10:
            break
        step = 1 - 2 * bits[idx]
        bits[idx] += step
        local_field += step * interactions[:, idx]
    return bits.tolist()


def resolve_mode(name: str) -> str:
    """Normalize a public solver name before choosing the optimizer and retry policy."""
    mode = {"sa": "kaiwu_sa", "cim": "kaiwu_cim"}.get(name, name)
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown solver {name!r}. Expected sa, cim, kaiwu_sa or kaiwu_cim")
    return mode


class IsingSolver:  # pylint: disable=too-few-public-methods
    """Common QUBO-to-Ising solving pipeline for SA and CIM backends."""

    def __init__(
        self,
        backend: str = "sa",
        config: SolverConfig | None = None,
        *,
        warm_start: bool = True,
    ) -> None:
        """Choose the optimizer and configure the Ising solver."""
        self.config = config or SolverConfig()
        self.optimizer: KaiwuSAOptimizer | KaiwuCIMOptimizer
        if resolve_mode(backend) == "kaiwu_sa":
            self.optimizer = KaiwuSAOptimizer(self.config, warm_start=warm_start)
        else:
            if self.config.offline_fixed_work:
                raise ValueError("Fixed-work mode is only available for SA")
            self.optimizer = KaiwuCIMOptimizer(self.config)
        self.backend_name = self.optimizer.backend_name

    @staticmethod
    def _prepare_ising(
        model: SolverInput, reference: list[int], started_ns: int
    ) -> PreparedIsing:
        """Convert the dense QUBO and reference bits to the Ising representation."""
        matrix = build_dense_qubo(model)
        matrix_ready = time.perf_counter_ns()
        ising, bias = qubo_to_ising_numpy(matrix)
        ising_ready = time.perf_counter_ns()
        bits = np.asarray(reference)
        diagonal = np.diag(matrix)
        interactions = matrix + matrix.T - 2.0 * np.diag(diagonal)
        return PreparedIsing(
            ising=ising,
            bias=float(bias),
            diagonal=diagonal,
            interactions=interactions,
            spins=np.append(2 * bits - 1, 1),
            scale=max(float(model.objective_weight_scale), 1.0),
            matrix_ms=(matrix_ready - started_ns) / 1e6,
            ising_ms=(ising_ready - matrix_ready) / 1e6,
        )

    def solve(self, model: SolverInput, context: RoundContext) -> SolverResult:
        """Rank feasible samples alongside the verified reference, even after a timeout."""
        budget, seed = context.budget, context.seed
        fixed = self.config.offline_fixed_work
        if fixed and budget.deadline_ns is not None:
            raise ValueError("Fixed-work SA cannot use a solver deadline")
        started = time.perf_counter_ns()
        reference = list(model.reference_bits)
        if not is_feasible(model, reference):
            raise ValueError(f"{self.backend_name} requires a feasible reference witness")
        num_vars = model.layout.total_vars
        if num_vars == 0:
            return self._solve_zero_var(model, reference, budget, seed, started)
        prep = self._prepare_ising(model, reference, started)
        ordered, run = self._rank_samples(model, reference, prep, context)
        status = run.status(budget)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        diagnostics = run.diagnostics
        diagnostics.update(
            ising_converter="numpy",
            matrix_prepare_ms=prep.matrix_ms,
            ising_conversion_ms=prep.ising_ms,
            best_energy=ordered[0][0],
            ising_bias=prep.bias,
            ising_variables=num_vars + 1,
            polished_candidates=tuple(tuple(bits) for _, bits, polished in ordered if polished),
        )
        return SolverResult(
            status=status,
            backend=self.backend_name,
            samples=tuple(tuple(bits) for _, bits, _ in ordered),
            elapsed_ms=elapsed_ms,
            seed=seed,
            diagnostics=diagnostics,
        )

    def _solve_zero_var(
        self,
        model: SolverInput,
        reference: list[int],
        budget: Budget,
        seed: int,
        started_ns: int,
    ) -> SolverResult:
        """Handle an empty variable layout without calling the optimizer."""
        if model.qubo_matrix:
            raise ValueError("Zero-variable model contains matrix coefficients")
        status = "timeout" if budget.remaining_ms() <= 0 else "ok"
        diagnostics = {
            "sdk_calls": 0,
            "zero_variable": True,
            "best_energy": model.energy(reference),
            "ising_variables": 0,
        }
        if hasattr(self.optimizer, "version"):
            diagnostics["sdk_version"] = self.optimizer.version
        return SolverResult(
            status=status,
            backend=self.backend_name,
            samples=(tuple(reference),),
            elapsed_ms=(time.perf_counter_ns() - started_ns) / 1e6,
            seed=seed,
            diagnostics=diagnostics,
        )

    def _rank_samples(
        self,
        model: SolverInput,
        reference: list[int],
        prep: PreparedIsing,
        context: RoundContext,
    ) -> tuple[list[tuple[float, list[int], bool]], SamplingRun]:
        """Keep the first feasible representative per logical choice, then rank by energy.

        Raw and polished samples share constraint checks. Even infeasible raw samples
        get a chance to improve. Repeated raw rows count as separate rejections but
        only enter descent once.
        """
        budget = context.budget
        indices = tuple(model.layout.task_pattern_vars.values())
        samples = {
            tuple(reference[i] for i in indices): (model.energy(reference), reference, False)
        }
        feasible = {tuple(reference): True}
        inputs: dict[tuple[int, ...], list[int]] = {}
        rejected = 0

        def consider(bits: list[int], *, polished: bool, discard_late: bool) -> None:
            """Check decoded binary rows, keeping first-seen order for descent and ties."""
            nonlocal rejected
            key = tuple(bits)
            if not polished:
                inputs[key] = bits
            if key not in feasible:
                feasible[key] = constraints_satisfied(model, bits)
            if not feasible[key]:
                if not polished:
                    rejected += 1
                return
            if discard_late and budget.remaining_ms() <= 0:
                return
            logical = tuple(bits[i] for i in indices)
            if logical not in samples:
                samples[logical] = (model.energy(bits), bits, polished)

        def consume(rows: np.ndarray, discard_late: bool) -> None:
            """Decode nonempty SDK batches before the optimizer starts its next chain."""
            for row in np.atleast_2d(rows):
                bits = decode_spins(row, model.layout.total_vars)
                consider(bits, polished=False, discard_late=discard_late)

        run = SamplingRun(consume)
        self.optimizer.sample(prep, context, run)
        run.diagnostics["invalid_samples"] = rejected
        fixed = self.config.offline_fixed_work
        started = time.perf_counter_ns() if fixed else 0
        tested = 0
        if inputs and not run.failed:
            limit = None if fixed else budget.child(5.0, 4.0)
            for candidate in inputs.values():
                if limit is not None and limit.remaining_ms() <= 0:
                    break
                polished = matrix_descent(candidate, prep.diagonal, prep.interactions, limit)
                tested += 1
                consider(polished, polished=True, discard_late=True)
        if fixed:
            run.diagnostics.update(
                offline_fixed_work=True, polish_inputs=len(inputs), polish_tested=tested,
                polish_ms=(time.perf_counter_ns() - started) / 1e6,
            )
        return sorted(samples.values())[: self.config.max_candidates], run


def solve_with_recovery(
    solver_input: SolverInput, solve_ctx: RoundContext,
    solver: SolverPort, retry_solver: SolverPort | None,
) -> SolverResult:
    """Recover from an empty SDK sample pool without discarding the initial witness.

    Pass through all other solver results. Retry with a derived seed only when a
    retry solver is configured and the remaining budget exceeds the first solve's
    elapsed time.

    A successful retry with samples replaces the first result and includes both
    solve times. Otherwise return the original result with status ok so selection
    can use the initial feasible witness. Record the recovery path and any retry
    diagnostics.
    """
    solve_ctx.check()
    solved = solver.solve(solver_input, solve_ctx)
    if solved.status != "empty" or not solved.diagnostics.get("sdk_empty_pool"):
        return solved
    restarted: SolverResult | None = None
    if retry_solver is not None and solve_ctx.budget.remaining_ms() > solved.elapsed_ms:
        retry_ctx = replace(
            solve_ctx, seed=derive_seed(solve_ctx.seed, "kaiwu-empty-retry")
        )
        try:
            retry_ctx.check()
            restarted = retry_solver.solve(solver_input, retry_ctx)
        except TimeoutError:
            pass
    diag = dict(solved.diagnostics)
    diag["empty_pool_recovery"] = "verified_witness"
    if restarted is not None:
        diag["sdk_calls"] = diag.get("sdk_calls", 0) + restarted.diagnostics.get(
            "sdk_calls", 0
        )
        diag["empty_pool_retry"] = {
            "seed": restarted.seed,
            "status": restarted.status,
            "details": restarted.diagnostics,
        }
        if restarted.status == "ok" and restarted.samples:
            diag["empty_pool_recovery"] = "random_restart"
            return replace(
                restarted,
                elapsed_ms=solved.elapsed_ms + restarted.elapsed_ms,
                diagnostics=diag,
            )
    return replace(solved, status="ok", diagnostics=diag)
