# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Kaiwu simulated annealing and CIM hardware optimizers."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import shutil
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from ..config import SolverConfig
from .types import Budget, RoundContext


@dataclass
class PreparedIsing:
    """Dense Ising matrix, bias, and reference spins prepared from a QUBO model."""

    ising: np.ndarray
    bias: float
    diagonal: np.ndarray
    interactions: np.ndarray
    spins: np.ndarray
    scale: float
    matrix_ms: float
    ising_ms: float


@dataclass
class SamplingRun:
    """Track one solve and forward each batch before the next SDK call."""

    consume: Callable[[np.ndarray, bool], None]
    completed: int = 0
    empty: bool = False
    failed: bool = False
    diagnostics: dict[str, Any] = field(default_factory=lambda: {"sdk_calls": 0, "sdk_error": None})

    def accept(self, rows: np.ndarray, *, discard_late: bool) -> None:
        """Count only nonempty batches that were successfully decoded."""
        if np.asarray(rows).size == 0:
            self.empty = True
            return
        self.consume(rows, discard_late)
        self.completed += 1

    def fail(self, exc: Exception) -> None:
        """Preserve the SDK message and stop sampling after an unexpected failure."""
        self.diagnostics["sdk_error"] = str(exc)
        self.failed = True

    def status(self, budget: Budget) -> str:
        """Prefer a backend failure over a timeout, then check for an empty run."""
        timed_out = budget.remaining_ms() <= 0
        if self.failed:
            return "unavailable"
        if timed_out:
            return "timeout"
        return "empty" if self.empty and not self.completed else "ok"


_CHAIN_VALIDATION_RESERVE_MS = 25.0


def is_sdk_empty_pool_error(exc: Exception) -> bool:
    """Detect the known Kaiwu 1.3.1 empty solution-pool ValueError."""
    frames = traceback.extract_tb(exc.__traceback__)
    return (
        isinstance(exc, ValueError)
        and str(exc).startswith("shapes (0,) and ")
        and any(
            "_heap_unique_solution_pool.py" in frame.filename
            and frame.name.endswith("get_solutions")
            for frame in frames
        )
        and any(
            "_util.py" in frame.filename and frame.name.endswith("hamiltonian")
            for frame in frames
        )
    )


def _load_sdk(adapter: str) -> Any:
    """Report a missing SDK only when the requested backend needs it."""
    try:
        return importlib.import_module("kaiwu")
    except ImportError as exc:
        raise RuntimeError(
            f"{adapter} requires the 'kaiwu' package. Install a supported Kaiwu SDK version."
        ) from exc


class KaiwuSAOptimizer:  # pylint: disable=too-few-public-methods
    """Matrix simulated annealing backend powered by Kaiwu SDK."""

    backend_name = "kaiwu_sa"

    def __init__(
        self,
        config: SolverConfig,
        *,
        warm_start: bool,
    ) -> None:
        """Load the Kaiwu SDK and configure the simulated annealing optimizer."""
        self.sdk = _load_sdk("kaiwu_sa")
        self.version = importlib.metadata.version("kaiwu")
        self.config = config
        self.warm_start = warm_start

    def _chain_depth(
        self, base_depth: int, budget: Budget,
        times: list[float], depths: list[int], overhead: float,
    ) -> int | None:
        """Estimate safe depth from measured chain costs, or stop before the deadline."""
        if self.config.offline_fixed_work:
            return base_depth
        remaining = budget.remaining_ms()
        if remaining <= _CHAIN_VALIDATION_RESERVE_MS:
            return None
        if not times:
            return base_depth
        remaining -= max(_CHAIN_VALIDATION_RESERVE_MS, overhead)
        native = remaining / (self.config.restarts - len(times)) - overhead
        if native <= 4.0:
            return None
        if native >= max(times):
            return base_depth
        cost = max(ms / depth for ms, depth in zip(times, depths))
        return min(base_depth, int(0.8 * native / cost)) or None

    def sample(self, prep: PreparedIsing, context: RoundContext, run: SamplingRun) -> None:
        """Adapt each chain to the budget, including time spent validating earlier samples."""
        size = len(prep.ising) - 1
        levels = 60
        base_depth = round(min(120 * size, max(20 * size, 9000)) / levels)
        factors = (1.2, 0.3, 0.08)
        times: list[float] = []
        depths: list[int] = []
        schedules = []
        overhead = 0.0
        empty_pool = False
        for chain in range(self.config.restarts):
            depth = self._chain_depth(base_depth, context.budget, times, depths, overhead)
            if depth is None:
                break
            temp = factors[chain % len(factors)] * prep.scale
            ratio = min(self.config.temperature_ratio, self.config.min_temperature / temp)
            alpha = min(0.999999, ratio ** (1.0 / (levels - 1)))
            cutoff = temp * alpha ** (levels - 0.5)
            schedules.append((temp, alpha, cutoff))
            depths.append(depth)
            seed = (int(context.seed) + chain) % (2**32)
            started = time.perf_counter_ns()
            worker = self.sdk.classical.SimulatedAnnealingOptimizer(
                initial_temperature=temp, alpha=alpha, cutoff_temperature=cutoff,
                iterations_per_t=depth, size_limit=self.config.size_limit,
                process_num=1, rand_seed=seed, verbose=False,
            )
            try:
                rows = self._run_chain(worker, prep, seed, times)
                run.accept(rows, discard_late=self.config.restarts > 1)
            except (ValueError, RuntimeError) as exc:
                # Only the known SDK 1.3.1 empty pool permits another chain.
                run.empty = self.version == "1.3.1" and is_sdk_empty_pool_error(exc)
                if not run.empty:
                    run.fail(exc)
                    break
                empty_pool = True
                run.diagnostics["sdk_error"] = str(exc)
            finally:
                work_ms = (time.perf_counter_ns() - started) / 1e6
                overhead = max(overhead, work_ms - times[-1])
        run.diagnostics.update(
            sdk_version=self.version, sdk_calls=len(times), sdk_ms=sum(times, 0.0),
            restarts_completed=run.completed, requested_restarts=self.config.restarts,
            warm_start_mode="reference" if self.warm_start else "random",
            sdk_empty_pool=empty_pool, empty_return=run.empty,
            chain_iterations_per_t=tuple(depths), chain_schedules=tuple(schedules),
            chain_ms=tuple(times),
        )
        if self.config.offline_fixed_work:
            run.diagnostics["base_depth"] = base_depth

    def _run_chain(
        self, worker: Any, prep: PreparedIsing, seed: int, times: list[float]
    ) -> np.ndarray:
        """Time the SDK call separately and preserve warm starts on both SDK versions."""
        started = time.perf_counter_ns()
        try:
            initial = prep.spins.copy() if self.warm_start else None
            if self.version == "1.3.1" or "init_solution" in inspect.signature(
                worker.solve
            ).parameters:
                return worker.solve(prep.ising, init_solution=initial)
            return worker.single_process_solve(prep.ising, init_solution=initial, rand_seed=seed)
        finally:
            times.append((time.perf_counter_ns() - started) / 1e6)


_CIM_LOCK = Lock()
_MODE_MAP = {
    "quota": ("OPTIMIZATION", "quota"),
    "optimization": ("OPTIMIZATION", "quota"),
    "sample": ("SAMPLING", "sample"),
    "sampling": ("SAMPLING", "sample"),
}


def _resolve_task_mode(mode: str | None, cim_module: Any) -> Any:
    """Map task mode aliases onto SDK enum members or legacy string names."""
    if mode is None:
        return None
    entry = _MODE_MAP.get(mode.lower())
    if entry is None:
        raise ValueError(f"Unsupported Kaiwu task mode: {mode}")
    enum_name, legacy_name = entry
    enum_cls = getattr(cim_module, "TaskMode", None)
    return getattr(enum_cls, enum_name) if enum_cls is not None else legacy_name


class KaiwuCIMOptimizer:
    """Kaiwu CIM hardware adapter with SDK precision reduction and restoration."""

    backend_name = "kaiwu_cim"

    def __init__(self, config: SolverConfig) -> None:
        """Store the solver settings for CIM submissions."""
        self.config = config

    @property
    def sdk(self) -> Any:
        """Load the SDK only when the hardware backend is selected."""
        return _load_sdk("kaiwu_cim")

    def submit_cim(
        self,
        sdk: Any,
        ising_matrix: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Submit under the SDK-wide checkpoint lock and restore its directory."""
        if len(ising_matrix) > self.config.cim_max_bits:
            raise ValueError("Ising matrix exceeds CIM max_bits limit")
        base = self.config.cim_save_dir
        if base is not None:
            Path(base).mkdir(parents=True, exist_ok=True)
        with _CIM_LOCK:
            manager = sdk.common.CheckpointManager
            previous = manager.save_dir
            directory = tempfile.mkdtemp(prefix="kaiwu_gpu_cim_", dir=base)
            try:
                manager.save_dir = directory
                result = self._submit_adapted(sdk, ising_matrix)
            finally:
                manager.save_dir = previous
            if self.config.cim_cleanup_records and base is None:
                shutil.rmtree(directory, ignore_errors=True)
            return result

    def _submit_adapted(
        self, sdk: Any, ising_matrix: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Submit an Ising matrix to CIM and return restored samples and precision diagnostics.

        The SDK reducer expands the matrix before submission and restores the original
        spin layout afterwards. Check the hardware limit again after expansion.
        """
        def submit(matrix: np.ndarray) -> np.ndarray:
            """Submit one matrix under a unique task name and wait for the CIM result."""
            digest = hashlib.md5(np.ascontiguousarray(matrix).tobytes()).hexdigest()
            cim_kwargs: dict[str, Any] = {
                "task_name": f"gpu_scheduler_cim_{digest[:16]}_{time.time_ns()}",
                "wait": True,
                "project_no": self.config.cim_project_no,
                "task_mode": _resolve_task_mode(self.config.cim_task_mode, sdk.cim),
                "sample_number": self.config.cim_sample_number,
            }
            if self.config.cim_interval is not None:
                cim_kwargs["interval"] = self.config.cim_interval
            optimizer = sdk.cim.CIMOptimizer(**cim_kwargs)
            result = optimizer.solve(matrix)
            if result is None:
                raise RuntimeError("CIMOptimizer returned no solution")
            return np.asarray(result)

        max_bits = self.config.cim_max_bits

        # SDK 1.4 moved the optimizer protocol and the reducer.
        base = getattr(sdk.core, "OptimizerBase", None) or sdk.core.IsingSolver

        class SubmissionOptimizer(base):  # pylint: disable=too-few-public-methods
            """Receive the SDK-adapted matrix and record its submitted dimension."""

            def __init__(self) -> None:
                """Initialize the adapter before the split size is known."""
                super().__init__()
                self.split_size: int | None = None

            def solve(self, ising_matrix: np.ndarray | None = None, **_kwargs) -> np.ndarray:
                """Limit the actual expanded matrix before any hardware request."""
                if ising_matrix is None:
                    raise ValueError("CIM optimizer requires an Ising matrix")
                self.split_size = int(ising_matrix.shape[0])
                if self.split_size > max_bits:
                    raise ValueError("Adapted Ising matrix exceeds CIM max_bits limit")
                return submit(ising_matrix)

        component = SubmissionOptimizer()
        reducer_type = getattr(getattr(sdk, "preprocess", None), "PrecisionReducer", None)
        if reducer_type is None:
            reducer_type = sdk.cim.PrecisionReducer
        reducer = reducer_type(
            component,
            precision=self.config.cim_target_precision,
            target_bits=max_bits,
            only_feasible_solution=True,
            truncated_precision=self.config.cim_max_precision,
        )
        restored = reducer.solve(ising_matrix)
        if restored is None or component.split_size is None:
            raise RuntimeError("PrecisionReducer returned no solution")
        return np.asarray(restored), {
            "cim_source_precision": None,
            "cim_source_precision_limit": self.config.cim_max_precision,
            "cim_target_precision": self.config.cim_target_precision,
            "cim_split_bits": component.split_size,
            "cim_precision_adapter": "sdk",
        }

    def sample(self, prep: PreparedIsing, context: RoundContext, run: SamplingRun) -> None:
        """Submit one nonzero matrix and hand restored rows to the common decoder."""
        if context.budget.remaining_ms() <= 0:
            run.diagnostics["sdk_error"] = "budget exhausted before CIM submit"
            return
        if not np.any(prep.ising):
            run.diagnostics["zero_ising"] = True
            return
        sdk = self.sdk
        try:
            run.diagnostics["sdk_calls"] = 1
            rows, metadata = self.submit_cim(sdk, prep.ising)
            run.diagnostics.update(metadata)
            run.accept(rows, discard_late=False)
        except (ValueError, RuntimeError, ImportError, sdk.core.KaiwuError) as exc:
            run.fail(exc)
