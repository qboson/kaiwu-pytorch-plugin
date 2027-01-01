# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Algorithm constants and deployment settings for GPU scheduling."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .util.types import MAX_SOLVER_CANDIDATES, is_exact_int


VALID_MODES = ("kaiwu_sa", "kaiwu_cim")
# Older replay plans include these fixed values. Accept them only when reading JSON.
_RETIRED_DEFAULTS = {"catalog": {"max_waiting_spot": 100000}, "solver": {"cim_precision_step": 4}}


def _check_positive_integers(config: Any, *names: str) -> None:
    """Require each named configuration field to be a strictly positive integer."""
    for name in names:
        value = getattr(config, name)
        if not is_exact_int(value) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def _check_nonnegative_finite(name: str, value: float) -> None:
    """Allow zero but reject booleans, nonnumeric values, negatives and nonfinite numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be nonnegative and finite")


@dataclass(frozen=True)
class BudgetConfig:
    """Wall-clock stage budgets in milliseconds."""

    total_ms: float = field(init=False, default=800.0)
    reference_ms: float = field(init=False, default=100.0)
    prepare_ms: float = field(init=False, default=100.0)
    encode_ms: float = field(init=False, default=100.0)
    solve_ms: float = field(init=False, default=400.0)
    select_ms: float = field(init=False, default=50.0)
    commit_ms: float = field(init=False, default=50.0)


@dataclass(frozen=True)
class ObjectiveConfig:
    """Public-state objective parameters shared across encoding and selection."""

    delta: float = field(init=False, default=1.0)
    wait_gain: float = field(init=False, default=1.0)
    wait_horizon_s: float = field(init=False, default=3600.0)
    gpu_reward: float = field(init=False, default=0.05)
    segment_weight: float = field(init=False, default=-0.5)
    segment_max_extra: int = field(init=False, default=8)
    redo_gpu_weight: float = field(init=False, default=0.125)
    eviction_penalty: float = field(init=False, default=30.0)
    spot_clean_node_penalty: float = field(init=False, default=0.0625)
    hp_wait_delta: float = field(init=False, default=2.0)
    hp_fifo_delta: float = field(init=False, default=0.125)
    hp_fifo_max_ranks: int = field(init=False, default=16)
    hp_whole_node_penalty: float = field(init=False, default=2000.0)
    hp_whole_node_ramp_start: int = field(init=False, default=32)
    hp_whole_node_ramp_full: int = field(init=False, default=24)


@dataclass(frozen=True)
class CatalogConfig:
    """Local candidate catalog size limits."""

    top_k: int = field(init=False, default=10)
    max_binary_variables: int = 512

    def __post_init__(self) -> None:
        """Validate the deployment-specific model capacity."""
        _check_positive_integers(self, "max_binary_variables")


@dataclass(frozen=True)
class SolverConfig:
    """SA sampling, candidate selection and CIM precision settings.

    size_limit controls the SDK sample pool per chain. max_candidates bounds
    the ranked results passed to selection. Offline fixed work runs all chains
    at the computed depth and polishes every eligible sample without a timer.
    """

    restarts: int = field(init=False, default=3)
    size_limit: int = field(init=False, default=20)
    max_candidates: int = field(init=False, default=MAX_SOLVER_CANDIDATES)
    temperature_ratio: float = field(init=False, default=0.01)
    min_temperature: float = field(init=False, default=0.25)
    cim_target_precision: int = 8
    cim_max_bits: int = 550
    cim_max_precision: int = 32
    cim_sample_number: int = 1
    cim_task_mode: str = "quota"
    cim_project_no: str | None = None
    cim_save_dir: str | None = None
    cim_cleanup_records: bool = True
    cim_interval: int | None = None
    offline_fixed_work: bool = False

    def __post_init__(self) -> None:
        """Validate backend limits and annealing controls."""
        if not isinstance(self.offline_fixed_work, bool):
            raise ValueError("offline_fixed_work must be boolean")
        _check_positive_integers(
            self, "cim_max_bits", "cim_sample_number",
        )
        if not is_exact_int(self.cim_target_precision) or (
            self.cim_target_precision < 2
        ):
            raise ValueError("cim_target_precision must be >= 2")
        if not is_exact_int(self.cim_max_precision) or (
            self.cim_max_precision < self.cim_target_precision
        ):
            raise ValueError("cim_max_precision must be >= cim_target_precision")


@dataclass(frozen=True)
class _RetrySolverConfig(SolverConfig):
    """A single random restart is reserved for SDK empty-pool recovery."""

    restarts: int = field(init=False, default=1)


@dataclass(frozen=True)
class GuardrailConfig:
    """Spatial/temporal guardrails and post-solve refiners for stateful scheduling.

    The defaults target pools with multiple 8-GPU nodes.
    Use ``GuardrailConfig.disabled()`` for tiny or stateless test clusters.
    """

    enabled: bool = True
    headroom_base_gpus: float = 64.0
    clean_node_reserve: int = 16
    whole_spot_min_no_hp_nodes: int = 8
    aged_whole_spot_min_wait_s: float = field(init=False, default=3600.0)
    small_spot_max_empty_ratio: float = field(init=False, default=0.15)
    # A verified move of a small Spot job to an HP node may use capacity
    # outside the fragments allowed at initial admission.
    relax_fragment_limit_on_move: bool = False

    def __post_init__(self) -> None:
        """Validate thresholds and require guardrails for relocation outside fragments."""
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be boolean")
        if not isinstance(self.relax_fragment_limit_on_move, bool):
            raise ValueError("relax_fragment_limit_on_move must be a boolean")
        if self.relax_fragment_limit_on_move and not self.enabled:
            raise ValueError("relax_fragment_limit_on_move requires enabled guardrails")
        _check_nonnegative_finite("headroom_base_gpus", self.headroom_base_gpus)
        for name, val in (
            ("clean_node_reserve", self.clean_node_reserve),
            ("whole_spot_min_no_hp_nodes", self.whole_spot_min_no_hp_nodes),
        ):
            if not is_exact_int(val) or val < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

    @classmethod
    def disabled(cls) -> GuardrailConfig:
        """Return a stateless configuration with all guardrails turned off."""
        return cls(
            enabled=False,
            clean_node_reserve=0,
            whole_spot_min_no_hp_nodes=0,
        )


@dataclass(frozen=True)
class SchedulerConfig:
    """Scheduling clock and budget policy.

    By default only the solver gets a stage deadline. Set offline_solve_only_timing
    to False for per-stage limits. For deterministic work per offline SA round,
    enable solver.offline_fixed_work and leave the round deadline unset.
    """

    mode: str = "kaiwu_sa"
    seed: int = 7
    ticks_per_second: int = 1
    offline_solve_only_timing: bool = True
    budgets: BudgetConfig = field(default_factory=BudgetConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)

    def __post_init__(self) -> None:
        """Validate the scheduling mode, clock and solver budget policy."""
        if not isinstance(self.offline_solve_only_timing, bool):
            raise ValueError("offline_solve_only_timing must be boolean")
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"Unknown mode {self.mode!r}; expected one of {VALID_MODES}"
            )
        if self.solver.offline_fixed_work and (
            self.mode != "kaiwu_sa" or not self.offline_solve_only_timing
        ):
            raise ValueError("offline_fixed_work requires offline Kaiwu SA")
        if not is_exact_int(self.seed):
            raise ValueError("seed must be an integer")
        if not is_exact_int(self.ticks_per_second) or self.ticks_per_second <= 0:
            raise ValueError("ticks_per_second must be a positive integer")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SchedulerConfig:
        """Construct a ``SchedulerConfig`` from a nested dictionary."""
        raw = dict(data)
        for name, section in (
            ("budgets", BudgetConfig), ("objective", ObjectiveConfig), ("catalog", CatalogConfig),
            ("solver", SolverConfig), ("guardrails", GuardrailConfig),
        ):
            if isinstance(raw.get(name), dict):
                values = dict(raw[name])
                for key, default in _RETIRED_DEFAULTS.get(name, {}).items():
                    if values.pop(key, default) != default:
                        raise ValueError(f"{name}.{key} is retired and only accepts {default}")
                for item in fields(section):
                    if not item.init and item.name in values:
                        if values.pop(item.name) != item.default:
                            raise ValueError(f"{name}.{item.name} is fixed at {item.default}")
                raw[name] = section(**values)
        return cls(**raw)

    @classmethod
    def from_json(cls, path: str | Path) -> SchedulerConfig:
        """Load a ``SchedulerConfig`` from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("Configuration JSON root must be an object")
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)
