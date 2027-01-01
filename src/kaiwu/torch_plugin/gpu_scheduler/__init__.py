# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Preemption-aware HP/Spot GPU cluster scheduler using local QUBO modeling."""

from __future__ import annotations

from .config import (
    BudgetConfig,
    CatalogConfig,
    GuardrailConfig,
    ObjectiveConfig,
    SchedulerConfig,
    SolverConfig,
)
from .scheduler import GPUScheduler, QUBOScheduler, build_snapshot, make_scheduler
from .solver import IsingSolver
from .util.types import (
    Budget,
    Decision,
    JobSpec,
    JobState,
    JobStatus,
    JobType,
    NodeSpec,
    NodeState,
    Pattern,
    PublicSnapshot,
    ReadonlyJob,
    ReadonlyNode,
    Reason,
    RoundContext,
    ScheduleAction,
    SnapshotKey,
    SolverInput,
    SolverPort,
    SolverResult,
    resolve_unsaved_progress,
)
from .util.validation import SLOValidator, ValidationReport


__all__ = [
    "Budget",
    "BudgetConfig",
    "CatalogConfig",
    "Decision",
    "GPUScheduler",
    "GuardrailConfig",
    "IsingSolver",
    "JobSpec",
    "JobState",
    "JobStatus",
    "JobType",
    "NodeSpec",
    "NodeState",
    "ObjectiveConfig",
    "Pattern",
    "PublicSnapshot",
    "QUBOScheduler",
    "ReadonlyJob",
    "ReadonlyNode",
    "Reason",
    "RoundContext",
    "SLOValidator",
    "ScheduleAction",
    "SchedulerConfig",
    "SnapshotKey",
    "SolverConfig",
    "SolverInput",
    "SolverPort",
    "SolverResult",
    "ValidationReport",
    "build_snapshot",
    "make_scheduler",
    "resolve_unsaved_progress",
]
