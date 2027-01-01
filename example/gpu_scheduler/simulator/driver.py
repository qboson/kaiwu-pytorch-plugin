# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Environment-port driver with one bounded stale-snapshot reference retry."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from decimal import Decimal
from enum import Enum
from typing import Any

from kaiwu.torch_plugin.gpu_scheduler.config import SchedulerConfig
from kaiwu.torch_plugin.gpu_scheduler.util.objective import ready_hp
from kaiwu.torch_plugin.gpu_scheduler.util.types import (
    Budget,
    Decision,
    JobStatus,
    JobType,
    Reason,
    RoundContext,
    ScheduleAction,
    derive_seed,
    freeze,
)
from .engine import CommitReceipt


def plain(value: Any) -> Any:
    """Convert dataclasses, Enums, Decimals, and FrozenMaps to JSON-safe types."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: plain(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [plain(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return str(value)
    return value


def retry_reference_once(
    environment: Any,
    planner: Any,
    context: RoundContext,
    config: SchedulerConfig,
) -> tuple[Decision, CommitReceipt]:
    """Re-plan once with the lightweight reference under the remaining deadline."""
    snapshot = environment.snapshot()
    current = replace(context, key=snapshot.key)
    try:
        ref = planner.plan(
            snapshot,
            current.child(config.budgets.reference_ms, config.budgets.commit_ms),
        )
        current.check(snapshot)
        decision = Decision(
            key=snapshot.key,
            action=ref.action,
            source="reference",
            reason=Reason.OK if ref.all_hp_served else Reason.HP_WITNESS_MISSING,
            hp_missing=ref.hp_missing,
            diagnostics=freeze({"stale_retry": 1}),
        )
        return decision, environment.try_commit(decision)
    except TimeoutError:
        hold = ScheduleAction(
            snapshot.at,
            snapshot.structural_revision,
            snapshot.at + config.ticks_per_second,
            (),
            (),
        )
        decision = Decision(
            key=snapshot.key,
            action=hold,
            source="hold",
            reason=Reason.COMMIT_DEADLINE,
            diagnostics=freeze({"stale_retry": 1}),
        )
        return decision, CommitReceipt(False, "COMMIT_DEADLINE", snapshot.key)


def decide(
    environment: Any,
    scheduler: Any,
    config: SchedulerConfig,
    seed: int,
) -> dict[str, Any]:
    """Execute one full snapshot -> schedule -> atomic commit round."""
    entry_started = time.perf_counter_ns()
    snap_started = time.perf_counter_ns()
    snapshot = environment.snapshot()
    snapshot_ms = (time.perf_counter_ns() - snap_started) / 1e6
    budget = (
        Budget(None)
        if config.offline_solve_only_timing
        else Budget.for_ms(config.budgets.total_ms)
    )
    round_started = budget.clock()
    context = RoundContext(
        key=snapshot.key,
        seed=derive_seed(seed, "round", snapshot.at),
        budget=budget,
        solve_only_timing=config.offline_solve_only_timing,
    )
    decision = scheduler.schedule(snapshot, context)
    commit_started = time.perf_counter_ns()
    if budget.remaining_ms() <= 0:
        decision = replace(decision, source="hold", reason=Reason.COMMIT_DEADLINE)
        receipt = CommitReceipt(False, "COMMIT_DEADLINE", snapshot.key)
    else:
        receipt = environment.try_commit(decision)
        if receipt.reason == "STALE_SNAPSHOT":
            decision, receipt = retry_reference_once(
                environment, scheduler.reference_planner, context, config
            )
    hp_missing = tuple(sorted(ready_hp(environment.snapshot())))
    commit_ms = (time.perf_counter_ns() - commit_started) / 1e6
    entry_ms = (time.perf_counter_ns() - entry_started) / 1e6
    timings = {
        **decision.timings,
        "snapshot_ms": snapshot_ms,
        "commit_ms": commit_ms,
        "entry_ms": entry_ms,
        "round_ms": (budget.clock() - round_started) / 1e6,
    }
    return plain(
        {
            "at": snapshot.at,
            "snapshot_key": snapshot.key,
            "source": decision.source,
            "reason": decision.reason,
            "elapsed_ms": entry_ms,
            "timings": timings,
            "starts": receipt.started,
            "evictions": receipt.evicted,
            "hp_missing": hp_missing,
            "commit_success": receipt.success,
            "commit_reason": receipt.reason,
            "action": decision.action,
            "diagnostics": decision.diagnostics,
            "waiting_hp": sum(
                j.status == JobStatus.WAITING and j.spec.job_type == JobType.HP
                for j in snapshot.jobs.values()
            ),
            "waiting_spot": sum(
                j.status == JobStatus.WAITING and j.spec.job_type == JobType.SPOT
                for j in snapshot.jobs.values()
            ),
        }
    )
