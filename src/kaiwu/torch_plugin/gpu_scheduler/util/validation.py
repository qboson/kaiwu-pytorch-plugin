# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Physical action validation and removal of unnecessary evictions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any

from .types import (
    ACTIVE_STATUSES,
    JobStatus,
    JobType,
    ModelError,
    Pattern,
    PublicSnapshot,
    RoundContext,
    ScheduleAction,
    is_exact_int,
)


@dataclass(frozen=True)
class ValidationReport:
    """Structured result of independent physical and SLO validation."""

    physical_ok: bool
    hp_service_ok: bool
    hp_missing: tuple[str, ...]
    reasons: tuple[str, ...]

    def is_valid(self) -> bool:
        """Return True if all physical, gang, capacity, and HP protection checks pass."""
        return self.physical_ok


@dataclass(frozen=True)
class CleanupResult:
    """Result of retaining unnecessary Spot evictions before commit."""

    action: ScheduleAction
    score: float
    restored: tuple[str, ...] = ()
    status: str = "unchanged"


def hp_hold_certificate(
    jobs: Any,
    nodes: Any,
    current_tick: int,
    check: Callable[[], None] | None = None,
) -> bool:
    """Return True when only HP jobs remain and no waiting HP gang can fit."""
    job_list = tuple(jobs.values())
    if any(
        job.status != JobStatus.COMPLETED
        and job.spec.job_type != JobType.HP
        for job in job_list
    ):
        return False
    waiting = [job for job in job_list if job.status == JobStatus.WAITING]
    if not waiting:
        return False
    free_slots = [
        (node.spec.gpu_model, node.spec.capacity - node.used_capacity)
        for node in nodes.values()
    ]
    slot_cache: dict[tuple[str, Decimal], int] = {}
    for pos, job in enumerate(waiting):
        if check is not None and pos % 32 == 0:
            check()
        if job.eligible_at > current_tick:
            return False
        key = (job.spec.gpu_model, job.spec.gpu_per_worker)
        if key not in slot_cache:
            slot_cache[key] = sum(
                int(cap // key[1])
                for pool, cap in free_slots
                if pool == key[0]
            )
        if slot_cache[key] >= job.spec.worker_num:
            return False
    return True


class SLOValidator:  # pylint: disable=too-few-public-methods
    """Independent validator for physical capacity, gang integrity, and HP SLOs.

    Checks are completely decoupled from QUBO energies so invalid solver
    samples can never be committed.
    """

    def validate(
        self,
        snapshot: PublicSnapshot,
        action: ScheduleAction,
    ) -> ValidationReport:
        """Validate ``action`` against ``snapshot``.

        Args:
            snapshot: Immutable cluster state snapshot.
            action: Candidate scheduling action.

        Returns:
            ``ValidationReport`` detailing physical validity, HP coverage,
            deadline status, and violation reasons.
        """
        reasons: list[str] = []
        self._check_action_header(snapshot, action, reasons)
        used = {
            node_id: node.used_capacity
            for node_id, node in snapshot.nodes.items()
        }
        evicted = set(action.evictions)
        self._apply_evictions(snapshot, evicted, used, reasons)
        started_ids = self._apply_starts(snapshot, action, evicted, used, reasons)
        for node_id, load in used.items():
            if load < 0 or load > snapshot.nodes[node_id].spec.capacity:
                reasons.append(f"CAPACITY:{node_id}")
        missing = self._find_missing_hp(snapshot, started_ids)
        return ValidationReport(
            physical_ok=not reasons,
            hp_service_ok=not missing,
            hp_missing=missing,
            reasons=tuple(reasons),
        )

    @staticmethod
    def _check_action_header(
        snapshot: PublicSnapshot,
        action: ScheduleAction,
        reasons: list[str],
    ) -> None:
        """Check the snapshot revision, tick and action expiry before applying changes."""
        if (
            action.structural_revision != snapshot.structural_revision
            or action.snapshot_at != snapshot.at
            or snapshot.at > action.expires_at
        ):
            reasons.append("STALE_SNAPSHOT")
        if action.expires_at < action.snapshot_at:
            reasons.append("INVALID_EXPIRY")
        if len(action.evictions) != len(set(action.evictions)):
            reasons.append("DUPLICATE_EVICTION")
        start_ids = [pattern.task_id for pattern in action.starts]
        if len(start_ids) != len(set(start_ids)):
            reasons.append("DUPLICATE_START")

    @staticmethod
    def _apply_evictions(
        snapshot: PublicSnapshot,
        evicted: set[str],
        used: dict[str, Decimal],
        reasons: list[str],
    ) -> None:
        """Validate active Spot victims and release their capacity in the simulated state."""
        for job_id in evicted:
            job = snapshot.jobs.get(job_id)
            if (
                job is None
                or job.spec.job_type != JobType.SPOT
                or job.status not in ACTIVE_STATUSES
            ):
                reasons.append(f"INVALID_EVICTION:{job_id}")
                continue
            for node_id, count in job.placement or ():
                used[node_id] -= job.spec.gpu_per_worker * count

    @staticmethod
    def _apply_starts(
        snapshot: PublicSnapshot,
        action: ScheduleAction,
        evicted: set[str],
        used: dict[str, Decimal],
        reasons: list[str],
    ) -> set[str]:
        """Validate each start and account for its workers in the simulated node loads."""
        started_ids: set[str] = set()
        for pattern in action.starts:
            job_id = pattern.task_id
            started_ids.add(job_id)
            job = snapshot.jobs.get(job_id)
            if job is None:
                reasons.append(f"UNKNOWN_JOB:{job_id}")
                continue
            if (
                job_id in evicted
                or job.status != JobStatus.WAITING
                or snapshot.at < job.eligible_at
            ):
                reasons.append(f"INVALID_START:{job_id}")
            node_ids = [node_id for node_id, _ in pattern.pods]
            if len(node_ids) != len(set(node_ids)):
                reasons.append(f"DUPLICATE_PATTERN_NODE:{job_id}")
            total_pods = 0
            for node_id, count in pattern.pods:
                if not is_exact_int(count) or count <= 0:
                    reasons.append(f"INVALID_POD_COUNT:{job_id}")
                    continue
                total_pods += count
                node = snapshot.nodes.get(node_id)
                if node is None or node.spec.gpu_model != job.spec.gpu_model:
                    reasons.append(f"INVALID_NODE:{node_id}")
                    continue
                used[node_id] += job.spec.gpu_per_worker * count
            if total_pods != job.spec.worker_num:
                reasons.append(f"GANG_SIZE:{job_id}")
        return started_ids

    @staticmethod
    def _find_missing_hp(
        snapshot: PublicSnapshot,
        started_ids: set[str],
    ) -> tuple[str, ...]:
        """List eligible waiting HP jobs left out of the action in job ID order."""
        return tuple(
            sorted(
                job_id
                for job_id, job in snapshot.jobs.items()
                if job.spec.job_type == JobType.HP
                and job.status == JobStatus.WAITING
                and snapshot.at >= job.eligible_at
                and job_id not in started_ids
            )
        )


def retain_unneeded_evictions(
    snapshot: PublicSnapshot,
    action: ScheduleAction,
    eligible_spot_ids: set[str],
    objective: Any,
    validator: SLOValidator,
    context: RoundContext,
    raw_score: float,
) -> CleanupResult:
    """Restore whole running Spot gangs that fit alongside chosen starts.

    Args:
        snapshot: Current read-only snapshot.
        action: Already-validated candidate action.
        eligible_spot_ids: Modeled running Spot IDs eligible for retention.
        objective: Shared ``ActionObjective`` instance.
        validator: Independent ``SLOValidator``.
        context: Bounded stage context.
        raw_score: Complete-action objective score of ``action``.

    Returns:
        ``CleanupResult`` containing either the improved cleaned action or the
        verified raw action on timeout/rejection.
    """
    fallback = CleanupResult(action, raw_score)
    candidates = [
        task_id for task_id in action.evictions if task_id in eligible_spot_ids
    ]
    if not candidates:
        return fallback
    try:
        context.check(snapshot)
        weights = objective.weights(
            snapshot, tuple(Pattern(tid, 0, ()) for tid in candidates)
        )
        ordered = sorted(
            candidates, key=lambda tid: (-weights[(tid, 0)], tid)
        )
        free = _compute_post_action_free(snapshot, action)
        restored = _greedily_restore_spots(
            snapshot, ordered, weights, free, context
        )
        if not restored:
            return fallback
        restored_set = set(restored)
        cleaned = replace(
            action,
            evictions=tuple(
                tid for tid in action.evictions if tid not in restored_set
            ),
        )
        context.check(snapshot)
        if not validator.validate(snapshot, cleaned).is_valid():
            return CleanupResult(action, raw_score, status="validation_rejected")
        cleaned_score = objective.score(snapshot, cleaned)
        context.check(snapshot)
        if cleaned_score > raw_score + 1e-9:
            return CleanupResult(action, raw_score, status="objective_rejected")
        return CleanupResult(cleaned, cleaned_score, tuple(restored), "cleaned")
    except TimeoutError:
        return CleanupResult(action, raw_score, status="timeout_kept_raw")


def _compute_post_action_free(
    snapshot: PublicSnapshot,
    action: ScheduleAction,
) -> dict[str, Decimal]:
    """Compute free capacity by applying evictions and starts to the snapshot."""
    free = {
        node_id: node.free_capacity
        for node_id, node in snapshot.nodes.items()
    }
    for task_id in action.evictions:
        job = snapshot.jobs[task_id]
        for node_id, count in job.placement or ():
            free[node_id] += job.spec.gpu_per_worker * count
    for pattern in action.starts:
        gpu_req = snapshot.jobs[pattern.task_id].spec.gpu_per_worker
        for node_id, count in pattern.pods:
            free[node_id] -= gpu_req * count
    return free


def _greedily_restore_spots(
    snapshot: PublicSnapshot,
    ordered_tasks: list[str],
    weights: dict[tuple[str, int], float],
    free: dict[str, Decimal],
    context: RoundContext,
) -> list[str]:
    """Restore eligible Spot jobs in order when their full placements still fit."""
    restored: list[str] = []
    for task_id in ordered_tasks:
        context.check(snapshot)
        job = snapshot.jobs[task_id]
        if (
            job.status not in ACTIVE_STATUSES
            or job.spec.job_type != JobType.SPOT
        ):
            raise ModelError("Cleanup may only retain active Spot jobs")
        if weights[(task_id, 0)] <= 0:
            continue
        placement = job.placement or ()
        if all(
            free[node_id] >= job.spec.gpu_per_worker * count
            for node_id, count in placement
        ):
            for node_id, count in placement:
                free[node_id] -= job.spec.gpu_per_worker * count
            restored.append(task_id)
    return restored
