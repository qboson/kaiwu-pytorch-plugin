# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Discrete-event GPU cluster simulator for examples and evaluation."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from decimal import Decimal
from enum import IntEnum
from typing import Any

from kaiwu.torch_plugin.gpu_scheduler.util.types import (
    ACTIVE_STATUSES,
    Decision,
    FrozenMap,
    InvariantError,
    JobSpec,
    JobStatus,
    JobType,
    NodeSpec,
    PublicSnapshot,
    ReadonlyJob,
    ReadonlyNode,
    ScheduleAction,
    SnapshotKey,
    freeze,
    is_exact_int,
)
from kaiwu.torch_plugin.gpu_scheduler.util.validation import SLOValidator, hp_hold_certificate

from .metrics import MetricsLedger


@dataclass(frozen=True)
class CommitReceipt:
    """Atomic commit acknowledgement returned by ``SimulationEngine.try_commit``."""

    success: bool
    reason: str
    key: SnapshotKey
    started: tuple[str, ...] = ()
    evicted: tuple[str, ...] = ()


class EventKind(IntEnum):
    """Deterministic same-tick event processing priority."""

    COMPLETION = 1
    CHECKPOINT_START = 2
    CHECKPOINT_COMPLETE = 3
    RECOVERY_COMPLETE = 4
    ARRIVAL = 5


@dataclass(order=True)
class Event:
    """Priority-queue event entry."""

    at: int
    priority: int
    sequence: int
    kind: EventKind = field(compare=False)
    job_id: str = field(compare=False)
    token: int | None = field(compare=False)


@dataclass
class MutableJob:
    """Mutable environment-side job state."""

    spec: JobSpec
    status: JobStatus
    exec_segments: int = 0
    eviction_count: int = 0
    saved_progress: int = 0
    unsaved_progress: int = 0
    wait_ticks: int = 0
    redo_ticks: int = 0
    overhead_ticks: int = 0
    max_observed_progress: int = 0
    placement: tuple[tuple[str, int], ...] | None = None
    first_start_at: int | None = None
    segment_started_at: int | None = None
    completed_at: int | None = None
    eligible_at: int = 0
    phase_end_at: int | None = None
    event_token: int | None = None


@dataclass
class MutableNode:
    """Mutable environment-side GPU node state."""

    spec: NodeSpec
    placements: dict[str, tuple[Decimal, int]] = field(default_factory=dict)

    @property
    def used_capacity(self) -> Decimal:
        """Total GPU capacity currently allocated on this node."""
        return sum(
            (gpu * count for gpu, count in self.placements.values()),
            Decimal("0"),
        )


@dataclass(frozen=True)
class SimulationConfig:
    """Timing and checkpoint parameters for ``SimulationEngine``."""

    ticks_per_second: int = 1
    checkpoint_interval: int = 3600
    checkpoint_overhead: int = 0
    restore_overhead: int = 0

    def __post_init__(self) -> None:
        if not is_exact_int(self.ticks_per_second) or self.ticks_per_second <= 0:
            raise ValueError("ticks_per_second must be a positive integer")
        for name, val in (
            ("checkpoint_interval", self.checkpoint_interval),
            ("checkpoint_overhead", self.checkpoint_overhead),
            ("restore_overhead", self.restore_overhead),
        ):
            if not is_exact_int(val) or val < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


class SimulationEngine:
    """Trusted event-driven environment holding private job service durations."""

    def __init__(
        self,
        nodes: dict[str, NodeSpec],
        arrivals: list[tuple[JobSpec, int]],
        config: SimulationConfig | None = None,
    ) -> None:
        self.config = config or SimulationConfig()
        self.at = 0
        self.structural_revision = 0
        self.nodes = {nid: MutableNode(spec=spec) for nid, spec in nodes.items()}
        self.jobs: dict[str, MutableJob] = {}
        self.private_durations: dict[str, int] = {}
        self.job_specs: dict[str, JobSpec] = {}
        self.event_queue: list[Event] = []
        self._seq = 0
        self._token = 0
        self._snapshot_cache: tuple[int, int, int, PublicSnapshot] | None = None
        self.ledger = MetricsLedger()
        self.validator = SLOValidator()

        for spec, duration in arrivals:
            if (
                spec.job_id in self.private_durations
                or not is_exact_int(duration)
                or duration <= 0
            ):
                raise ValueError("Duplicate job ID or invalid duration")
            self.private_durations[spec.job_id] = duration
            self.job_specs[spec.job_id] = spec
            self._push_event(
                Event(
                    at=spec.submit_at,
                    priority=EventKind.ARRIVAL.value,
                    sequence=self._next_seq(),
                    kind=EventKind.ARRIVAL,
                    job_id=spec.job_id,
                    token=None,
                )
            )

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _next_token(self) -> int:
        self._token += 1
        return self._token

    def _push_event(self, event: Event) -> None:
        heapq.heappush(self.event_queue, event)

    def __getstate__(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if key != "_snapshot_cache"
        }

    def invalidate_snapshot_cache(self) -> None:
        """Clear any cached immutable snapshot after external job compaction."""
        self._snapshot_cache = None

    def _integrate_to(self, target_tick: int) -> None:
        if target_tick > self.at:
            self.ledger.integrate_interval(
                target_tick - self.at, self.config.ticks_per_second, self.jobs
            )
            self.at = target_tick
            self._snapshot_cache = None

    def advance_to(self, tick: int) -> None:
        """Advance logical time to ``tick``, processing all due events in order."""
        if not is_exact_int(tick) or tick < self.at:
            raise ValueError("tick must be a monotonic integer")
        while self.event_queue and self.event_queue[0].at <= tick:
            event = heapq.heappop(self.event_queue)
            self._integrate_to(event.at)
            self._process_event(event)
        self._integrate_to(tick)

    def _process_event(self, event: Event) -> None:
        self._snapshot_cache = None
        if event.kind == EventKind.ARRIVAL:
            spec = self.job_specs.get(event.job_id)
            if spec is not None and event.job_id not in self.jobs:
                self.jobs[event.job_id] = MutableJob(
                    spec=spec, status=JobStatus.WAITING, eligible_at=self.at
                )
                self.structural_revision += 1
        elif event.kind == EventKind.COMPLETION:
            self._handle_completion(event)
        elif event.kind == EventKind.CHECKPOINT_START:
            job = self.jobs.get(event.job_id)
            if job is not None and job.event_token == event.token:
                job.status = JobStatus.CHECKPOINTING
                job.phase_end_at = self.at + self.config.checkpoint_overhead
                self.structural_revision += 1
                self._push_event(
                    Event(
                        job.phase_end_at,
                        EventKind.CHECKPOINT_COMPLETE.value,
                        self._next_seq(),
                        EventKind.CHECKPOINT_COMPLETE,
                        job.spec.job_id,
                        job.event_token,
                    )
                )
        elif event.kind == EventKind.CHECKPOINT_COMPLETE:
            self._handle_checkpoint_complete(event)
        elif event.kind == EventKind.RECOVERY_COMPLETE:
            self._handle_recovery_complete(event)

    def _handle_completion(self, event: Event) -> None:
        job = self.jobs.get(event.job_id)
        if job is None or job.event_token != event.token:
            return
        self.ledger.record_checkpoint(
            job.spec.total_demand,
            job.unsaved_progress,
            self.config.ticks_per_second,
        )
        job.saved_progress += job.unsaved_progress
        job.unsaved_progress = 0
        job.status = JobStatus.COMPLETED
        job.completed_at = self.at
        job.phase_end_at = None
        job.event_token = None
        self.ledger.total_completed_tasks += 1
        self._release_resources(job)

    def _handle_checkpoint_complete(self, event: Event) -> None:
        job = self.jobs.get(event.job_id)
        if job is None or job.event_token != event.token:
            return
        self.ledger.record_checkpoint(
            job.spec.total_demand,
            job.unsaved_progress,
            self.config.ticks_per_second,
        )
        job.saved_progress += job.unsaved_progress
        job.unsaved_progress = 0
        job.status = JobStatus.RUNNING
        job.phase_end_at = None
        self.structural_revision += 1
        self._schedule_next_event(job)

    def _handle_recovery_complete(self, event: Event) -> None:
        job = self.jobs.get(event.job_id)
        if job is None or job.event_token != event.token:
            return
        job.status = JobStatus.RUNNING
        job.phase_end_at = None
        self.structural_revision += 1
        self._schedule_next_event(job)

    def _release_resources(self, job: MutableJob) -> None:
        if job.placement:
            for node_id, _ in job.placement:
                del self.nodes[node_id].placements[job.spec.job_id]
            job.placement = None
        self.structural_revision += 1

    def _schedule_next_event(self, job: MutableJob) -> None:
        remaining = (
            self.private_durations[job.spec.job_id]
            - job.saved_progress
            - job.unsaved_progress
        )
        if remaining <= 0:
            raise InvariantError("Active job has no remaining service demand")
        ckpt_int = self.config.checkpoint_interval
        until_ckpt = ckpt_int - job.unsaved_progress
        if ckpt_int > 0 and remaining > until_ckpt:
            self._push_event(
                Event(
                    self.at + max(0, until_ckpt),
                    EventKind.CHECKPOINT_START.value,
                    self._next_seq(),
                    EventKind.CHECKPOINT_START,
                    job.spec.job_id,
                    job.event_token,
                )
            )
        else:
            self._push_event(
                Event(
                    self.at + remaining,
                    EventKind.COMPLETION.value,
                    self._next_seq(),
                    EventKind.COMPLETION,
                    job.spec.job_id,
                    job.event_token,
                )
            )

    def snapshot(self) -> PublicSnapshot:
        """Export a deeply frozen public snapshot hiding private durations."""
        cache = getattr(self, "_snapshot_cache", None)
        key = (self.at, self.structural_revision, len(self.jobs))
        if cache is not None and cache[:3] == key:
            return cache[3]
        snap = PublicSnapshot(
            key=SnapshotKey(self.at, self.structural_revision),
            jobs=FrozenMap(
                (tid, ReadonlyJob.from_mutable(job))
                for tid, job in self.jobs.items()
            ),
            nodes=FrozenMap(
                (nid, ReadonlyNode(node.spec, FrozenMap(node.placements)))
                for nid, node in self.nodes.items()
            ),
        )
        self._snapshot_cache = (*key, snap)
        return snap

    def try_commit(self, decision: Decision) -> CommitReceipt:
        """Re-validate version and physical constraints, then commit atomically."""
        current_key = SnapshotKey(self.at, self.structural_revision)
        action = decision.action
        action_key = SnapshotKey(action.snapshot_at, action.structural_revision)
        if decision.key != current_key or action_key != current_key:
            return CommitReceipt(False, "STALE_SNAPSHOT", current_key)
        report = self.validator.validate(self.snapshot(), action)
        if not report.is_valid():
            return CommitReceipt(False, ";".join(report.reasons), current_key)
        self._apply_action(action)
        new_key = SnapshotKey(self.at, self.structural_revision)
        return CommitReceipt(
            success=True,
            reason="OK",
            key=new_key,
            started=tuple(p.task_id for p in action.starts),
            evicted=action.evictions,
        )

    def _apply_action(self, action: ScheduleAction) -> None:
        tps = self.config.ticks_per_second
        for job_id in action.evictions:
            job = self.jobs[job_id]
            if job.spec.job_type == JobType.HP or job.status not in ACTIVE_STATUSES:
                raise InvariantError(f"Illegal eviction of job {job_id}")
            job.eviction_count += 1
            job.redo_ticks += job.unsaved_progress
            self.ledger.record_eviction(
                job.spec.total_demand, job.unsaved_progress, tps
            )
            job.unsaved_progress = 0
            job.event_token = None
            job.status = JobStatus.WAITING
            job.eligible_at = (self.at // tps + 1) * tps
            job.phase_end_at = None
            self._release_resources(job)
        for pattern in action.starts:
            job = self.jobs[pattern.task_id]
            job.placement = pattern.pods
            for node_id, count in pattern.pods:
                self.nodes[node_id].placements[job.spec.job_id] = (
                    job.spec.gpu_per_worker,
                    count,
                )
            job.exec_segments += 1
            job.event_token = self._next_token()
            if job.first_start_at is None:
                job.first_start_at = self.at
            job.segment_started_at = self.at
            if job.exec_segments > 1 and self.config.restore_overhead > 0:
                job.status = JobStatus.RECOVERING
                job.phase_end_at = self.at + self.config.restore_overhead
                self._push_event(
                    Event(
                        job.phase_end_at,
                        EventKind.RECOVERY_COMPLETE.value,
                        self._next_seq(),
                        EventKind.RECOVERY_COMPLETE,
                        job.spec.job_id,
                        job.event_token,
                    )
                )
            else:
                job.status = JobStatus.RUNNING
                self._schedule_next_event(job)
        if action.evictions or action.starts:
            self.structural_revision += 1
            self._snapshot_cache = None

    def all_completed(self) -> bool:
        """Return True once every arrived and queued job has completed."""
        return (
            not self.event_queue
            and len(self.jobs) == len(self.job_specs)
            and all(job.status == JobStatus.COMPLETED for job in self.jobs.values())
        )

    def advance_to_next_decision(
        self, limit_at: int, *, allow_idle_skip: bool = True
    ) -> int:
        """Advance to the next scheduling tick, skipping provably idle intervals."""
        tps = self.config.ticks_per_second
        next_tick = (self.at // tps + 1) * tps
        if limit_at < next_tick:
            raise ValueError("limit_at must be at least one scheduling tick ahead")
        no_waiting = not any(
            job.status == JobStatus.WAITING for job in self.jobs.values()
        )
        hp_idle = hp_hold_certificate(self.jobs, self.nodes, self.at)
        if allow_idle_skip and (no_waiting or hp_idle):
            targets = [limit_at]
            if self.event_queue:
                targets.append(((self.event_queue[0].at + tps - 1) // tps) * tps)
            next_tick = min(t_val for t_val in targets if t_val >= next_tick)
        skipped = (next_tick - self.at) // tps - 1
        self.advance_to(next_tick)
        return skipped

    def summarize(self) -> dict[str, Any]:
        """Compute aggregate HP/Spot JQT, JCT, eviction, and GPU-second metrics."""
        tps = self.config.ticks_per_second
        hp_jobs = [j for j in self.jobs.values() if j.spec.job_type == JobType.HP]
        spot_jobs = [
            j for j in self.jobs.values() if j.spec.job_type == JobType.SPOT
        ]

        def _avg_jqt(items: list[MutableJob]) -> float:
            if not items:
                return 0.0
            return sum(j.wait_ticks / tps for j in items) / len(items)

        def _avg_jct(items: list[MutableJob]) -> float | None:
            if not items or any(j.completed_at is None for j in items):
                return None
            return (
                sum((j.completed_at - j.spec.submit_at) / tps for j in items)
                / len(items)
            )

        spot_segments = sum(j.exec_segments for j in spot_jobs)
        spot_evictions = sum(j.eviction_count for j in spot_jobs)
        return {
            "total_jobs": len(self.jobs),
            "completed_jobs": self.ledger.total_completed_tasks,
            "hp_count": len(hp_jobs),
            "hp_avg_jqt_s": _avg_jqt(hp_jobs),
            "hp_avg_jct_s": _avg_jct(hp_jobs),
            "spot_count": len(spot_jobs),
            "spot_avg_jqt_s": _avg_jqt(spot_jobs),
            "spot_avg_jct_s": _avg_jct(spot_jobs),
            "spot_evictions": spot_evictions,
            "spot_eviction_rate": (
                spot_evictions / spot_segments if spot_segments > 0 else None
            ),
            "allocated_gpu_seconds": str(self.ledger.allocated_gpu_seconds),
            "effective_gpu_seconds": str(self.ledger.effective_gpu_seconds),
            "rollback_gpu_seconds": str(self.ledger.rollback_gpu_seconds),
        }


def from_opening(nodes, arrivals, config, opening, start):
    """Recover placements and progress without scheduling any pre-window job."""
    if opening["key"]["at"] != start or set(opening["nodes"]) != set(nodes):
        raise ValueError("Opening timestamp or node pool mismatch")
    if config.ticks_per_second != 1 or config.checkpoint_overhead or config.restore_overhead:
        raise ValueError("Opening requires seconds and zero checkpoint/restore overhead")
    engine = SimulationEngine(nodes, [(s, d) for s, d in arrivals if s.submit_at >= start], config)
    engine.at = start
    engine.structural_revision = opening["key"]["structural_revision"]
    for spec, duration in arrivals:
        if spec.submit_at >= start:
            continue
        tid = spec.job_id
        row = opening["jobs"][tid]
        public = row["spec"]
        if (spec.job_type != JobType.HP or row["status"] != "RUNNING"
                or (row["E_i"], row["v_i"], row["R_i"], row["O_i"]) != (1, 0, 0, 0)
                or (public["id"], public["organization"], public["gpu_model"], public["job_type"],
                    public["w_i"], Decimal(public["g_i"]), public["submit_at"], public["hp_deadline_at"])
                != (tid, spec.organization, spec.gpu_model, "HP", spec.worker_num, spec.gpu_per_worker,
                    spec.submit_at, spec.hp_deadline_at)):
            raise ValueError(f"Invalid opening HP spec: {tid}")
        saved, unsaved = row["c_i"], row["r_i"]
        interval = config.checkpoint_interval
        if (saved + unsaved + row["Q_i"] != start - spec.submit_at
                or saved + unsaved >= duration or min(saved, unsaved, row["Q_i"]) < 0
                or not interval or saved % interval or unsaved >= interval):
            raise ValueError(f"Invalid opening progress: {tid}")
        pods = tuple(tuple(p) for p in row["placement"])
        if sum(count for _, count in pods) != spec.worker_num or len(dict(pods)) != len(pods):
            raise ValueError(f"Invalid opening gang: {tid}")
        for nid, count in pods:
            if nid not in nodes or count <= 0:
                raise ValueError(f"Invalid opening placement: {tid}")
            engine.nodes[nid].placements[tid] = (spec.gpu_per_worker, count)
        job = MutableJob(spec, JobStatus.RUNNING, exec_segments=1, saved_progress=saved,
                         unsaved_progress=unsaved, wait_ticks=row["Q_i"], placement=pods,
                         max_observed_progress=row["max_observed_progress"], first_start_at=row["first_start_at"],
                         segment_started_at=row["segment_started_at"], eligible_at=row["eligible_at"],
                         event_token=engine._next_token())
        engine.jobs[tid] = job
        engine.job_specs[tid] = spec
        engine.private_durations[tid] = duration
        engine.ledger.allocated_gpu_seconds += spec.total_demand * (saved + unsaved)
        engine.ledger.effective_gpu_seconds += spec.total_demand * (saved + unsaved)
        engine.ledger.saved_progress_seconds += spec.total_demand * saved
        engine._schedule_next_event(job)
    if set(engine.jobs) != set(opening["jobs"]):
        raise ValueError("Missing opening job in trace")
    for nid, node in engine.nodes.items():
        raw = opening["nodes"][nid]
        expected = {t: (Decimal(gpu), count) for t, (gpu, count) in raw["placements"].items()}
        if (node.placements != expected or node.used_capacity > node.spec.capacity
                or Decimal(raw["spec"]["S_j"]) != node.spec.capacity):
            raise ValueError(f"Opening node mismatch: {nid}")
    engine.advance_to(start)
    return engine
