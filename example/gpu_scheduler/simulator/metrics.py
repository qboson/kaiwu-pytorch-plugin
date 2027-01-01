# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Exact Decimal GPU-second metrics ledger for trace-driven simulation."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from kaiwu.torch_plugin.gpu_scheduler.util.types import JobStatus


class MetricsLedger:
    """Track allocated, effective, checkpointed, and rolled-back GPU seconds."""

    def __init__(self) -> None:
        self.allocated_gpu_seconds = Decimal("0")
        self.effective_gpu_seconds = Decimal("0")
        self.rollback_gpu_seconds = Decimal("0")
        self.saved_progress_seconds = Decimal("0")
        self.total_completed_tasks = 0
        self.total_evictions = 0

    def integrate_interval(
        self,
        duration_ticks: int,
        ticks_per_second: int,
        jobs: dict[str, Any],
    ) -> None:
        """Advance waiting, running, and overhead counters by ``duration_ticks``."""
        duration_sec = Decimal(duration_ticks) / Decimal(ticks_per_second)
        for job in jobs.values():
            if job.status == JobStatus.WAITING:
                job.wait_ticks += duration_ticks
            elif job.status == JobStatus.RUNNING:
                job.unsaved_progress += duration_ticks
                gpu_sec = job.spec.total_demand * duration_sec
                self.allocated_gpu_seconds += gpu_sec
                self.effective_gpu_seconds += gpu_sec
            elif job.status in (JobStatus.CHECKPOINTING, JobStatus.RECOVERING):
                job.overhead_ticks += duration_ticks
                self.allocated_gpu_seconds += job.spec.total_demand * duration_sec
            progress = job.saved_progress + job.unsaved_progress
            if progress > job.max_observed_progress:
                job.max_observed_progress = progress

    def record_eviction(
        self,
        total_demand: Decimal,
        unsaved_ticks: int,
        ticks_per_second: int,
    ) -> None:
        """Record rolled-back GPU seconds from a whole-gang Spot preemption."""
        rollback_sec = (
            Decimal(unsaved_ticks) / Decimal(ticks_per_second)
        ) * total_demand
        self.rollback_gpu_seconds += rollback_sec
        self.effective_gpu_seconds -= rollback_sec
        self.total_evictions += 1

    def record_checkpoint(
        self,
        total_demand: Decimal,
        unsaved_ticks: int,
        ticks_per_second: int,
    ) -> None:
        """Record saved effective GPU seconds upon checkpoint or completion."""
        saved_sec = (
            Decimal(unsaved_ticks) / Decimal(ticks_per_second)
        ) * total_demand
        self.saved_progress_seconds += saved_sec
