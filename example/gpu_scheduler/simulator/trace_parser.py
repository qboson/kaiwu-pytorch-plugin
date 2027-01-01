# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Strict Decimal CSV trace loader keeping private durations outside schedulers."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from kaiwu.torch_plugin.gpu_scheduler.util.types import (
    DataError,
    JobSpec,
    JobType,
    NodeSpec,
    is_exact_int,
)


def parse_number(value: str) -> Decimal:
    """Parse a finite Decimal from CSV text."""
    result = Decimal(value)
    if not result.is_finite():
        raise ValueError("Non-finite number")
    return result


def to_ticks(value: str, ticks_per_second: int) -> int:
    """Convert decimal seconds to an exact integer tick count."""
    scaled = parse_number(value) * ticks_per_second
    if scaled != scaled.to_integral_value():
        raise ValueError("Time precision incompatible with ticks_per_second")
    return int(scaled)


def load_nodes(node_csv: str | Path) -> dict[str, NodeSpec]:
    """Load GPU cluster nodes from CSV (``node_name, gpu_model, gpu_capacity_num``)."""
    nodes: dict[str, NodeSpec] = {}
    with open(node_csv, encoding="utf-8-sig", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            try:
                node_id = row["node_name"].strip()
                gpu_model = row["gpu_model"].strip()
                capacity = parse_number(row["gpu_capacity_num"])
                if not node_id or not gpu_model or node_id in nodes or capacity <= 0:
                    raise ValueError(
                        "Empty/duplicate node_name, empty gpu_model, or capacity <= 0"
                    )
                nodes[node_id] = NodeSpec(node_id, gpu_model, capacity)
            except (KeyError, ValueError, InvalidOperation, AttributeError) as exc:
                raise DataError(f"Row {line}: {exc}") from exc
    return nodes


class TraceStore:
    """In-memory store pairing public ``JobSpec`` with private service durations."""

    def __init__(self, job_csv: str | Path, ticks_per_second: int = 1) -> None:
        self.ticks_per_second = ticks_per_second
        self.jobs = sorted(
            self.iter_jobs(job_csv, ticks_per_second),
            key=lambda item: (item[0].submit_at, item[0].job_id),
        )

    @classmethod
    def iter_jobs(
        cls, job_csv: str | Path, ticks_per_second: int, *, pool: str | None = None,
    ) -> Iterator[tuple[JobSpec, int]]:
        """Stream a selected pool, checking duplicates before any window filter."""
        if not is_exact_int(ticks_per_second) or ticks_per_second <= 0:
            raise DataError("ticks_per_second must be a positive integer")
        seen: set[str] = set()
        with open(job_csv, encoding="utf-8-sig", newline="") as handle:
            for line, row in enumerate(csv.DictReader(handle), start=2):
                if pool is not None and row["gpu_model"].strip() != pool:
                    continue
                spec, duration = cls._parse_row(line, row, seen, ticks_per_second)
                seen.add(spec.job_id)
                yield spec, duration

    @staticmethod
    def _parse_row(
        line: int,
        row: dict[str, Any],
        seen: set[str],
        ticks_per_second: int,
    ) -> tuple[JobSpec, int]:
        try:
            job_id = row["job_name"].strip()
            gpu_model = row["gpu_model"].strip()
            if not job_id or job_id in seen or not gpu_model:
                raise ValueError("Empty/duplicate job_name or empty gpu_model")
            kind = row["job_type"].strip().upper()
            if kind not in ("HP", "SPOT"):
                raise ValueError(f"Unknown job_type: {kind}")
            submit = to_ticks(row["submit_time"], ticks_per_second)
            duration = to_ticks(row["duration"], ticks_per_second)
            workers = parse_number(row["worker_num"])
            if workers != workers.to_integral_value() or workers <= 0:
                raise ValueError("worker_num must be a positive integer")
            gpu_req = parse_number(row["gpu_request"])
            deadline_text = (row.get("hp_deadline_time") or "").strip()
            deadline = (
                to_ticks(deadline_text, ticks_per_second)
                if deadline_text
                else None
            )
            if submit < 0 or duration <= 0 or gpu_req <= 0:
                raise ValueError("Invalid submit_time, duration, or gpu_request")
            spec = JobSpec(
                job_id=job_id,
                organization=(row.get("organization") or "").strip(),
                gpu_model=gpu_model,
                job_type=JobType.HP if kind == "HP" else JobType.SPOT,
                worker_num=int(workers),
                gpu_per_worker=gpu_req,
                submit_at=submit,
                hp_deadline_at=deadline,
            )
            return spec, duration
        except (KeyError, ValueError, InvalidOperation, AttributeError) as exc:
            raise DataError(f"Row {line}: {exc}") from exc


def audit_trace(job_csv: str | Path, ticks_per_second: int = 1) -> dict[str, Any]:
    """Return summary counts of job types and GPU pools in ``job_csv``."""
    store = TraceStore(job_csv, ticks_per_second)
    return {
        "jobs": len(store.jobs),
        "ticks_per_second": ticks_per_second,
        "job_types": dict(Counter(spec.job_type.value for spec, _ in store.jobs)),
        "gpu_models": dict(Counter(spec.gpu_model for spec, _ in store.jobs)),
    }
