# SPDX-License-Identifier: Apache-2.0
"""Select one GPU pool and restore the optional opening snapshot."""
from __future__ import annotations

from dataclasses import dataclass

from kaiwu.torch_plugin.gpu_scheduler import JobType
from .engine import SimulationEngine, from_opening
from .trace_parser import TraceStore, load_nodes


@dataclass(frozen=True)
class Window:
    """All boundaries are original trace ticks; the right endpoint is excluded."""
    start: int
    end: int
    tail_end: int
    warmup_spot: bool = False
    pool: str = 'A100-SXM4-80GB'
    checkpoint_ticks: int = 86400
    hold_retry_ticks: int = 60

    def __post_init__(self):
        if not (0 <= self.start < self.end <= self.tail_end):
            raise ValueError('Require 0 <= start < end <= tail_end')
        if self.checkpoint_ticks <= 0 or self.hold_retry_ticks <= 0:
            raise ValueError('checkpoint_ticks and hold_retry_ticks must be positive')


def load_window(nodes_csv, jobs_csv, window, tps, opening=None):
    """Retain background HP from tick zero and in-window HP/Spot arrivals."""
    nodes = {n: v for n, v in load_nodes(nodes_csv).items() if v.gpu_model == window.pool}
    if not nodes:
        raise ValueError('Selected GPU pool has no nodes')
    arrivals, slots_by_gpu = [], {}
    for spec, duration in TraceStore.iter_jobs(jobs_csv, tps, pool=window.pool):
        if spec.submit_at >= window.end:
            continue
        if spec.submit_at < window.start:
            if opening is not None and spec.job_id not in opening["jobs"]:
                continue
            if spec.job_type == JobType.SPOT and not window.warmup_spot:
                continue
        share = spec.gpu_per_worker
        if share not in slots_by_gpu:
            slots_by_gpu[share] = sum(int(n.capacity // share) for n in nodes.values())
        if slots_by_gpu[share] < spec.worker_num:
            raise ValueError(f"Statically unserviceable gang: {spec.job_id}")
        arrivals.append((spec, duration))
    arrivals.sort(key=lambda pair: (pair[0].submit_at, pair[0].job_id))
    if not arrivals:
        raise ValueError('No selected tasks')
    return nodes, arrivals


def initial_engine(nodes_csv, jobs_csv, window, sim, opening=None):
    nodes, arrivals = load_window(nodes_csv, jobs_csv, window, sim.ticks_per_second, opening)
    if opening is not None:
        return from_opening(nodes, arrivals, sim, opening, window.start)
    engine = SimulationEngine(nodes, arrivals, sim)
    engine.advance_to(0)
    return engine
