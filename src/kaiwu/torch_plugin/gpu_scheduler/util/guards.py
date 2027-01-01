# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Placement predicates and stateful protection windows for each GPU pool."""

from __future__ import annotations

import math
import zlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from .types import (
    ACTIVE_STATUSES,
    JobStatus,
    JobType,
    NodeProfile,
    Pattern,
    PublicSnapshot,
    ReadonlyJob,
    placement_gpu,
)


def huge_spot(job: ReadonlyJob, profile: NodeProfile) -> bool:
    """Return True for waiting partial-GPU Spots with large total demand/width."""
    spec = job.spec
    return (
        spec.job_type == JobType.SPOT
        and job.status == JobStatus.WAITING
        and profile.is_partial(job)
        and (spec.total_demand >= 8 * profile.capacity or spec.worker_num >= 16)
    )


def is_large_spot(snapshot: PublicSnapshot, job: ReadonlyJob) -> bool:
    """Return True for Spots demanding two node equivalents or multiple workers."""
    capacity = float(snapshot.profile(job).capacity)
    return job.spec.worker_num > 1 or float(job.spec.total_demand) >= 2 * capacity


def needs_spot_cooldown(job: ReadonlyJob) -> bool:
    """Return True when a waiting Spot job has at least one prior eviction."""
    return (
        job.spec.job_type == JobType.SPOT
        and job.status == JobStatus.WAITING
        and job.eviction_count >= 1
    )


def needs_low_rollback_witness(
    snapshot: PublicSnapshot,
    job: ReadonlyJob,
    patterns: list[Pattern],
) -> bool:
    """Return True when a whole-node HP job has no completely empty-node pattern."""
    if not patterns or not snapshot.is_whole_worker(job):
        return False
    return not any(
        all(snapshot.nodes[nid].used_capacity == 0 for nid, _ in p.pods)
        for p in patterns
    )


def is_small_waiting_spot(snapshot: PublicSnapshot, job: ReadonlyJob) -> bool:
    """Return True for waiting single-worker Spots smaller than a full node."""
    return (
        job.spec.job_type == JobType.SPOT
        and job.status == JobStatus.WAITING
        and job.spec.gpu_model in snapshot.node_profiles
        and float(job.spec.total_demand) < float(snapshot.profile(job).capacity)
        and int(job.spec.worker_num) == 1
    )


def worker_slots(job: ReadonlyJob, capacities: Mapping[str, Decimal]) -> dict[str, int]:
    """Count complete workers on each usable node, retaining input order."""
    share = job.spec.gpu_per_worker
    return {nid: int(cap // share) for nid, cap in capacities.items() if cap >= share}


def compact_pods(
    job: ReadonlyJob,
    capacities: Mapping[str, Decimal],
    preferred: set[str] | frozenset[str] | tuple[str, ...],
    check: Callable[[], None] | None,
) -> tuple[tuple[str, int], ...]:
    """Use minimum node count, preferring tight fits on ``preferred`` nodes."""
    remaining = job.spec.worker_num
    slots = worker_slots(job, capacities)
    by_size = sorted(slots, key=lambda nid: (-slots[nid], nid))
    total = 0
    width = 0
    for width, nid in enumerate(by_size, 1):
        total += slots[nid]
        if total >= remaining:
            break
    else:
        return ()

    if not preferred:
        order = by_size[:width]
    elif width == 1:
        order = [
            min(
                (nid for nid in slots if slots[nid] >= remaining),
                key=lambda nid: (nid not in preferred, capacities[nid], nid),
            )
        ]
    else:
        order = _pick_preferred_compact_nodes(
            remaining, width, slots, capacities, preferred, by_size, check
        )

    pods: list[tuple[str, int]] = []
    for nid in order:
        take = min(remaining, slots[nid])
        pods.append((nid, take))
        remaining -= take
    return tuple(sorted(pods))


def _pick_preferred_compact_nodes(
    remaining: int,
    width: int,
    slots: dict[str, int],
    capacities: Mapping[str, Decimal],
    preferred: set[str] | frozenset[str] | tuple[str, ...],
    by_size: list[str],
    check: Callable[[], None] | None,
) -> list[str]:
    """Prefer marked nodes while leaving enough slots on the remaining nodes to finish the gang."""
    order: list[str] = []
    reserved = 0
    candidates = sorted(
        slots, key=lambda nid: (nid not in preferred, capacities[nid], nid)
    )
    for places_left in range(width - 1, -1, -1):
        if check is not None:
            check()
        largest = by_size[: places_left + 1]
        largest_total = sum(slots[nid] for nid in largest)
        edge = slots[largest[-1]]
        largest_set = set(largest)
        chosen_nid = next(
            nid
            for nid in candidates
            if reserved
            + slots[nid]
            + largest_total
            - (slots[nid] if nid in largest_set else edge)
            >= remaining
        )
        order.append(chosen_nid)
        candidates.remove(chosen_nid)
        by_size.remove(chosen_nid)
        reserved += slots[chosen_nid]
    return order


def promote_pattern(
    job: ReadonlyJob,
    patterns: list[Pattern],
    pods: tuple[tuple[str, int], ...],
    top_k: int,
) -> list[Pattern]:
    """Promote or inject ``pods`` to the front of ``patterns``."""
    if not pods:
        return patterns
    matching = next((pat for pat in patterns if pat.pods == pods), None)
    if matching is None:
        next_id = max((pat.pattern_id for pat in patterns), default=-1) + 1
        matching = Pattern(job.spec.job_id, next_id, pods)
    ranked = [matching, *(pat for pat in patterns if pat.pods != pods)]
    return ranked[:top_k]


def forward_greedy_nodes(
    empty: list[str],
    occ: dict[str, frozenset[str]],
    worker_num: int,
    cost_fn: Callable[[frozenset[str]], tuple[float, ...]],
    check: Callable[[], None] | None,
) -> tuple[list[str], set[str]]:
    """Greedily choose nodes by marginal victim cost, breaking ties by ID."""
    selected, remaining, evicted = list(empty), dict(occ), set()
    while len(selected) < worker_num:
        if check is not None:
            check()
        nid = min(
            remaining, key=lambda node: (*cost_fn(remaining[node] - evicted), node)
        )
        selected.append(nid)
        evicted.update(remaining.pop(nid))
    return selected, evicted


def min_victims_on_node(
    snapshot: PublicSnapshot,
    node_id: str,
    deficit: Decimal,
) -> tuple[int, int, float]:
    """Return minimal ``(large_count, total_count, redo_cost)`` to free ``deficit``."""
    if deficit <= 0:
        return 0, 0, 0.0
    spots: list[tuple[bool, Decimal, float, str]] = []
    node = snapshot.nodes[node_id]
    for tid, entry in node.placements.items():
        job = snapshot.jobs[tid]
        if job.spec.job_type != JobType.SPOT or job.status not in ACTIVE_STATUSES:
            continue
        gpus = placement_gpu(entry)
        redo = float(job.spec.total_demand) * float(job.unsaved_progress)
        large = is_large_spot(snapshot, job)
        spots.append((large, gpus, redo, tid))
    spots.sort(key=lambda item: (item[0], -float(item[1]), item[2], item[3]))
    freed_gpus = Decimal("0")
    victim_count = 0
    large_count = 0
    cost = 0.0
    for large, gpus, redo, _ in spots:
        freed_gpus += gpus
        victim_count += 1
        if large:
            large_count += 1
        cost += redo
        if freed_gpus >= deficit:
            break
    return large_count, victim_count, cost


def whole_node_rollback_costs(
    snapshot: PublicSnapshot,
    job: ReadonlyJob,
    patterns: Sequence[Pattern],
    nodes: Mapping[str, frozenset[str]],
    objective: Any,
) -> dict[str, float] | None:
    """Return per-victim rollback costs when whole-node swapping applies."""
    if len(nodes) <= job.spec.worker_num or any(
        nid not in nodes for p in patterns for nid, _ in p.pods
    ):
        return None
    all_victims = set().union(*nodes.values())
    return {tid: objective.eviction_cost(snapshot.jobs[tid]) for tid in all_victims}

# These are empirical policy thresholds. Durations use seconds before conversion
# to ticks. Worker and node counts refer to each GPU model's full-size nodes.
# Waiting HP gets a short reservation when a small release would let it start.
_WAIT_HP_MIN_W = 8
_WAIT_HP_MIN_K_RELEASE = 1
_WAIT_HP_MAX_K_RELEASE = 10
_WAIT_HP_WINDOW_S = 60
_WAIT_HP_RELEASE_MIN_JUMP = 16
_WAIT_HP_RELEASE_MAX_K = 24
_WAIT_HP_RELEASE_WINDOW_S = 90

# Small Spot backoff spreads retries after a burst. The queue cap limits deferral.
_SMALL_TAU_F_S = 1800
_SMALL_FAIR_Q_CAP_S = 7200
_MIN_HALF_SLOTS = 1
_SMALL_SHOCK_WINDOW_S = 1800
_SMALL_SHOCK_MIN_EVICTS = 4
_SHOCK_MIN_HALF_SLOTS = 2
_SMALL_SHOCK_MAX_EMPTY_WHOLE = 24
_SMALL_REPEAT_BACKOFF_BASE_S = 600
_SMALL_REPEAT_BACKOFF_JITTER_S = 600

# After large HP releases, delay re-entry to avoid replacing the evicted gangs
# immediately. The whole-node storm counter has a separate observation window.
_REENTRY_MIN_HP_W = 64
_REENTRY_HOLD_S = 1800
_REENTRY_FAIR_Q_CAP_S = 14400
_LARGE_SHOCK_WINDOW_S = 3600
_LARGE_SHOCK_MIN_EVICTS = 2
_LARGE_SHOCK_QUIET_S = 3600
_LARGE_SHOCK_MAX_EMPTY_WHOLE = 32
_LARGE_SHOCK_FAIR_Q_CAP_S = 28800
_WHOLE_STORM_WINDOW_S = 5400
_WHOLE_STORM_MIN_EVICTS = 6
_WHOLE_STORM_QUIET_S = 3600
_WHOLE_STORM_REL_HOLD_S = 3000
_WHOLE_STORM_JITTER_S = 300
_WHOLE_STORM_MAX_EMPTY_WHOLE = 48
_WHOLE_STORM_MAX_EP_S = 7200


def _int_map(state: Mapping[str, Any], key: str) -> dict[str, int]:
    """Restore a checkpoint mapping with string keys and integer values."""
    return {str(k): int(v) for k, v in dict(state.get(key, {})).items()}


def _eviction_history(state: Mapping[str, Any], key: str) -> dict[str, deque[tuple[int, int]]]:
    """Rebuild per-pool queues of eviction ticks and count increments."""
    return {
        str(pool): deque((int(t), int(increment)) for t, increment in items)
        for pool, items in dict(state.get(key, {})).items()
    }


def _restore_stats(stats: dict[str, int], state: Mapping[str, Any]) -> None:
    """Restore counters recognized by the current guard."""
    for key, val in dict(state.get("stats", {})).items():
        if key in stats:
            stats[key] = int(val)


def _expire_evictions(store: dict[str, deque[tuple[int, int]]], cutoff: int) -> None:
    """All Spot burst windows exclude events exactly at the left boundary."""
    for history in store.values():
        while history and history[0][0] <= cutoff:
            history.popleft()


def _track_evictions(
    job: ReadonlyJob,
    at: int,
    previous: dict[str, int],
    recent: dict[str, deque[tuple[int, int]]],
    last: dict[str, int] | None = None,
) -> None:
    """Count increments since observation, excluding a job's pre-existing history."""
    tid, pool = job.spec.job_id, job.spec.gpu_model
    count = int(job.eviction_count)
    delta = count - previous.get(tid, count)
    previous[tid] = count
    if delta > 0:
        recent.setdefault(pool, deque()).append((at, delta))
        if last is not None:
            last[pool] = at


def _burst(history: Sequence[tuple[int, int]], threshold: int) -> bool:
    """Observation already expired old events. Stop as soon as the threshold is met."""
    for _, count in reversed(history):
        threshold -= count
        if threshold <= 0:
            return True
    return False


def _active_until(start: int | None, now: int, duration: int) -> int | None:
    """Return the exclusive deadline only while the window is active."""
    if start is not None and start <= now < start + duration:
        return start + duration
    return None


class WaitingHPProtectGuard:
    """Short-term non-HP whole-node protection for ready waiting whole-node HPs."""

    def __init__(self, *, tps: int = 1) -> None:
        """Initialize the waiting HP guard and convert windows to ticks."""
        self.window_ticks = int(_WAIT_HP_WINDOW_S * tps)
        self.release_window_ticks = int(_WAIT_HP_RELEASE_WINDOW_S * tps)
        self.first_trigger_at: dict[str, int] = {}
        self.prev_hp_free_nodes: dict[str, int] = {}
        self.release_window_until: dict[str, int] = {}
        self.release_waiting_hps: dict[str, set[str]] = {}
        self.last_at: int | None = None
        self.last_active_models: frozenset[str] = frozenset()
        self.last_earliest_expiry: int | None = None
        self.stats: dict[str, int] = {
            "windows_started": 0,
            "release_windows_started": 0,
            "active_rounds": 0,
            "spot_filtered_calls": 0,
        }

    def export_state(self) -> dict[str, Any]:
        """Export JSON-serializable causal state for checkpointing."""
        return {
            "first_trigger_at": dict(self.first_trigger_at),
            # Public state stores counts per model, independent of node width.
            "prev_hp_free_nodes": dict(self.prev_hp_free_nodes),
            "release_window_until": dict(self.release_window_until),
            "release_waiting_hps": {
                pool: sorted(ids) for pool, ids in self.release_waiting_hps.items()
            },
            "last_at": self.last_at,
            "last_active_models": sorted(self.last_active_models),
            "last_earliest_expiry": self.last_earliest_expiry,
            "stats": dict(self.stats),
        }

    def import_state(self, state: Mapping[str, Any] | None) -> None:
        """Restore causal state from ``export_state()``."""
        if not state:
            return
        self.first_trigger_at = _int_map(state, "first_trigger_at")
        # Accept checkpoints written before per-model whole-node sizes were supported.
        key = "prev_hp_free_nodes" if "prev_hp_free_nodes" in state else "prev_no_hp_8"
        self.prev_hp_free_nodes = _int_map(state, key)
        self.release_window_until = _int_map(state, "release_window_until")
        self.release_waiting_hps = {
            str(k): set(v)
            for k, v in dict(state.get("release_waiting_hps", {})).items()
        }
        last_at = state.get("last_at")
        self.last_at = None if last_at is None else int(last_at)
        self.last_active_models = frozenset(state.get("last_active_models", ()))
        exp = state.get("last_earliest_expiry")
        self.last_earliest_expiry = None if exp is None else int(exp)
        _restore_stats(self.stats, state)

    def observe(self, snapshot: PublicSnapshot) -> frozenset[str]:
        """Update waiting HP protection windows and return the protected GPU models.

        Reuse the cached result for repeated observations at the same tick. For each
        eligible whole-node HP gang, compare its worker count with full-size nodes that
        have no HP occupants, including nodes used by Spot jobs.

        Start a bounded window when the shortfall falls within the configured range.
        Track release windows separately and cache the earliest expiry so the scheduler
        can wake when protection changes.
        """
        at = int(snapshot.at)
        if self.last_at == at:
            return self.last_active_models
        waiting = {
            tid: job for tid, job in snapshot.jobs.items() if job.status == JobStatus.WAITING
        }
        for tid in self.first_trigger_at.keys() - waiting.keys():
            del self.first_trigger_at[tid]

        free = {pool: usage.hp_free for pool, usage in snapshot.pool_usage.items()}
        released = {
            pool for pool, count in free.items()
            if count - self.prev_hp_free_nodes.get(pool, count) >= _WAIT_HP_RELEASE_MIN_JUMP
        }
        matches: dict[str, set[str]] = {}
        deadlines: dict[str, int] = {}
        for tid, job in waiting.items():
            spec = job.spec
            if (
                spec.job_type != JobType.HP or spec.worker_num < _WAIT_HP_MIN_W
                or max(spec.submit_at, job.eligible_at) > at or not snapshot.is_whole_worker(job)
            ):
                continue
            pool = spec.gpu_model
            missing = spec.worker_num - free[pool]
            if pool in released and missing <= _WAIT_HP_RELEASE_MAX_K:
                matches.setdefault(pool, set()).add(tid)
            if _WAIT_HP_MIN_K_RELEASE <= missing <= _WAIT_HP_MAX_K_RELEASE:
                if tid not in self.first_trigger_at:
                    self.first_trigger_at[tid] = at
                    self.stats["windows_started"] += 1
                end = self.first_trigger_at[tid] + self.window_ticks
                if at < end:
                    deadlines[pool] = min(deadlines.get(pool, end), end)

        # A new release replaces the old cohort. Otherwise the first departure
        # ends the entire cohort's protection, even when other jobs still wait.
        self.release_waiting_hps.update(matches)
        self.stats["release_windows_started"] += len(matches)
        for pool in matches:
            self.release_window_until[pool] = at + self.release_window_ticks
        for pool, tracked in list(self.release_waiting_hps.items()):
            end = self.release_window_until.get(pool, 0)
            if at >= end or not tracked.issubset(waiting):
                del self.release_waiting_hps[pool]
                self.release_window_until.pop(pool, None)
            elif tracked:
                deadlines[pool] = min(deadlines.get(pool, end), end)

        self.prev_hp_free_nodes = free
        self.last_at = at
        self.last_active_models = frozenset(deadlines)
        self.last_earliest_expiry = min(deadlines.values(), default=None)
        if deadlines:
            self.stats["active_rounds"] += 1
        return self.last_active_models

    def spot_blocked_on_no_hp(
        self, snapshot: PublicSnapshot, job: ReadonlyJob
    ) -> bool:
        """Return True when new Spots must avoid HP-free nodes for ``job``'s pool."""
        if job.spec.job_type != JobType.SPOT or job.status != JobStatus.WAITING:
            return False
        return job.spec.gpu_model in self.observe(snapshot)


class SmallSpotAdmissionGuard:
    """Congestion and eviction-shock guard for single-worker partial Spots."""

    def __init__(self, *, max_empty_ratio: float = 0.15, tps: int = 1) -> None:
        """Set up small Spot deferral thresholds and per-model eviction history."""
        if not 0 < max_empty_ratio <= 1:
            raise ValueError("max_empty_ratio must be in (0, 1]")
        self.max_empty_ratio = max_empty_ratio
        self.tau_f_ticks = int(_SMALL_TAU_F_S * tps)
        self.fair_q_cap_ticks = int(_SMALL_FAIR_Q_CAP_S * tps)
        self.shock_window_ticks = int(_SMALL_SHOCK_WINDOW_S * tps)
        self.repeat_backoff_base_ticks = int(_SMALL_REPEAT_BACKOFF_BASE_S * tps)
        self.repeat_backoff_jitter_ticks = max(1, int(_SMALL_REPEAT_BACKOFF_JITTER_S * tps))

        self._last_at: int | None = None
        self._last_revision: int | None = None
        self._prev_small_v: dict[str, int] = {}
        self._recent_small_evicts: dict[str, deque[tuple[int, int]]] = {}
        self.stats: dict[str, int] = {
            "congestion_deferred_checks": 0,
            "congestion_empty_bypassed": 0,
            "shock_deferred_first_time": 0,
            "shock_deferred_repeat": 0,
        }

    def export_state(self) -> dict[str, Any]:
        """Export JSON-serializable causal state for checkpointing."""
        return {
            "prev_small_v": dict(self._prev_small_v),
            "recent_small_evicts": {
                pool: [list(pair) for pair in history]
                for pool, history in self._recent_small_evicts.items()
            },
            "stats": dict(self.stats),
        }

    def import_state(self, state: Mapping[str, Any] | None) -> None:
        """Restore causal state from ``export_state()``."""
        if not state:
            return
        self._prev_small_v = _int_map(state, "prev_small_v")
        self._recent_small_evicts = _eviction_history(state, "recent_small_evicts")
        _restore_stats(self.stats, state)
        self._last_at = None

    def observe(self, snapshot: PublicSnapshot) -> None:
        """Refresh eviction history once per snapshot revision."""
        at = int(snapshot.at)
        if self._last_at == at and self._last_revision == snapshot.structural_revision:
            return
        _expire_evictions(self._recent_small_evicts, at - self.shock_window_ticks)
        for job in snapshot.jobs.values():
            if (
                job.spec.job_type != JobType.SPOT
                or job.spec.gpu_model not in snapshot.node_profiles
                or float(job.spec.total_demand) >= float(snapshot.profile(job).capacity)
                or int(job.spec.worker_num) != 1
            ):
                continue
            _track_evictions(job, at, self._prev_small_v, self._recent_small_evicts)
        self._last_revision = snapshot.structural_revision
        self._last_at = at

    def defer_until(
        self, snapshot: PublicSnapshot, job: ReadonlyJob, *, count: bool = False
    ) -> int | None:
        """Check congestion before shock backoff. Deadline probes never count a deferral."""
        if not is_small_waiting_spot(snapshot, job):
            return None
        self.observe(snapshot)
        at = snapshot.at
        queued = max(job.spec.submit_at, job.eligible_at)
        wait_left = self.fair_q_cap_ticks - job.wait_ticks
        if queued > at or wait_left <= 0:
            return None
        pool = job.spec.gpu_model
        usage = snapshot.pool_usage[pool]
        empty = len(usage.empty_nodes)
        if job.eviction_count:
            jitter = zlib.crc32(str(job.spec.job_id).encode()) % self.repeat_backoff_jitter_ticks
            end = queued + self.repeat_backoff_base_ticks + jitter
            counter = "shock_deferred_repeat"
        else:
            end = queued + self.tau_f_ticks
            counter = "shock_deferred_first_time"
        if at >= end:
            return None
        deadline = min(end, at + wait_left)
        if (
            not job.eviction_count and usage.half_slots < _MIN_HALF_SLOTS
            and usage.free_on_hp < 2 * snapshot.profile(job).capacity
        ):
            if empty < math.ceil(self.max_empty_ratio * usage.full_nodes):
                if count:
                    self.stats["congestion_deferred_checks"] += 1
                return deadline
            if count:
                self.stats["congestion_empty_bypassed"] += 1
        scarce = usage.half_slots < _SHOCK_MIN_HALF_SLOTS or empty < _SMALL_SHOCK_MAX_EMPTY_WHOLE
        history = self._recent_small_evicts.get(pool, ())
        if not scarce or not _burst(history, _SMALL_SHOCK_MIN_EVICTS):
            return None
        if count:
            self.stats[counter] += 1
        return deadline

    def spot_deferred(self, snapshot: PublicSnapshot, job: ReadonlyJob) -> bool:
        """Record the admission check without counting expiry probes."""
        return self.defer_until(snapshot, job, count=True) is not None


class StormGuard:
    """Re-entry and eviction-storm guards for large and single-node whole Spots."""

    def __init__(self, *, tps: int = 1) -> None:
        """Initialize reentry and eviction storm windows in scheduler ticks."""
        self.hold_ticks = int(_REENTRY_HOLD_S * tps)
        self.fair_q_cap_ticks = int(_REENTRY_FAIR_Q_CAP_S * tps)
        self.large_shock_window_ticks = int(_LARGE_SHOCK_WINDOW_S * tps)
        self.large_shock_quiet_ticks = int(_LARGE_SHOCK_QUIET_S * tps)
        self.large_shock_fair_q_cap_ticks = int(_LARGE_SHOCK_FAIR_Q_CAP_S * tps)
        self.whole_storm_window_ticks = int(_WHOLE_STORM_WINDOW_S * tps)
        self.whole_storm_quiet_ticks = int(_WHOLE_STORM_QUIET_S * tps)
        self.whole_storm_rel_hold_ticks = int(_WHOLE_STORM_REL_HOLD_S * tps)
        self.whole_storm_jitter_ticks = max(1, int(_WHOLE_STORM_JITTER_S * tps))
        self.whole_storm_max_ep_ticks = int(_WHOLE_STORM_MAX_EP_S * tps)

        self.prev_mega_hps: dict[str, tuple[str, int]] = {}
        self.last_release: dict[str, tuple[int, int]] = {}
        self.empty_by_model: dict[str, int] = {}
        self.prev_large_v: dict[str, int] = {}
        self.recent_large_evicts: dict[str, deque[tuple[int, int]]] = {}
        self.last_large_evict_at: dict[str, int] = {}
        self.prev_whole_v: dict[str, int] = {}
        self.recent_whole_evicts: dict[str, deque[tuple[int, int]]] = {}
        self.last_whole_evict_at: dict[str, int] = {}
        self.last_at: int | None = None
        self.stats: dict[str, int] = {
            "releases_seen": 0,
            "reentry_deferred_checks": 0,
            "large_shock_deferred_checks": 0,
            "whole_storm_deferred_checks": 0,
        }

    def export_state(self) -> dict[str, Any]:
        """Export JSON-serializable causal state for checkpointing."""
        return {
            "prev_mega_hps": {
                tid: [pool, worker_count]
                for tid, (pool, worker_count) in self.prev_mega_hps.items()
            },
            "last_release": {
                pool: [tick, w_rel] for pool, (tick, w_rel) in self.last_release.items()
            },
            "prev_large_v": dict(self.prev_large_v),
            "recent_large_evicts": {
                pool: [list(pair) for pair in history]
                for pool, history in self.recent_large_evicts.items()
            },
            "last_large_evict_at": dict(self.last_large_evict_at),
            "prev_whole_v": dict(self.prev_whole_v),
            "recent_whole_evicts": {
                pool: [list(pair) for pair in history]
                for pool, history in self.recent_whole_evicts.items()
            },
            "last_whole_evict_at": dict(self.last_whole_evict_at),
            "last_at": self.last_at,
            "stats": dict(self.stats),
        }

    def import_state(self, state: Mapping[str, Any] | None) -> None:
        """Restore causal state previously returned by ``export_state()``."""
        if not state:
            return
        self.prev_mega_hps = {
            str(tid): (str(pair[0]), int(pair[1]))
            for tid, pair in dict(state.get("prev_mega_hps", {})).items()
        }
        self.last_release = {
            str(pool): (int(pair[0]), int(pair[1]))
            for pool, pair in dict(state.get("last_release", {})).items()
        }
        self.prev_large_v = _int_map(state, "prev_large_v")
        self.recent_large_evicts = _eviction_history(state, "recent_large_evicts")
        self.last_large_evict_at = _int_map(state, "last_large_evict_at")
        self.prev_whole_v = _int_map(state, "prev_whole_v")
        self.recent_whole_evicts = _eviction_history(state, "recent_whole_evicts")
        self.last_whole_evict_at = _int_map(state, "last_whole_evict_at")
        last_at = state.get("last_at")
        self.last_at = None if last_at is None else int(last_at)
        _restore_stats(self.stats, state)

    def observe(self, snapshot: PublicSnapshot) -> None:
        """Update mega-HP releases and rolling eviction counters from ``snapshot``."""
        at = int(snapshot.at)
        if self.last_at == at:
            return
        _expire_evictions(self.recent_large_evicts, at - self.large_shock_window_ticks)
        _expire_evictions(self.recent_whole_evicts, at - self.whole_storm_window_ticks)
        active_large_hps = self._scan_jobs_for_storm_state(snapshot, at)
        if self.last_at is not None:
            for tid, (pool, worker_count) in self.prev_mega_hps.items():
                if tid not in active_large_hps:
                    prev = self.last_release.get(pool)
                    if prev is not None and prev[0] == at:
                        self.last_release[pool] = (at, max(prev[1], worker_count))
                    else:
                        self.last_release[pool] = (at, worker_count)
                    self.stats["releases_seen"] += 1

        self.prev_mega_hps = active_large_hps
        self.empty_by_model = {
            pool: len(usage.empty_nodes) for pool, usage in snapshot.pool_usage.items()
        }
        self.last_at = at

    def _scan_jobs_for_storm_state(
        self, snapshot: PublicSnapshot, at: int
    ) -> dict[str, tuple[str, int]]:
        """Track large active HP jobs and update the per-pool storm observations."""
        active_large_hps: dict[str, tuple[str, int]] = {}
        for tid, job in snapshot.jobs.items():
            if (
                job.spec.job_type == JobType.HP
                and job.status in ACTIVE_STATUSES
                and snapshot.is_whole_worker(job)
                and int(job.spec.worker_num) >= _REENTRY_MIN_HP_W
            ):
                active_large_hps[tid] = (job.spec.gpu_model, int(job.spec.worker_num))
            elif job.spec.job_type == JobType.SPOT and job.spec.gpu_model in snapshot.node_profiles:
                capacity = float(snapshot.profile(job).capacity)
                if float(job.spec.total_demand) >= 2 * capacity:
                    _track_evictions(
                        job, at, self.prev_large_v, self.recent_large_evicts,
                        self.last_large_evict_at,
                    )
                if float(job.spec.gpu_per_worker) == capacity and job.spec.worker_num == 1:
                    _track_evictions(
                        job, at, self.prev_whole_v, self.recent_whole_evicts,
                        self.last_whole_evict_at,
                    )
        return active_large_hps

    def _large_deadline(
        self, job: ReadonlyJob, at: int, capacity: float, empty: int, count: bool
    ) -> int | None:
        """Prefer the HP release hold, then check the longer large-Spot shock window."""
        pool = job.spec.gpu_model
        release, width = self.last_release.get(pool, (None, 0))
        left = self.fair_q_cap_ticks - job.wait_ticks
        hold = _active_until(release, at, self.hold_ticks)
        if hold is not None and left > 0:
            per_node = max(1, int(capacity // float(job.spec.gpu_per_worker)))
            if empty - math.ceil(job.spec.worker_num / per_node) < width:
                if count:
                    self.stats["reentry_deferred_checks"] += 1
                return min(hold, at + left)

        left = self.large_shock_fair_q_cap_ticks - job.wait_ticks
        if left <= 0 or empty >= _LARGE_SHOCK_MAX_EMPTY_WHOLE:
            return None
        history = self.recent_large_evicts.get(pool, ())
        if not _burst(history, _LARGE_SHOCK_MIN_EVICTS):
            return None
        end = _active_until(
            self.last_large_evict_at.get(pool), at, self.large_shock_quiet_ticks
        )
        if end is None:
            return None
        if count:
            self.stats["large_shock_deferred_checks"] += 1
        return min(end, at + left)

    def defer_until(
        self, snapshot: PublicSnapshot, job: ReadonlyJob, *, count: bool = False
    ) -> int | None:
        """Apply one guard to an evicted Spot. Re-entry takes precedence over large shocks."""
        self.observe(snapshot)
        if not needs_spot_cooldown(job):
            return None
        at = snapshot.at
        queued = max(job.spec.submit_at, job.eligible_at)
        pool = job.spec.gpu_model
        if queued > at or pool not in snapshot.node_profiles:
            return None
        capacity = float(snapshot.profile(job).capacity)
        empty = self.empty_by_model.get(pool, 0)
        if float(job.spec.total_demand) >= 2 * capacity:
            return self._large_deadline(job, at, capacity, empty, count)

        # Whole-node retries use time since requeue, independent of accumulated wait.
        if (
            job.spec.worker_num != 1 or float(job.spec.gpu_per_worker) != capacity
            or at - queued >= self.whole_storm_max_ep_ticks
            or empty >= _WHOLE_STORM_MAX_EMPTY_WHOLE
            or not _burst(self.recent_whole_evicts.get(pool, ()), _WHOLE_STORM_MIN_EVICTS)
        ):
            return None
        jitter = zlib.crc32(str(job.spec.job_id).encode()) % self.whole_storm_jitter_ticks
        release, _ = self.last_release.get(pool, (None, 0))
        end = _active_until(release, at, self.whole_storm_rel_hold_ticks + jitter)
        if end is None:
            end = _active_until(
                self.last_whole_evict_at.get(pool), at, self.whole_storm_quiet_ticks + jitter
            )
        if end is None:
            return None
        if count:
            self.stats["whole_storm_deferred_checks"] += 1
        return min(end, queued + self.whole_storm_max_ep_ticks)

    def spot_deferred(self, snapshot: PublicSnapshot, job: ReadonlyJob) -> bool:
        """Record one admission check for a retrying Spot."""
        return self.defer_until(snapshot, job, count=True) is not None
