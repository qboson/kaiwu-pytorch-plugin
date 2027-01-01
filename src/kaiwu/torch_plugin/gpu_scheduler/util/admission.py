# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Stateful admission, capacity masks and protected candidates."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from math import ceil, exp, log
from typing import Any

from ..config import GuardrailConfig
from .guards import (
    SmallSpotAdmissionGuard,
    StormGuard,
    WaitingHPProtectGuard,
    compact_pods,
    huge_spot,
    is_small_waiting_spot,
    needs_spot_cooldown,
    promote_pattern,
)
from .patterns import small_hp_pattern_metrics
from .types import ACTIVE_STATUSES, JobStatus, JobType, Pattern, PublicSnapshot, ReadonlyJob


_Guard = WaitingHPProtectGuard | SmallSpotAdmissionGuard | StormGuard
_HEADROOM_MAX_GPUS = 256.0
_EMPTY_PROTECT_THRESHOLD = 32

_ACTIVE: ContextVar[AdmissionPolicy | None] = ContextVar(
    "gpu_admission_policy", default=None
)


def current_policy() -> AdmissionPolicy | None:
    """Return the admission policy active in this synchronous call, if any."""
    return _ACTIVE.get()


class AdmissionPolicy:
    """Own dynamic headroom, collective reserve, HP witness, and storm guards."""

    last_at: int | None
    hp_ema: dict[str, float]
    previous_evictions: dict[str, int]
    evictions: dict[str, deque[int]]
    pools: dict[str, dict[str, Any]]
    protected: set[str]
    strict_protected: set[str]
    relax_ids: set[str]
    planned: dict[str, tuple[tuple[str, int], ...]]
    chosen: dict[str, tuple[tuple[str, int], ...]]
    snapshot: PublicSnapshot | None

    def __init__(
        self,
        guardrails: GuardrailConfig | None = None,
        *,
        ticks_per_second: int = 1,
    ) -> None:
        """Set up the admission gates and initialize history for a new scheduling episode."""
        self.tps = int(ticks_per_second)
        self.guardrails = guardrails or GuardrailConfig()
        if not self.guardrails.enabled:
            raise ValueError("Disabled guardrails require no admission policy")
        self.age_ticks = ceil(self.guardrails.aged_whole_spot_min_wait_s * self.tps)
        self.reset()

    def reset(self) -> None:
        """Clear all causal history to begin a fresh cluster scheduling episode."""
        self.last_at = None
        self.hp_ema = {}
        self.previous_evictions = {}
        self.evictions = defaultdict(deque)
        self.pools = {}
        self.protected = set()
        self.strict_protected = set()
        self.relax_ids = set()
        self.planned = {}
        self.chosen = {}
        self.snapshot = None
        self.stats = {
            "safe_small_promotions": 0,
            "safe_whole_promotions": 0,
            "aligned_hold_certificates": 0,
        }
        self.waiting_hp_guard = WaitingHPProtectGuard(tps=self.tps)
        self.small_spot_guard = SmallSpotAdmissionGuard(
            max_empty_ratio=self.guardrails.small_spot_max_empty_ratio, tps=self.tps
        )
        self.storm_guard = StormGuard(tps=self.tps)

    def _guards(self) -> tuple[tuple[str, _Guard], ...]:
        """Keep checkpoint names and observation order in one place."""
        return (
            ("waiting_hp_guard", self.waiting_hp_guard),
            ("small_spot_guard", self.small_spot_guard),
            ("storm_guard", self.storm_guard),
        )

    def export_state(self) -> dict[str, Any]:
        """Export JSON-serializable causal state for checkpointing and resume."""
        state: dict[str, Any] = {
            "tps": self.tps,
            "age_ticks": self.age_ticks,
            "last_at": self.last_at,
            "hp_ema": dict(self.hp_ema),
            "previous_evictions": dict(self.previous_evictions),
            "evictions": {pool: list(history) for pool, history in self.evictions.items()},
            "stats": dict(self.stats),
        }
        for name, guard in self._guards():
            state[name] = guard.export_state()
        return state

    def import_state(self, state: Mapping[str, Any] | None) -> None:
        """Restore causal state previously produced by ``export_state()``."""
        if not state:
            return
        last_at = state.get("last_at")
        self.last_at = None if last_at is None else int(last_at)
        self.hp_ema = {
            str(k): float(v) for k, v in dict(state.get("hp_ema", {})).items()
        }
        self.previous_evictions = {
            str(k): int(v)
            for k, v in dict(state.get("previous_evictions", {})).items()
        }
        self.evictions = defaultdict(
            deque,
            {
                str(pool): deque(int(t) for t in items)
                for pool, items in dict(state.get("evictions", {})).items()
            },
        )
        for key, val in dict(state.get("stats", {})).items():
            if key in self.stats:
                self.stats[key] = int(val)
        for name, guard in self._guards():
            guard.import_state(state.get(name))

    @contextmanager
    def activate(self, snapshot: PublicSnapshot) -> Iterator[None]:
        """Observe ``snapshot`` once and scope all gates to this instance."""
        self.observe(snapshot)
        token = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(token)
            self.snapshot = None

    def observe(self, snapshot: PublicSnapshot) -> None:
        """Update causal history, dynamic headroom, reserves, and sub-guards."""
        at = snapshot.at
        if self.last_at is not None and at < self.last_at:
            raise ValueError("Admission clock moved backwards")
        elapsed = 0.0 if self.last_at is None else (at - self.last_at) / self.tps
        self.snapshot = snapshot
        hp_demand: dict[str, float] = defaultdict(int)
        waiting_whole: set[str] = set()
        ready: list[ReadonlyJob] = []
        for tid, job in snapshot.jobs.items():
            pool = job.spec.gpu_model
            if job.spec.job_type == JobType.SPOT:
                old = self.previous_evictions.get(tid, job.eviction_count)
                self.evictions[pool].extend([at] * max(0, job.eviction_count - old))
                self.previous_evictions[tid] = job.eviction_count
            elif job.status in ACTIVE_STATUSES:
                hp_demand[pool] += float(job.spec.total_demand)
            elif job.status == JobStatus.WAITING and job.spec.submit_at <= at:
                # Submitted whole-node HPs block new whole Spots even before eligibility.
                if snapshot.is_whole_worker(job):
                    waiting_whole.add(pool)
                if job.eligible_at <= at:
                    ready.append(job)
        self.pools = {}
        for pool in sorted(snapshot.node_profiles):
            self._observe_pool(snapshot, pool, hp_demand[pool], pool in waiting_whole, elapsed)
        self.last_at = at
        for _, guard in self._guards():
            guard.observe(snapshot)
        self._reserve(snapshot, bool(ready))
        self._plan_hp(snapshot, ready)

    def _observe_pool(
        self, snapshot: PublicSnapshot, pool: str, hp_used: float,
        waiting_whole_hp: bool, elapsed: float,
    ) -> None:
        """Update the 900-second HP average and inclusive 60/300-second eviction counts."""
        at = snapshot.at
        profile = snapshot.node_profiles[pool]
        nodes = {n: v for n, v in snapshot.nodes.items() if v.spec.gpu_model == pool}
        mean = self.hp_ema.get(pool, hp_used)
        if self.last_at != at and pool in self.hp_ema:
            alpha = 1.0 - exp(-elapsed / 900.0)
            mean = (1.0 - alpha) * mean + alpha * hp_used
        self.hp_ema[pool] = mean
        history = self.evictions[pool]
        while history and at - history[0] > 300 * self.tps:
            history.popleft()
        fragments = {
            n: v.free_capacity
            for n, v in nodes.items()
            if 0 < v.used_capacity < v.spec.capacity and n not in snapshot.hp_nodes
        }
        usage = snapshot.pool_usage[pool]
        headroom = min(
            _HEADROOM_MAX_GPUS,
            self.guardrails.headroom_base_gpus
            + 0.5 * max(0.0, hp_used - mean)
            + 16.0 * min(len(history), 12),
        )
        self.pools[pool] = {
            "free": sum(float(v.free_capacity) for v in nodes.values()),
            "hp_used": hp_used,
            "headroom": headroom,
            "recent": sum(at - tick <= 60 * self.tps for tick in history),
            "evict_count_300": len(history),
            "fragments": fragments,
            "no_hp": usage.hp_free,
            "empty_count": len(usage.empty_nodes),
            "profile": profile,
            "waiting_whole_hp": waiting_whole_hp,
        }

    def cooldown(self, job: ReadonlyJob) -> int:
        """Return earliest eligible tick applying usable-free release."""
        if not needs_spot_cooldown(job):
            return job.eligible_at
        state = self.pools.get(job.spec.gpu_model)
        if state is None:
            return job.eligible_at
        # The strict reserve is the first K empty full-size nodes in this pool.
        strict_in_pool = (
            min(state["empty_count"], self.guardrails.clean_node_reserve)
            if self.snapshot is not None else len(self.strict_protected)
        )
        usable = state["free"] - float(state["profile"].capacity) * strict_in_pool
        if (
            job.eviction_count == 1
            and state["recent"] == 0
            and usable >= max(128.0, state["headroom"] + 64.0)
        ):
            return job.eligible_at
        maximum = 600 if job.wait_ticks >= 5400 * self.tps else 1800
        seconds = min(60 * (1 << min(job.eviction_count - 1, 4)), maximum)
        return job.eligible_at + seconds * self.tps

    def requires_fragments(self, job: ReadonlyJob) -> bool:
        """Whether dynamic GPU headroom restricts ``job`` to fragment capacity."""
        state = self.pools[job.spec.gpu_model]
        return (
            job.spec.job_type == JobType.SPOT
            and job.status == JobStatus.WAITING
            and state["free"] - float(job.spec.total_demand) < state["headroom"]
        )

    @staticmethod
    def _extra_headroom(demand: float) -> float:
        """Absolute GPU headroom shared by admission and its expiry calculation."""
        return 64.0 if demand >= 256.0 else (32.0 if demand >= 128.0 else 0.0)

    def _huge_spot_headroom_ok(self, job: ReadonlyJob) -> bool:
        """Check whether free GPUs cover the job, reserved headroom and its extra margin."""
        state = self.pools[job.spec.gpu_model]
        demand = float(job.spec.total_demand)
        extra = self._extra_headroom(demand)
        return state["free"] >= state["headroom"] + demand + extra

    def _spot_guard(
        self, snapshot: PublicSnapshot, job: ReadonlyJob
    ) -> SmallSpotAdmissionGuard | StormGuard:
        """Admission and wake-up must apply the same mutually exclusive Spot rules."""
        if is_small_waiting_spot(snapshot, job):
            return self.small_spot_guard
        return self.storm_guard

    def allows(self, snapshot: PublicSnapshot, job: ReadonlyJob) -> bool:
        """Check Spot admission eligibility without inspecting future service."""
        if job.spec.job_type != JobType.SPOT or job.status != JobStatus.WAITING:
            return True
        state = self.pools.get(job.spec.gpu_model)
        if state is None:
            return False
        guardrails = self.guardrails
        if snapshot.is_whole_worker(job) and (
            state["waiting_whole_hp"] or state["no_hp"] <= guardrails.whole_spot_min_no_hp_nodes
        ):
            return False
        if (
            (huge_spot(job, state["profile"]) and not self._huge_spot_headroom_ok(job))
            or self._spot_guard(snapshot, job).spot_deferred(snapshot, job)
        ):
            return False
        if not self.requires_fragments(job):
            return True
        return snapshot.is_partial_worker(job) and sum(
            int(cap // job.spec.gpu_per_worker) for cap in state["fragments"].values()
        ) >= job.spec.worker_num

    def _reserve(self, snapshot: PublicSnapshot, ready_hp: bool) -> None:
        """Rebuild protected and relaxable job sets from ready HP demand and current placements."""
        self.protected, self.strict_protected, self.relax_ids = set(), set(), set()
        reserve_k = self.guardrails.clean_node_reserve
        if reserve_k <= 0:
            return
        for pool, state in self.pools.items():
            profile = state["profile"]
            strict = sorted(snapshot.pool_usage[pool].empty_nodes)[:reserve_k]
            self.strict_protected.update(strict)
            if ready_hp:
                self.protected.update(strict)
                continue
            eligible = [
                j
                for j in snapshot.jobs.values()
                if j.spec.gpu_model == pool
                and j.spec.job_type == JobType.SPOT
                and j.status == JobStatus.WAITING
                and profile.is_whole(j)
                and j.spec.worker_num == 1
                and j.exec_segments == 0
                and j.eviction_count == 0
                and j.wait_ticks >= self.age_ticks
                and max(j.spec.submit_at, self.cooldown(j)) <= snapshot.at
                and self.allows(snapshot, j)
            ]
            budget = max(0, int((state["free"] - state["headroom"]) // float(profile.capacity)))
            count = min(budget, len(eligible), len(strict))
            chosen = sorted(
                eligible, key=lambda j: (j.spec.submit_at, j.spec.job_id)
            )[:count]
            self.relax_ids.update(j.spec.job_id for j in chosen)
            self.protected.update(strict[:len(strict) - count])

    def repeat_spot_forbids_hp(self, job: ReadonlyJob) -> bool:
        """Keep recently evicted small Spots off HP-occupied nodes under scarcity."""
        if not needs_spot_cooldown(job):
            return False
        state = self.pools.get(job.spec.gpu_model)
        if state is None:
            return False
        capacity = float(state["profile"].capacity)
        if (
            float(job.spec.gpu_per_worker) >= capacity
            or float(job.spec.total_demand) >= 4 * capacity
            or job.wait_ticks >= 3600 * self.tps
        ):
            return False
        return state["empty_count"] < _EMPTY_PROTECT_THRESHOLD

    def relocation_forbids_hp(self, job: ReadonlyJob) -> bool:
        """Block moves to HP nodes for repeat eviction protection or enforced fragment limits."""
        return self.repeat_spot_forbids_hp(job) or (
            not self.guardrails.relax_fragment_limit_on_move
            and self.requires_fragments(job)
        )

    def large_spot_forbids_hp_nodes(
        self, snapshot: PublicSnapshot, job: ReadonlyJob
    ) -> bool:
        """Return True when a large partial Spot fits on non-HP non-reserved nodes."""
        capacity = float(snapshot.profile(job).capacity)
        if (
            job.spec.job_type != JobType.SPOT
            or float(job.spec.gpu_per_worker) >= capacity
            or float(job.spec.total_demand) < 4 * capacity
        ):
            return False
        non_hp_slots = sum(
            int(node.spec.capacity // job.spec.gpu_per_worker)
            for nid, node in snapshot.nodes.items()
            if node.spec.gpu_model == job.spec.gpu_model
            and nid not in self.strict_protected
            and nid not in snapshot.hp_nodes
        )
        return non_hp_slots >= job.spec.worker_num

    def spot_free_capacities(
        self,
        snapshot: PublicSnapshot,
        job: ReadonlyJob,
        free: Mapping[str, Decimal],
    ) -> dict[str, Decimal]:
        """Return exact free capacities allowed for a zero-eviction start of ``job``."""
        return self._spot_capacities(snapshot, job, free, prioritize_waiting_hp=False)

    def capacities(
        self, job: ReadonlyJob, capacities: Mapping[str, Decimal], *, relocated: bool = False
    ) -> dict[str, Decimal]:
        """Only a verified move may relax the initial fragment mask."""
        relax = (
            self.snapshot is not None and relocated and self.guardrails.relax_fragment_limit_on_move
        )
        return self._spot_capacities(
            self.snapshot, job, capacities, prioritize_waiting_hp=True, relax=relax
        )

    def _spot_capacities(
        self,
        snapshot: PublicSnapshot | None,
        job: ReadonlyJob,
        capacities: Mapping[str, Decimal],
        *,
        prioritize_waiting_hp: bool,
        relax: bool = False,
    ) -> dict[str, Decimal]:
        """Mask reserves and fragments before applying the HP occupancy rules.

        Final admission gives waiting HP priority over the large-Spot rule.
        A free-fit probe must satisfy both. Repeat protection always applies.
        """
        if job.spec.job_type != JobType.SPOT:
            return dict(capacities)
        protected = self.protected if job.spec.job_id in self.relax_ids else self.strict_protected
        result = dict(capacities)
        zero = Decimal("0")
        for nid in protected.intersection(result.keys()):
            result[nid] = zero
        if not relax and self.requires_fragments(job):
            fragments = self.pools[job.spec.gpu_model]["fragments"]
            result = {n: min(cap, fragments.get(n, zero)) for n, cap in result.items()}
        if snapshot is None:
            return result

        hp_only, avoid_hp = self._hp_node_rules(snapshot, job, prioritize_waiting_hp)
        if hp_only:
            self.waiting_hp_guard.stats["spot_filtered_calls"] += 1
        if hp_only or avoid_hp:
            for nid in result:
                blocked = avoid_hp if nid in snapshot.hp_nodes else hp_only
                if blocked:
                    result[nid] = zero
        return result

    def _hp_node_rules(
        self, snapshot: PublicSnapshot, job: ReadonlyJob, prioritize_waiting_hp: bool
    ) -> tuple[bool, bool]:
        """Return whether HP nodes are required and whether they are forbidden."""
        hp_only = self.waiting_hp_guard.spot_blocked_on_no_hp(snapshot, job)
        avoid_hp = self.repeat_spot_forbids_hp(job) or (
            not (prioritize_waiting_hp and hp_only)
            and self.large_spot_forbids_hp_nodes(snapshot, job)
        )
        return hp_only, avoid_hp

    def eviction_nodes(
        self, snapshot: PublicSnapshot, job: ReadonlyJob, free: Mapping[str, Decimal]
    ) -> set[str]:
        """Apply both occupancy restrictions to a hold probe without counting admission."""
        protected = self.protected if job.spec.job_id in self.relax_ids else self.strict_protected
        hp_only, avoid_hp = self._hp_node_rules(snapshot, job, False)
        return {
            nid for nid in free if nid not in protected
            and not (avoid_hp if nid in snapshot.hp_nodes else hp_only)
        }

    def route(
        self,
        job: ReadonlyJob,
        caps: Mapping[str, Decimal],
        tiers: dict[str, int] | None,
        *,
        witness: bool = False,
    ) -> tuple[dict[str, Decimal], dict[str, int] | None]:
        """Apply reserve masking first, then fragment and large-Spot routing rules."""
        masked = self.capacities(job, caps)
        if job.spec.job_type != JobType.SPOT or tiers is None:
            return masked, tiers
        size, workers = job.spec.gpu_per_worker, job.spec.worker_num
        profile = self.pools[job.spec.gpu_model]["profile"]
        if (
            witness
            and sum(int(cap // size) for n, cap in masked.items() if tiers.get(n) == 1)
            >= workers
        ):
            masked = {
                n: cap if tiers.get(n) == 1 else Decimal("0")
                for n, cap in masked.items()
            }
        elif (
            float(job.spec.total_demand) >= 4 * float(profile.capacity)
            and sum(int(cap // size) for n, cap in masked.items() if tiers.get(n) != 0)
            >= workers
        ):
            masked = {
                n: Decimal("0") if tiers.get(n) == 0 else cap
                for n, cap in masked.items()
            }
            if not witness:
                return masked, {n: 0 if t == 1 else 2 for n, t in tiers.items()}
        return masked, {n: 1 if t == 0 else 0 if t == 1 else 2 for n, t in tiers.items()}

    def _select_small_hp_free_pods(
        self,
        snap: PublicSnapshot,
        job: ReadonlyJob,
        phys_free: Mapping[str, Decimal],
        protect_empty: bool,
        check: Callable[[], None] | None,
    ) -> tuple[tuple[str, int], ...]:
        """Try to fit a small HP job on free slots of nodes already hosting HP jobs."""
        hp_free = {
            nid
            for nid, free_cap in phys_free.items()
            if free_cap >= job.spec.gpu_per_worker and nid in snap.hp_nodes
        }
        hp_free_caps = {nid: phys_free[nid] for nid in hp_free}
        pods = compact_pods(job, hp_free_caps, hp_free, check)
        if not pods:
            partial_caps = {
                nid: free_cap
                for nid, free_cap in phys_free.items()
                if free_cap >= job.spec.gpu_per_worker and snap.nodes[nid].used_capacity > 0
            }
            pods = compact_pods(job, partial_caps, hp_free, check)
        if not pods and not protect_empty:
            pods = compact_pods(job, phys_free, hp_free, check)
        return pods

    def rank_small_hp_patterns(
        self,
        job: ReadonlyJob,
        patterns: list[Pattern],
        caps: Mapping[str, Decimal],
        top_k: int,
        check: Callable[[], None] | None,
    ) -> list[Pattern]:
        """Order partial-worker HP placements and reserve useful alternatives within top_k.

        Use the candidate capacities to favor compact placements on nodes already
        hosting HP jobs. Use physical free capacity to estimate evictions, since the
        candidate capacities may include resources released by Spot jobs.

        When empty nodes are scarce, prioritize preserving them. Rank by large and total
        victims before considering slack and redo cost. Promote a free placement when
        possible.
        """
        snap = self.snapshot
        if (
            snap is None
            or job.spec.job_type != JobType.HP
            or not snap.is_partial_worker(job)
            or not patterns
        ):
            return patterns
        preferred = {
            n for n, cap in caps.items()
            if cap >= job.spec.gpu_per_worker and n in snap.hp_nodes
        }
        compact = compact_pods(job, caps, preferred, check)
        # Only a new candidate in a full catalog displaces an existing pattern.
        # The final disruption rank below already orders all surviving placements.
        if compact and (len(patterns) > top_k or not any(p.pods == compact for p in patterns)):
            if len(patterns) >= top_k:
                patterns = sorted(
                    patterns,
                    key=lambda p: (
                        len(p.pods),
                        sum(n not in preferred for n, _ in p.pods),
                        sum(
                            caps[n] - job.spec.gpu_per_worker * count
                            for n, count in p.pods if n in preferred
                        ),
                        p.pods,
                    ),
                )
            patterns = promote_pattern(job, patterns, compact, top_k)
        pool_state = self.pools.get(job.spec.gpu_model, {})
        protect_empty = int(pool_state.get("empty_count", 0)) < _EMPTY_PROTECT_THRESHOLD
        phys_free = {nid: snap.nodes[nid].free_capacity for nid in caps}
        pods = self._select_small_hp_free_pods(snap, job, phys_free, protect_empty, check)

        def rank(pat: Pattern) -> tuple:
            """Prefer smaller disruption, then use stable placement order."""
            metrics = small_hp_pattern_metrics(snap, job, pat, phys_free)
            return (
                metrics[0] if protect_empty else 0,
                *metrics[1:5],
                len(pat.pods),
                *metrics[5:],
                pat.pods,
            )

        return promote_pattern(job, sorted(patterns, key=rank), pods, top_k)

    def _plan_hp(self, snapshot: PublicSnapshot, jobs: list[ReadonlyJob]) -> None:
        """Coordinate no-eviction HP witnesses without hiding other HPs."""
        self.planned, self.chosen = {}, {}
        if not jobs:
            return
        residual = {n: v.free_capacity for n, v in snapshot.nodes.items()}
        preferred = set(snapshot.hp_nodes)
        for job in sorted(
            jobs,
            key=lambda j: (-j.spec.gpu_per_worker, -j.spec.worker_num, j.spec.job_id),
        ):
            caps = {
                n: cap
                for n, cap in residual.items()
                if snapshot.nodes[n].spec.gpu_model == job.spec.gpu_model
                and cap >= job.spec.gpu_per_worker
            }
            # A whole worker fits only on an empty full-size node. Each eligible
            # node has one slot, so compact packing uses the same node-ID order.
            partial = snapshot.is_partial_worker(job)
            pods = compact_pods(job, caps, preferred if partial else (), None)
            if pods:
                self.planned[job.spec.job_id] = pods
                for nid, count in pods:
                    residual[nid] -= job.spec.gpu_per_worker * count
                if partial:
                    preferred.update(nid for nid, _ in pods)

    def _headroom_expiry(self, job: ReadonlyJob, at: int) -> int | None:
        """Find the first reserve threshold crossed as the HP demand gap decays."""
        pool = job.spec.gpu_model
        state = self.pools[pool]
        gap = state["hp_used"] - self.hp_ema[pool]
        if gap <= 1e-9:
            return None
        demand = float(job.spec.total_demand)
        threshold = state["free"] - demand
        # The fragment threshold is always reached before the extra large-job margin.
        if threshold >= state["headroom"]:
            if not huge_spot(job, state["profile"]) or self._huge_spot_headroom_ok(job):
                return None
            threshold -= self._extra_headroom(demand)
        base = self.guardrails.headroom_base_gpus + 16.0 * min(state["evict_count_300"], 12)
        if threshold <= base + 1e-12:
            return None
        ratio = (threshold - base) / (0.5 * gap)
        return at + max(1, int(-900.0 * self.tps * log(ratio)))

    def earliest_policy_expiry(
        self, snapshot: PublicSnapshot, *, guards_only: bool = False
    ) -> int | None:
        """Find the next wake-up in one queue scan without counting admission checks."""
        self.observe(snapshot)
        at = snapshot.at
        ticks: list[int | None] = [self.waiting_hp_guard.last_earliest_expiry]
        if not guards_only:
            for history in self.evictions.values():
                for tick in history:
                    # Both headroom windows include their cutoff tick.
                    ticks.extend((tick + 60 * self.tps + 1, tick + 300 * self.tps + 1))
        for job in snapshot.jobs.values():
            if job.status != JobStatus.WAITING:
                continue
            if not guards_only:
                ticks.extend((job.spec.submit_at, job.eligible_at))
            if job.spec.job_type != JobType.SPOT or job.spec.gpu_model not in self.pools:
                continue
            guard = self._spot_guard(snapshot, job)
            ticks.append(guard.defer_until(snapshot, job))
            if guards_only:
                continue
            ticks.extend((self.cooldown(job), self._headroom_expiry(job, at)))
            if (
                snapshot.is_whole_worker(job) and job.spec.worker_num == 1
                and job.exec_segments == 0 and job.eviction_count == 0
            ):
                ticks.append(at + self.age_ticks - job.wait_ticks)
            if job.eviction_count:
                if snapshot.is_partial_worker(job) and (
                    job.spec.total_demand < 4 * snapshot.profile(job).capacity
                ):
                    ticks.append(at + 3600 * self.tps - job.wait_ticks)
                ticks.append(at + 5400 * self.tps - job.wait_ticks)
        return min((t for t in ticks if t is not None and t > at), default=None)

    def diagnostic(self) -> dict[str, Any]:
        """Return compact causal state summary for auditing and observability."""
        diag: dict[str, Any] = {
            "relaxed": sorted(self.relax_ids),
            "protected": sorted(self.protected),
            "strict": sorted(self.strict_protected),
            "pools": {
                p: {k: v for k, v in s.items() if k not in ("fragments", "profile")}
                for p, s in self.pools.items()
            },
            "hp_witnesses": self.chosen,
            "stats": dict(self.stats),
        }
        for name, guard in self._guards():
            diag[name] = dict(guard.stats)
        return diag
