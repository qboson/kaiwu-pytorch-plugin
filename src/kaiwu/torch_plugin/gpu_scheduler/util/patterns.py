# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Generate candidate placements and rank low-rollback alternatives."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from decimal import Decimal
from math import fsum
from typing import Any

import numpy as np

from .guards import (
    forward_greedy_nodes,
    min_victims_on_node,
    promote_pattern,
    needs_low_rollback_witness,
    whole_node_rollback_costs,
    worker_slots,
)
from .objective import ActionObjective
from .types import JobType, Pattern, PublicSnapshot, ReadonlyJob


def _compact_order(slots: dict[str, int], tiers: dict[str, int] | None) -> list[str]:
    """Pack tightly in occupied tiers and use the widest clean nodes first."""
    if tiers is None:
        return sorted(slots, key=lambda nid: (-slots[nid], nid))

    def rank(nid: str) -> tuple[int, int, str]:
        """Keep node ID as the deterministic tie-breaker within each tier."""
        tier = tiers.get(nid, 2)
        return tier, -slots[nid] if tier == 2 else slots[nid], nid

    return sorted(slots, key=rank)


def _pack_in_order(
    remaining: int,
    slots: dict[str, int],
    order: Iterable[str],
    check: Callable[[], None] | None = None,
) -> tuple[tuple[str, int], ...] | None:
    """Fill each distinct node once. An incomplete gang has no placement."""
    pods = []
    for nid in order:
        if check is not None:
            check()
        take = min(slots[nid], remaining)
        pods.append((nid, take))
        remaining -= take
        if not remaining:
            return tuple(sorted(pods))
    return None


def _whole_node_victims(
    snapshot: PublicSnapshot,
    capacities: Mapping[str, Decimal],
    *, spots_only: bool = True,
) -> dict[str, frozenset[str]]:
    """Map eligible full-size nodes to the jobs that would need to move."""
    return {
        nid: frozenset(
            tid for tid in snapshot.nodes[nid].placements
            if snapshot.jobs[tid].spec.job_type == JobType.SPOT
        ) if spots_only else frozenset(snapshot.nodes[nid].placements)
        for nid, cap in capacities.items()
        if snapshot.is_full_size(nid, cap)
    }


def free_pattern(
    job: ReadonlyJob,
    patterns: list[Pattern],
    free: dict[str, Decimal],
    top_k: int,
    check: Callable[[], None],
    *,
    node_tiers: dict[str, int] | None = None,
) -> list[Pattern]:
    """Promote or inject a no-eviction gang pattern at index 0 if feasible."""
    if not patterns:
        return patterns
    gpu_req = job.spec.gpu_per_worker

    def _fits(pattern: Pattern) -> bool:
        """Check whether every worker in the pattern fits without releasing capacity."""
        return all(
            free[nid] >= gpu_req * cnt for nid, cnt in pattern.pods
        )

    if node_tiers is None:
        for idx, pattern in enumerate(patterns):
            check()
            if _fits(pattern):
                return [pattern, *patterns[:idx], *patterns[idx + 1 :]]

    slots = worker_slots(job, free)
    if sum(slots.values()) < job.spec.worker_num:
        return patterns
    witness = _pack_in_order(job.spec.worker_num, slots, _compact_order(slots, node_tiers), check)
    assert witness is not None
    if node_tiers is not None:
        def tier_rank(pods: tuple[tuple[str, int], ...]) -> tuple[int, int, Any]:
            """Prefer fewer clean nodes, then fewer nodes overall, then placement order."""
            return sum(node_tiers.get(n, 2) == 2 for n, _ in pods), len(pods), pods

        witness = min([witness, *(p.pods for p in patterns if _fits(p))], key=tier_rank)
    return promote_pattern(job, patterns, witness, top_k)


def prefer_whole_node_witness(
    job: ReadonlyJob,
    patterns: list[Pattern],
    free: dict[str, Decimal],
    hp_used: set[str],
    check: Callable[[], None],
) -> list[Pattern]:
    """Refine the head no-eviction witness to touch fewer fresh whole nodes."""
    if not patterns:
        return patterns
    head = patterns[0]
    gpu_req = job.spec.gpu_per_worker
    if any(free[nid] < gpu_req * cnt for nid, cnt in head.pods):
        return patterns
    opened = sum(nid not in hp_used for nid, _ in head.pods)
    if not opened:
        return patterns
    occupied: list[tuple[Decimal, str]] = []
    other: list[tuple[Decimal, str]] = []
    for nid, cap in free.items():
        check()
        if cap >= gpu_req:
            (occupied if nid in hp_used else other).append((cap, nid))
    order = sorted(occupied) + sorted(other, key=lambda item: (-item[0], item[1]))
    remaining = job.spec.worker_num
    pods: list[tuple[str, int]] = []
    for cap, nid in order:
        check()
        take = min(remaining, int(cap // gpu_req))
        pods.append((nid, take))
        remaining -= take
        if remaining == 0:
            break
    if sum(nid not in hp_used for nid, _ in pods) >= opened:
        return patterns
    placement = tuple(sorted(pods))
    for idx, pattern in enumerate(patterns[1:], start=1):
        if pattern.pods == placement:
            return [pattern, *patterns[:idx], *patterns[idx + 1 :]]
    next_id = max(p.pattern_id for p in patterns) + 1
    return [Pattern(job.spec.job_id, next_id, placement), *patterns[1:]]


def _min_eviction_subset(
    snapshot: PublicSnapshot,
    node_id: str,
    missing: Decimal,
    evicted: set[str],
    losses: dict[str, float],
) -> tuple[float, tuple[str, ...]]:
    """Find a minimum-cost subset of evictions that frees the missing capacity on one node."""
    if missing <= 0:
        return 0.0, ()
    states: dict[Decimal, tuple[float, tuple[str, ...]]] = {
        Decimal("0"): (0.0, ())
    }
    for tid, (gpu, cnt) in sorted(snapshot.nodes[node_id].placements.items()):
        if tid in evicted or tid not in losses:
            continue
        for release, (_, ids) in list(states.items()):
            new_rel = min(missing, release + gpu * cnt)
            new_ids = (*ids, tid)
            proposal = (fsum(losses[item] for item in new_ids), new_ids)
            if proposal < states.get(new_rel, (float("inf"), ())):
                states[new_rel] = proposal
    return states[missing]


def _minimum_pods_by_node(
    choices: set[str],
    protected_nodes: set[str],
    slots: dict[str, int],
    remaining: int,
) -> dict[str, int]:
    """Compute per-node worker lower bounds, preferring nodes outside the protected set."""
    preferred = choices - protected_nodes
    if preferred:
        pref_slots = sum(slots[nid] for nid in preferred)
        return {
            nid: min(slots[nid], max(1, remaining - (pref_slots - slots[nid])))
            for nid in preferred
        }
    ordered = sorted(choices, key=lambda nid: (-slots[nid], nid))
    upper = 0
    width = 0
    for nid in ordered:
        upper += slots[nid]
        width += 1
        if upper >= remaining:
            break
    leading = set(ordered[: width - 1])
    leading_slots = upper - slots[ordered[width - 1]]
    result: dict[str, int] = {}
    for nid in ordered:
        other_slots = upper - slots[nid] if nid in leading else leading_slots
        minimum = max(1, remaining - other_slots)
        if minimum <= slots[nid]:
            result[nid] = minimum
    return result


def _pick_partial_step(
    snapshot: PublicSnapshot,
    gpu_req: Decimal,
    slots: dict[str, int],
    protected: set[str],
    allocations: dict[str, int],
    residual: dict[str, Decimal],
    evicted: set[str],
    losses: dict[str, float],
    remaining: int,
    check: Callable[[], None],
) -> tuple[int, str, tuple[str, ...]]:
    """Choose the next partial-worker allocation by comparing its required evictions."""
    min_pods = _minimum_pods_by_node(
        slots.keys() - allocations.keys(), protected, slots, remaining
    )
    best: tuple[float, int, int, str, tuple[str, ...]] | None = None
    for nid, minimum in sorted(min_pods.items()):
        check()
        for pods in range(minimum, min(remaining, slots[nid]) + 1):
            missing = gpu_req * pods - residual[nid]
            loss, victims_here = _min_eviction_subset(
                snapshot, nid, missing, evicted, losses
            )
            proposal = (loss, len(victims_here), -pods, nid, victims_here)
            if best is None or proposal < best:
                best = proposal
    assert best is not None
    return -best[2], best[3], best[4]


def partial_hp_pattern(
    job: ReadonlyJob,
    patterns: list[Pattern],
    snapshot: PublicSnapshot,
    capacities: dict[str, Decimal],
    free: dict[str, Decimal],
    losses: dict[str, float],
    top_k: int,
    check: Callable[[], None],
) -> list[Pattern]:
    """Promote a partial-worker HP placement that limits Spot evictions.

    Keep the catalog unchanged if non-protected nodes already have enough free slots.
    Otherwise choose one node at a time, accounting for the GPU capacity released across
    every node of each evicted Spot gang.

    Move a matching placement to the front or insert a fresh pattern within top_k. The
    loss estimates rank candidate evictions and the search checks the budget between
    steps.
    """
    gpu_req = job.spec.gpu_per_worker
    if not patterns or not snapshot.is_partial_worker(job):
        return patterns
    slots = worker_slots(job, capacities)
    protected = {
        nid
        for nid in slots
        if snapshot.is_full_size(nid, capacities[nid])
    }
    free_check = sum(int(free[nid] // gpu_req) for nid in slots if nid not in protected)
    if free_check >= job.spec.worker_num:
        return patterns
    residual = {nid: free[nid] for nid in slots}
    allocations: dict[str, int] = {}
    evicted: set[str] = set()
    remaining = job.spec.worker_num
    while remaining:
        check()
        taken, chosen_nid, victim_ids = _pick_partial_step(
            snapshot,
            gpu_req,
            slots,
            protected,
            allocations,
            residual,
            evicted,
            losses,
            remaining,
            check,
        )
        allocations[chosen_nid] = taken
        remaining -= taken
        for tid in victim_ids:
            evicted.add(tid)
            victim = snapshot.jobs[tid]
            for other, cnt in victim.placement or ():
                if other in residual:
                    residual[other] += victim.spec.gpu_per_worker * cnt
    return promote_pattern(job, patterns, tuple(sorted(allocations.items())), top_k)


def base_patterns(
    job: ReadonlyJob,
    capacities: dict[str, Decimal],
    top_k: int,
    seed: int,
    *,
    check: Callable[[], None],
    node_tiers: dict[str, int] | None,
) -> list[Pattern]:
    """Keep the compact and optional dispersed placements, then fill from seeded samples.

    Each deterministic strategy contributes at most one placement. Only random
    alternatives compete for the remaining slots. Keep the order stable because
    pattern IDs become model variables and determine trimming order.
    """
    slots = worker_slots(job, capacities)
    workers = job.spec.worker_num
    available = sum(slots.values())
    if available < workers:
        return []
    check()
    if available == workers:
        # Every usable slot must be filled, regardless of order or tier.
        return [Pattern(job.spec.job_id, 0, tuple(sorted(slots.items())))]

    stable = sorted(slots)
    compact = _pack_in_order(workers, slots, _compact_order(slots, node_tiers))
    assert compact is not None
    kept = [compact]
    if node_tiers is None:
        groups = [stable]
        check()
        remaining = workers
        spread: dict[str, int] = defaultdict(int)
        while remaining:
            check()
            for nid in stable:
                if spread[nid] < slots[nid]:
                    spread[nid] += 1
                    remaining -= 1
                    if not remaining:
                        break
        dispersed = tuple(sorted(spread.items()))
        if dispersed != compact:
            kept.append(dispersed)
    else:
        groups = [[n for n in stable if node_tiers.get(n, 2) == t] for t in (0, 1, 2)]

    rng = np.random.default_rng(seed)
    samples = set()
    for _ in range(max(4, top_k * 2)):
        order = [str(n) for group in groups if group for n in rng.permutation(group)]
        check()
        pods = _pack_in_order(workers, slots, order)
        if pods is not None:
            samples.add(pods)

    def rank(pods: tuple[tuple[str, int], ...]) -> tuple[Any, ...]:
        """Prefer fewer clean nodes, smaller width, less fragmentation, then node IDs."""
        clean = sum(node_tiers.get(n, 2) == 2 for n, _ in pods) if node_tiers else 0
        gpu = job.spec.gpu_per_worker
        frag = sum(((capacities[n] - gpu * count) % gpu for n, count in pods), Decimal("0"))
        return clean, len(pods), frag, pods

    kept.extend(sorted(samples.difference(kept), key=rank))
    return [Pattern(job.spec.job_id, i, pods) for i, pods in enumerate(kept[:top_k])]


def small_hp_pattern_metrics(
    snap: PublicSnapshot,
    job: ReadonlyJob,
    pat: Pattern,
    phys_free: Mapping[str, Decimal],
) -> tuple[int, int, int, int, int, Decimal, float]:
    """Return the placement metrics used to rank small HP starts.

    The tuple contains empty nodes used, large victims, total victims, nodes
    requiring evictions, nodes without HP, slack and redo cost, in that order.
    """
    evict_nodes = 0
    evict_large = 0
    evict_jobs = 0
    evict_cost = 0.0
    broken_empty = 0
    non_hp = 0
    slack = Decimal("0")
    for nid, cnt in pat.pods:
        need = job.spec.gpu_per_worker * cnt
        if phys_free[nid] < need:
            evict_nodes += 1
            large_count, job_count, _ = min_victims_on_node(snap, nid, need - phys_free[nid])
            evict_large += large_count
            evict_jobs += job_count
            evict_cost += sum(
                float(snap.jobs[tid].spec.total_demand)
                * float(snap.jobs[tid].unsaved_progress)
                for tid in snap.nodes[nid].placements
                if snap.jobs[tid].spec.job_type == JobType.SPOT
            )
        else:
            slack += phys_free[nid] - need
        if snap.is_full_size(nid) and snap.nodes[nid].used_capacity == 0:
            broken_empty += 1
        if nid not in snap.hp_nodes:
            non_hp += 1
    return (
        broken_empty,
        evict_large,
        evict_jobs,
        evict_nodes,
        non_hp,
        slack,
        evict_cost,
    )


def low_rollback_pattern(
    job: ReadonlyJob,
    patterns: list[Pattern],
    snapshot: PublicSnapshot,
    capacities: Mapping[str, Decimal],
    top_k: int,
    check: Callable[[], None],
    *,
    objective: ActionObjective,
    extended_search: bool,
) -> list[Pattern]:
    """Try to improve the lowest rollback cost in a whole-node HP catalog.

    The stateless path uses forward selection only. With admission enabled,
    compare it with cost per node freed and a strategy that spares complete
    Spot gangs. Try one exchange between a selected and an unselected occupied node.
    Charge each victim once, using the scheduling objective.

    Compare total rollback cost first and victim count second. Prepend a fresh pattern
    within top_k only for a strict improvement. Return the existing patterns if the
    placement is ineligible or no improvement is found.
    """
    if not needs_low_rollback_witness(snapshot, job, patterns):
        return patterns
    nodes = _whole_node_victims(snapshot, capacities, spots_only=extended_search)
    rollback_cost = whole_node_rollback_costs(
        snapshot, job, patterns, nodes, objective
    )
    if rollback_cost is None:
        return patterns

    def _cost(victims: set[str] | frozenset[str]) -> tuple[float, int]:
        """Rank victim sets by total redo cost, then by the number of evicted jobs."""
        return sum(rollback_cost[tid] for tid in victims), len(victims)

    empty = [nid for nid, v in nodes.items() if not v]
    occupied = {nid: v for nid, v in nodes.items() if v}
    selected, evictions = forward_greedy_nodes(
        empty[:job.spec.worker_num], occupied, job.spec.worker_num, _cost, check
    )
    if extended_search and len(empty) < job.spec.worker_num:
        spare_budget = len(nodes) - job.spec.worker_num
        candidates = [
            selected,
            _density_greedy(empty, occupied, job.spec.worker_num, rollback_cost, check),
            _reverse_sparing(empty, occupied, spare_budget, rollback_cost, check),
        ]
        selected = min(candidates, key=lambda s: _cost(set().union(*(nodes[n] for n in s))))
        selected = _one_swap_polish(empty, occupied, selected, _cost, check)

        evictions = set().union(*(nodes[nid] for nid in selected))
    best = min(
        _cost(set().union(*(nodes[nid] for nid, _ in p.pods))) for p in patterns
    )
    if _cost(evictions) >= best:
        return patterns
    witness = Pattern(
        job.spec.job_id,
        max(p.pattern_id for p in patterns) + 1,
        tuple((nid, 1) for nid in sorted(selected)),
    )
    return [witness, *patterns[: top_k - 1]]


def _density_greedy(
    empty: list[str],
    occupied: dict[str, frozenset[str]],
    worker_num: int,
    rollback_cost: dict[str, float],
    check: Callable[[], None],
) -> list[str]:
    """Fill the remaining workers by minimizing incremental eviction cost per node freed."""
    selected, remaining, evicted = list(empty), dict(occupied), set()
    while len(selected) < worker_num:
        check()
        workers_left = worker_num - len(selected)

        def density_key(node_id: str) -> tuple[float, float, int, str]:
            """Rank by new eviction cost per useful node freed."""
            new_victims = remaining[node_id] - evicted
            if not new_victims:
                return (0.0, 0.0, 0, node_id)
            added_cost = sum(rollback_cost[t] for t in new_victims)
            total_victims = evicted | new_victims
            unlocked = sum(1 for victims in remaining.values() if victims <= total_victims)
            useful_nodes = min(workers_left, max(1, unlocked))
            return (added_cost / useful_nodes, added_cost, len(new_victims), node_id)

        nid = min(remaining, key=density_key)
        selected.append(nid)
        evicted.update(remaining.pop(nid))
    return selected


def _reverse_sparing(
    empty: list[str],
    occupied: dict[str, frozenset[str]],
    spare_budget: int,
    rollback_cost: dict[str, float],
    check: Callable[[], None],
) -> list[str]:
    """Protect jobs by reserving their occupied nodes within the spare-node budget."""
    nodes_by_job: dict[str, set[str]] = defaultdict(set)
    for nid, occupants in occupied.items():
        for tid in occupants:
            nodes_by_job[tid].add(nid)
    spared: set[str] = set()
    eligible = {t for t, job_nodes in nodes_by_job.items() if len(job_nodes) <= spare_budget}
    while len(spared) < spare_budget and eligible:
        check()
        spare_slots = spare_budget - len(spared)
        best_gain = None
        best_add = None
        for tid in sorted(eligible):
            add_nodes = nodes_by_job[tid] - spared
            if len(add_nodes) > spare_slots:
                continue
            trial = spared | add_nodes
            newly_saved = [s for s in eligible if nodes_by_job[s] <= trial]
            saved_cost = sum(rollback_cost[s] for s in newly_saved)
            key = (saved_cost / len(add_nodes), saved_cost, -len(add_nodes), tid)
            if best_gain is None or key > best_gain:
                best_gain, best_add = key, add_nodes
        if best_add is None:
            break
        spared |= best_add
        eligible = {s for s in eligible if not nodes_by_job[s] <= spared}
    if len(spared) < spare_budget:
        for nid in sorted(occupied.keys() - spared):
            spared.add(nid)
            if len(spared) == spare_budget:
                break
    return list(empty) + sorted(occupied.keys() - spared)


def _one_swap_polish(
    empty: list[str],
    occupied: dict[str, frozenset[str]],
    selected: list[str],
    cost_fn: Callable[[set[str] | frozenset[str]], tuple[float, int]],
    check: Callable[[], None],
) -> list[str]:
    """Try exchanging one occupied node for an unselected node to lower the eviction cost."""
    selected_occupied = set(selected) - set(empty)
    unselected = set(occupied.keys()) - selected_occupied
    current_cost = cost_fn(set().union(*(occupied[n] for n in selected_occupied)))
    best_pair = None
    for remove_node in sorted(selected_occupied):
        check()
        kept_victims = set().union(
            *(occupied[n] for n in selected_occupied if n != remove_node)
        )
        for add_node in sorted(unselected):
            swap_cost = cost_fn(kept_victims | occupied[add_node])
            if swap_cost < current_cost:
                current_cost = swap_cost
                best_pair = (remove_node, add_node)
    if best_pair is not None:
        remove_node, add_node = best_pair
        selected_occupied.remove(remove_node)
        selected_occupied.add(add_node)
    return list(empty) + sorted(selected_occupied)
