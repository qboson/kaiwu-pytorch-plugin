# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Early hold certificates and catalog reduction under a variable budget."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import copy
from decimal import Decimal
from math import fsum, isfinite
from typing import Any

from ..modeling import LocalProblem
from .admission import AdmissionPolicy, current_policy
from .guards import huge_spot
from .objective import (
    ActionObjective,
    dual_bound,
    dual_search_prices,
    min_cost_to_free,
    ready_hp,
    trial_prices,
)
from .types import (
    ACTIVE_STATUSES,
    EmptyCandidateCatalogError,
    JobStatus,
    JobType,
    ModelError,
    Pattern,
    PreparedProblem,
    PublicSnapshot,
    ReadonlyJob,
)


def _min_width(capacities: Iterable[Decimal], share: Decimal, workers: int) -> int | None:
    """Return the minimum number of nodes needed for the workers, or None if they cannot fit."""
    remaining = workers
    for width, slots in enumerate(
        sorted((int(cap // share) for cap in capacities if cap >= share), reverse=True),
        1,
    ):
        remaining -= slots
        if remaining <= 0:
            return width
    return None


def _compact_free_fit(
    snapshot: PublicSnapshot,
    spots: list[ReadonlyJob],
    free: Mapping[str, Decimal],
    released: Mapping[str, Decimal],
    policy: AdmissionPolicy,
) -> bool:
    """Rule out free starts without retaining a node map for every waiting Spot.

    Only huge jobs in a single pool need the compact-width check. Aged whole-node
    jobs may relax the reserve, so any coarse fit then requires a solver round.
    """
    bypass = len(snapshot.node_profiles) != 1 or any(
        snapshot.is_whole_worker(job) and job.spec.worker_num == 1
        and job.exec_segments == 0 and job.eviction_count == 0
        and job.wait_ticks >= policy.age_ticks
        for job in spots
    )
    found = False
    for job in spots:
        # Mask every job even after a fit: the policy counts HP-protection checks.
        allowed = policy.spot_free_capacities(snapshot, job, free)
        size, workers = job.spec.gpu_per_worker, job.spec.worker_num
        if found or _count_slots(allowed, size) < workers:
            continue
        profile = snapshot.profile(job)
        if bypass or not huge_spot(job, profile) or policy.requires_fragments(job):
            found = True
            continue
        width = None
        if job.spec.total_demand >= 4 * profile.capacity:
            width = _min_width(
                (released[n] for n in allowed if n not in snapshot.hp_nodes), size, workers
            )
        if width is None:
            width = _min_width((released[n] for n in allowed), size, workers)
        slots = sorted((int(cap // size) for cap in allowed.values()), reverse=True)
        found = sum(slots[:width]) >= workers
    return found


def passes_admission(snapshot: PublicSnapshot, job: ReadonlyJob) -> bool:
    """Check cooldown before the stateful admission gates, including during pruning."""
    if snapshot.at < job.eligible_at:
        return False
    policy = current_policy()
    return policy is None or (
        snapshot.at >= policy.cooldown(job) and policy.allows(snapshot, job)
    )


def _count_slots(capacities: Mapping[str, Decimal], share: Decimal) -> int:
    """Count whole worker slots across nodes for a given GPU share."""
    return sum(int(cap // share) for cap in capacities.values())


def _group_by_size(jobs: list[ReadonlyJob]) -> dict[Decimal, list[ReadonlyJob]]:
    """Group jobs by GPU demand per worker."""
    grouped = defaultdict(list)
    for job in jobs:
        grouped[job.spec.gpu_per_worker].append(job)
    return grouped


def _any_job_fits(capacities: Mapping[str, Decimal], jobs: list[ReadonlyJob]) -> bool:
    """Check whether any group has enough slots for its smallest worker count."""
    return any(
        _count_slots(capacities, share) >= min(job.spec.worker_num for job in group)
        for share, group in _group_by_size(jobs).items()
    )


def _no_evictions(details: dict[str, Any], reason: str) -> dict[str, Any]:
    """Certify a hold without eviction analysis and record the reason."""
    return {
        **details,
        "result": reason,
        "certified": True,
        "size_certified": True,
        "dual_certified": True,
    }


def _assess_pool(
    snapshot: PublicSnapshot,
    objective: ActionObjective,
    policy: AdmissionPolicy | None,
) -> dict[str, Any]:
    """Screen one ready pool, keeping the stateless free-fit check before HP screening."""
    ready = [
        job for job in snapshot.jobs.values()
        if job.status == JobStatus.WAITING and job.spec.submit_at <= snapshot.at
        and passes_admission(snapshot, job)
    ]
    if not ready:
        return {"result": "no_ready_jobs", "certified": True}
    pool = ready[0].spec.gpu_model
    if any(job.spec.gpu_model != pool for job in ready):
        return {"result": "unsupported_ready_pools", "certified": False}
    free = {
        nid: node.free_capacity for nid, node in snapshot.nodes.items()
        if node.spec.gpu_model == pool
    }
    if any(cap < 0 for cap in free.values()):
        return {"result": "invalid_capacity", "certified": False}
    spots = [j for j in ready if j.spec.job_type == JobType.SPOT]
    if policy is None and _any_job_fits(free, spots):
        return {"result": "spot_fits_free", "certified": False}

    released = dict(free)
    running = []
    for job in snapshot.jobs.values():
        if (
            job.status not in ACTIVE_STATUSES or job.spec.job_type != JobType.SPOT
            or job.spec.gpu_model != pool
        ):
            continue
        if not job.placement or any(n not in released for n, _ in job.placement):
            return {"result": "invalid_placement", "certified": False}
        running.append(job)
        for nid, count in job.placement:
            released[nid] += job.spec.gpu_per_worker * count

    hp_jobs = [j for j in ready if j.spec.job_type == JobType.HP]
    return _assess_evictions(snapshot, objective, policy, free, released, hp_jobs, spots, running)


def _assess_evictions(
    snapshot: PublicSnapshot,
    objective: ActionObjective,
    policy: AdmissionPolicy | None,
    free: dict[str, Decimal],
    released: dict[str, Decimal],
    hp_jobs: list[ReadonlyJob],
    spots: list[ReadonlyJob],
    running: list[ReadonlyJob],
) -> dict[str, Any]:
    """Check HP coverage before narrowing the gain bound to usable Spot eviction nodes."""
    if _any_job_fits(released, hp_jobs):
        return {"result": "hp_fits_released", "certified": False}
    details: dict[str, Any] = {
        "unplaceable_hp": sorted(j.spec.job_id for j in hp_jobs),
        "waiting_spot": len(spots),
        "active_spot": len(running),
    }
    if policy is not None:
        if _compact_free_fit(snapshot, spots, free, released, policy):
            return {"result": "spot_fits_free", "certified": False}
        details["aligned_hold"] = True
    if not running:
        return _no_evictions(details, "no_evictions_available")

    if policy is not None:
        candidates = [j for j in spots if not policy.requires_fragments(j)]
        feasible = []
        usable: set[str] = set()
        for job in candidates:
            allowed = policy.eviction_nodes(snapshot, job, free)
            slots = sum(int(released[n] // job.spec.gpu_per_worker) for n in allowed)
            if slots >= job.spec.worker_num:
                feasible.append(job)
                usable.update(allowed)
        if not feasible:
            reason = "no_feasible_evict_spots" if candidates else "no_eviction_capable_spots"
            return _no_evictions(details, reason)
        spots = feasible
        smallest = min(j.spec.gpu_per_worker for j in spots)
        free = {n: free[n] for n in usable if released[n] >= smallest}
        released = {n: released[n] for n in free}
    return _prove_bounds(
        snapshot, objective, free, released, spots, running, details, aligned=policy is not None
    )


def _prove_bounds(
    snapshot: PublicSnapshot,
    objective: ActionObjective,
    free: Mapping[str, Decimal],
    released: Mapping[str, Decimal],
    spots: list[ReadonlyJob],
    running: list[ReadonlyJob],
    details: dict[str, Any],
    *,
    aligned: bool,
) -> dict[str, Any]:
    """Test whether waiting Spot rewards can cover the cost of releasing capacity.

    Use saturated waiting weights. In aligned mode count only the part of each running
    placement on the selected nodes, while charging its full eviction cost. Flag invalid
    weights and handle the case with no usable evictions separately.

    Bound gains by worker size and available slots. If the net bound is below the
    negative numerical margin, certify a hold. Otherwise test dual prices and return the
    certificate diagnostics.
    """
    weights = objective.weights(
        snapshot,
        [Pattern(job.spec.job_id, 0, ()) for job in spots + running],
        saturate_waiting=True,
    )
    losses = []
    for job in running:
        cards = job.spec.total_demand
        if aligned:
            cards = sum(
                (job.spec.gpu_per_worker * cnt for nid, cnt in job.placement or () if nid in free),
                Decimal("0"),
            )
            if float(cards) <= 0.0:
                continue
        losses.append((float(cards), weights[(job.spec.job_id, 0)]))
    if not losses:
        return _no_evictions(details, "no_usable_evictions")
    gains = {j.spec.job_id: max(0.0, weights[(j.spec.job_id, 0)]) for j in spots}
    waiting = [(float(j.spec.total_demand), gains[j.spec.job_id]) for j in spots]
    free_gpus = float(sum(free.values()))
    if not all(isfinite(val) for val in (*weights.values(), free_gpus)) or any(
        not isfinite(cards) or cards <= 0.0 for cards, _ in waiting + losses
    ):
        return {**details, "result": "invalid_weight", "certified": False}
    margin = 1e-9 * max(1.0, fsum(abs(val) for val in weights.values()))
    group_bounds = [
        min(
            fsum(gains[j.spec.job_id] for j in jobs),
            _count_slots(released, share)
            * max(gains[j.spec.job_id] / j.spec.worker_num for j in jobs),
        )
        for share, jobs in _group_by_size(spots).items()
    ]
    if aligned:
        min_deficit = min(cards for cards, _ in waiting) - free_gpus
        cost = min_cost_to_free(losses, min_deficit)
    else:
        cost = min(loss for _, loss in losses)
    size_bound = fsum(group_bounds) - cost
    if size_bound < -margin:
        result = {**details, "result": "size", "certified": True, "size_bound": size_bound}
        if aligned:
            result["size_certified"] = True
        return result
    prices = trial_prices(waiting)
    if aligned:
        prices.extend(dual_search_prices(free_gpus, waiting, losses))
    dual, price = min((dual_bound(free_gpus, waiting, losses, p), p) for p in prices)
    dual_margin = margin + 1e-9 * price * fsum(
        (free_gpus, *(cards for cards, _ in waiting + losses))
    )
    certified = dual < -dual_margin
    return {
        **details,
        "result": "dual" if certified else "unproved",
        "certified": certified,
        "size_certified": False,
        "dual_certified": certified,
        "size_bound": size_bound,
        "dual_bound": dual,
        "dual_price": price,
    }


def _pattern_could_improve(
    pat: Pattern,
    snap: PublicSnapshot,
    nodes: dict[str, tuple[float, float, list[tuple[str, float]]]],
    costs: Mapping[str, float],
    limit: float,
) -> bool:
    """Bound the cost of a pattern, charging a mandatory multi-node eviction only once."""
    size = snap.jobs[pat.task_id].spec.gpu_per_worker
    mandatory: set[str] = set()
    deficits = []
    for nid, count in pat.pods:
        if nid not in nodes:
            node = snap.nodes[nid]
            spots = [
                (tid, float(share * workers))
                for tid, (share, workers) in node.placements.items() if tid in costs
            ]
            nodes[nid] = float(node.free_capacity), fsum(u for _, u in spots), spots
        free, total, spots = nodes[nid]
        deficit = float(size * count) - free
        if deficit <= 1e-12:
            continue
        if total + 1e-12 < deficit:
            return False
        deficits.append((deficit, spots))
        mandatory.update(tid for tid, used in spots if total - used + 1e-12 < deficit)

    required = fsum(costs[tid] for tid in mandatory)
    if required > limit:
        return False
    # One optional eviction may also free several nodes. Test each lower bound
    # separately rather than summing costs across nodes.
    for deficit, spots in deficits:
        left = deficit - fsum(u for tid, u in spots if tid in mandatory)
        if left > 1e-12:
            optional = [(u, costs[tid]) for tid, u in spots if tid not in mandatory]
            if required + min_cost_to_free(optional, left) > limit:
                return False
    return True


def catalog_net_gain_pruned(prepared: PreparedProblem, objective: ActionObjective) -> bool:
    """Certify a Spot-only hold if every waiting placement costs more than all possible gains."""
    snap = prepared.snapshot
    waiting = []
    for pat in prepared.patterns:
        job = snap.jobs[pat.task_id]
        if job.status == JobStatus.WAITING:
            if job.spec.job_type == JobType.HP:
                return False
            waiting.append(pat)
    active = [
        tid for tid in prepared.running_spot
        if tid in snap.jobs and snap.jobs[tid].status in ACTIVE_STATUSES
    ]
    if not active:
        return not waiting

    # Saturated rewards give each waiting task one optimistic gain, independent
    # of how many placement alternatives survived catalog trimming.
    ids = sorted({p.task_id for p in waiting})
    weights = objective.weights(
        snap, [Pattern(tid, 0, ()) for tid in ids + active], saturate_waiting=True
    )
    costs = {tid: weights[tid, 0] for tid in active}
    if any(not isfinite(v) or v <= 0.0 for v in costs.values()):
        return False
    total = fsum(max(0.0, weights[tid, 0]) for tid in ids)
    if not isfinite(total):
        return False
    margin = 1e-9 * max(1.0, fsum(abs(v) for v in weights.values()))
    if total <= margin:
        return True
    nodes = {}
    return not any(
        _pattern_could_improve(p, snap, nodes, costs, total + margin) for p in waiting
    )


def assess_hold(
    snapshot: PublicSnapshot,
    objective: ActionObjective,
) -> dict[str, Any]:
    """Certify when holding beats every feasible scheduling action."""
    policy = current_policy()
    result = _assess_pool(snapshot, objective, policy)
    if policy is not None and result["certified"]:
        policy.stats["aligned_hold_certificates"] += 1
    return result


OVER = "LOCAL_BUDGET_EXCEEDED: reference witness exceeds variable budget"


def deletion_order(problem: LocalProblem) -> Iterator[int]:
    """Remove alternatives, ordinary waiting Spots, then protected Spots by increasing gain."""
    refs = set(problem.reference_pattern_indices)
    counts = Counter(pattern.task_id for pattern in problem.patterns)
    running, waiting = set(problem.running_spot), set(problem.waiting_spot)
    ordinary, witnesses = [], []
    for i in reversed(range(len(problem.patterns))):
        if i in refs:
            continue
        pattern = problem.patterns[i]
        key = pattern.task_id, pattern.pattern_id
        if key in problem.protected_spot_patterns:
            witnesses.append((problem.protected_spot_patterns[key], i))
        elif pattern.task_id not in running and counts[pattern.task_id] > 1:
            counts[pattern.task_id] -= 1
            yield i
        elif pattern.task_id in waiting:
            ordinary.append(i)
    yield from ordinary
    for _, i in sorted(witnesses, key=lambda item: item[0]):
        yield i


def compact_unit_bits(problem: LocalProblem) -> int | None:
    """Exact compact-GCD count when every pattern is one unit on one node."""
    if problem.gpu_unit != 1 or any(size != 1 for size in problem.pod_sizes.values()):
        return None
    tasks = defaultdict(set)
    for pattern in problem.patterns:
        if len(pattern.pods) != 1 or pattern.pods[0][1] != 1:
            return None
        tasks[pattern.pods[0][0]].add(pattern.task_id)
    bits = len(problem.patterns)
    for n, ids in tasks.items():
        cap = problem.remaining_capacity[n]
        if cap < 1 or cap != int(cap):
            return None
        if 1 < cap < len(ids):
            bits += int(cap).bit_length()
    return bits


def trim_with_checkpoints(
    problem: LocalProblem,
    limit: int,
    check: Callable[[], None],
    measure: Callable[[LocalProblem], int],
) -> LocalProblem:
    """Keep the timed path's check before each measurement and exact removal order."""
    check()
    if measure(problem) <= limit:
        return problem
    # Deletions use original indices. Only earlier removals shift a pattern's
    # current position, and only references to its right need renumbering.
    order = tuple(deletion_order(problem))
    problem.patterns = list(problem.patterns)
    refs = sorted(problem.reference_pattern_indices)
    removed: list[int] = []
    for index in order:
        offset = bisect_left(removed, index)
        removed.insert(offset, index)
        position = index - offset
        del problem.patterns[position]
        refs = [i - 1 if i > position else i for i in refs]
        problem.reference_pattern_indices = refs
        check()
        if measure(problem) <= limit:
            return problem
    raise ModelError(OVER)


def _trim(
    problem: LocalProblem,
    n_max: int,
    measure: Callable[[LocalProblem], int],
    objective: ActionObjective,
) -> LocalProblem | None:
    """Find the first fitting deletion prefix, or return None for a budget overflow."""
    def bits() -> int:
        """Use the compact unit encoding size when available, otherwise measure the full model."""
        value = compact_unit_bits(problem)
        return measure(problem) if value is None else value

    patterns = problem.patterns
    if len(patterns) <= n_max and bits() <= n_max:
        return problem
    order = list(deletion_order(problem))
    refs = set(problem.reference_pattern_indices)

    def retain(k: int) -> None:
        """Drop the first k ranked removals and remap the surviving reference indices."""
        removed = set(order[:k])
        problem.patterns = []
        problem.reference_pattern_indices = []
        for i, pattern in enumerate(patterns):
            if i not in removed:
                if i in refs:
                    problem.reference_pattern_indices.append(len(problem.patterns))
                problem.patterns.append(pattern)

    lo, hi = max(1, len(patterns) - n_max), len(order)
    if lo > hi:
        return problem if unit_certificate(problem, n_max, objective) else None
    retain(lo)
    if bits() <= n_max:
        return problem
    while hi - lo > 1:
        mid = (lo + hi) // 2
        retain(mid)
        if bits() <= n_max:
            hi = mid
        else:
            lo = mid
    retain(hi)
    return problem if bits() <= n_max else None


def unit_certificate(problem: LocalProblem, limit: int, objective: ActionObjective) -> bool:
    """Match the highest-priority one-card HPs to all free slots on occupied nodes."""
    snapshot, ids = problem.snapshot, problem.joint_hp
    if len(ids) <= limit or ids != ready_hp(snapshot):
        return False
    has_spots = problem.running_spot or problem.waiting_spot or problem.protected_spot_patterns
    if has_spots or problem.reference_pattern_indices or len(snapshot.node_profiles) != 1:
        return False
    if any(
        j.status in ACTIVE_STATUSES and j.spec.job_type == JobType.SPOT
        for j in snapshot.jobs.values()
    ) or any(
        snapshot.jobs[t].spec.gpu_per_worker != 1 or snapshot.jobs[t].spec.worker_num != 1
        for t in ids
    ):
        return False
    free = {n: node.free_capacity for n, node in snapshot.nodes.items()}
    invalid = any(
        c != int(c) or c < 0 or (c and snapshot.nodes[n].used_capacity == 0)
        for n, c in free.items()
    )
    count = 0 if invalid else int(sum(free.values()))
    if not 0 < count <= min(limit, 256):
        return False
    edges = _unit_edges(problem, free)
    if set(edges) != set(ids):
        return False
    bonuses = objective.hp_tiebreak_bonuses(snapshot, ids)
    best = sorted(ids, key=lambda t: -bonuses.get(t, 0))[:count]
    selected = _match_units(best, edges, free)
    if selected:
        problem.patterns = [selected[t] for t in sorted(selected)]
    return bool(selected)


def _unit_edges(problem: LocalProblem, free: dict[str, Decimal]) -> dict[str, list[Pattern]]:
    """Only unit placements with unchanged physical capacity can be matched."""
    edges: dict[str, list[Pattern]] = defaultdict(list)
    for pat in problem.patterns:
        if len(pat.pods) != 1 or pat.pods[0][1] != 1:
            return {}
        node = pat.pods[0][0]
        if not free[node] or free[node] != problem.remaining_capacity[node]:
            return {}
        edges[pat.task_id].append(pat)
    return edges


def _match_units(
    best: list[str], edges: dict[str, list[Pattern]], free: dict[str, Decimal]
) -> dict[str, Pattern]:
    """Match every preferred HP to a slot or discard the entire partial assignment."""
    owner: dict[tuple[str, int], str] = {}
    selected = {}

    def assign(task_id: str, seen: set[tuple[str, int]]) -> bool:
        """Find a free slot, reassigning its current owner along an augmenting path if needed."""
        for pat in edges[task_id]:
            node = pat.pods[0][0]
            for slot in range(int(free[node])):
                key = node, slot
                if key in seen:
                    continue
                seen.add(key)
                if key not in owner or assign(owner[key], seen):
                    owner[key] = task_id
                    selected[task_id] = pat
                    return True
        return False

    return selected if all(assign(t, set()) for t in best) else {}


def _find_dominated_running(
    problem: LocalProblem, running: set[str], weights: Mapping[tuple[str, int], float]
) -> set[str]:
    """Fix a gang only if its reward exceeds the sum of per-node gain bounds."""
    snapshot = problem.snapshot
    ratio: dict[str, float] = defaultdict(float)
    for pattern in problem.patterns:
        reward = weights[pattern.task_id, pattern.pattern_id]
        if pattern.task_id in running:
            if reward <= 0:
                return set()
            continue
        gain = max(0.0, reward)
        size = snapshot.jobs[pattern.task_id].spec.gpu_per_worker
        for node, count in pattern.pods:
            ratio[node] = max(ratio[node], gain / float(size * count))
    bound = {n: float(cap) * ratio[n] for n, cap in problem.remaining_capacity.items()}
    fixed = set()
    for pattern in problem.patterns:
        if pattern.task_id in running:
            reward = weights[pattern.task_id, pattern.pattern_id]
            potential = fsum(bound[n] for n, _ in pattern.pods)
            if reward > potential + 1e-9 * max(1.0, abs(reward), abs(potential)):
                fixed.add(pattern.task_id)
    return fixed


def fix_dominated_running(
    problem: LocalProblem, objective: ActionObjective
) -> dict[str, int] | None:
    """Remove certified running Spot gangs from the local model while retaining their allocations.

    Subtract their GPU usage from capacity, remove infeasible patterns and rebuild
    reference indices and protected keys in place. Return before and after counts when
    reduction succeeds, or None when there is no certificate.

    Raise EmptyCandidateCatalogError if no positive waiting pattern survives. The
    problem has already been reduced at that point.
    """
    snapshot = problem.snapshot
    if not problem.running_spot or problem.joint_hp:
        return None
    running = set(problem.running_spot)
    refs = {problem.patterns[i].task_id for i in problem.reference_pattern_indices}
    if refs != running or any(
        snapshot.jobs[p.task_id].spec.job_type != JobType.SPOT for p in problem.patterns
    ):
        return None
    weights = objective.weights(snapshot, problem.patterns)
    if not all(isfinite(w) for w in weights.values()):
        return None
    fixed = _find_dominated_running(problem, running, weights)
    if not fixed:
        return None
    capacities = dict(problem.remaining_capacity)
    for tid in sorted(fixed):
        job = snapshot.jobs[tid]
        for n, count in job.placement or ():
            capacities[n] -= job.spec.gpu_per_worker * count
    assert all(c >= 0 for c in capacities.values())
    patterns = []
    ref_indices = []
    kept_running = running - fixed
    for pattern in problem.patterns:
        if pattern.task_id in fixed:
            continue
        size = snapshot.jobs[pattern.task_id].spec.gpu_per_worker
        if any(size * count > capacities[n] for n, count in pattern.pods):
            assert pattern.task_id not in kept_running
            continue
        if pattern.task_id in kept_running:
            ref_indices.append(len(patterns))
        patterns.append(pattern)
    old_count = len(problem.patterns)
    problem.patterns = patterns
    problem.reference_pattern_indices = ref_indices
    problem.running_spot = tuple(sorted(kept_running))
    problem.remaining_capacity = capacities
    keys = {(pattern.task_id, pattern.pattern_id) for pattern in patterns}
    problem.protected_spot_patterns = {
        k: v for k, v in problem.protected_spot_patterns.items() if k in keys
    }
    result = {
        "fixed_running": len(fixed),
        "running_before": len(running),
        "running_after": len(kept_running),
        "patterns_before": old_count,
        "patterns_after": len(patterns),
    }
    has_positive_wait = any(
        pattern.task_id not in kept_running and weights[pattern.task_id, pattern.pattern_id] > 0
        for pattern in patterns
    )
    if not has_positive_wait:
        raise EmptyCandidateCatalogError(
            "All running Spot retention certified; no positive feasible waiting pattern"
        )
    return result


def reduce_catalog(
    problem: LocalProblem,
    limit: int,
    measure: Callable[[LocalProblem], int],
    objective: ActionObjective,
) -> LocalProblem:
    """Try ordinary pruning first. Certify retention only for Spot-only overflow."""
    # Keep the original catalog for the retention proof if trimming leaves no
    # waiting alternatives. Other model errors propagate without string matching.
    can_fix = bool(problem.running_spot and not problem.joint_hp and problem.waiting_spot)
    trial = _trim(copy(problem) if can_fix else problem, limit, measure, objective)
    if can_fix and (trial is None or len(trial.patterns) <= len(trial.running_spot)):
        certificate = fix_dominated_running(problem, objective)
        if certificate is not None:
            trial = _trim(problem, limit, measure, objective)
            if trial is not None:
                certificate["post_patterns"] = len(trial.patterns)
                trial.retention_certificate = certificate
    if trial is None:
        raise ModelError(OVER)
    return trial
