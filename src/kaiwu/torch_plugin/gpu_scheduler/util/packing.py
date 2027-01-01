# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""HP packing feasibility, placement and whole-job victim selection."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from decimal import Decimal
from typing import Any

from .types import (
    JobStatus, JobType, Pattern, PublicSnapshot, ReadonlyJob, ReadonlyNode, placement_gpu,
)


def compute_released_capacities(snapshot: PublicSnapshot) -> dict[str, Decimal]:
    """Compute ``S_j - active_HP_used`` for every node (all active Spots released)."""
    rel_caps: dict[str, Decimal] = {}
    for nid, node in snapshot.nodes.items():
        hp_used = Decimal("0")
        for tid, entry in node.placements.items():
            job = snapshot.jobs[tid]
            if job.spec.job_type == JobType.HP:
                hp_used += placement_gpu(entry)
        rel_caps[nid] = node.spec.capacity - hp_used
    return rel_caps


def ready_hp_jobs(snapshot: PublicSnapshot) -> list[ReadonlyJob]:
    """Return all ready waiting HP jobs sorted deterministically by arrival/id."""
    return sorted(
        (
            job
            for job in snapshot.jobs.values()
            if job.spec.job_type == JobType.HP
            and job.status == JobStatus.WAITING
            and max(job.spec.submit_at, job.eligible_at) <= snapshot.at
        ),
        key=lambda job: (job.spec.submit_at, job.spec.job_id),
    )


def can_pack_pool(pool_caps: Iterable[Decimal], jobs: Iterable[ReadonlyJob]) -> bool:
    """Test whether all workers fit, using exact integer units for every GPU fraction."""
    workers: Counter[Decimal] = Counter()
    for job in jobs:
        workers[job.spec.gpu_per_worker] += job.spec.worker_num
    if not workers:
        return True
    smallest = min(workers)
    capacities = Counter(cap for cap in pool_caps if cap >= smallest)
    if not capacities:
        return False

    ratios = {x: x.as_integer_ratio() for x in workers.keys() | capacities.keys()}
    scale = math.lcm(*(den for _, den in ratios.values()))
    units = {x: num * (scale // den) for x, (num, den) in ratios.items()}
    demands = sorted(((units[x], n) for x, n in workers.items()), reverse=True)
    caps = Counter({units[x]: n for x, n in capacities.items()})
    if sum(size * n for size, n in demands) > sum(cap * n for cap, n in caps.items()):
        return False

    # With divisible sizes, each larger worker uses a fixed number of smaller slots
    # on any node. The slot bounds then suffice by placing largest first.
    divisible = True
    previous = demands[0][0]
    for size, _ in demands:
        needed = sum((width // size) * n for width, n in demands)
        if needed > sum((cap // size) * n for cap, n in caps.items()):
            return False
        divisible = divisible and previous % size == 0
        previous = size
    return divisible or _can_pack_general_dfs(demands, caps)


def _scan_pack_caps_state(
    caps_state: Counter[int],
    min_size: int,
    worker_size: int,
    remaining_pods: int,
    max_cap_allowed: int,
) -> tuple[int, int, list[int], tuple[tuple[int, int], ...]]:
    """Summarize residual node capacities for one step of the packing search.

    Return the usable GPU total, the number of slots for the current worker, the
    candidate capacities in descending order and a hashable state key. Each capacity
    count is capped at the number of remaining pods.

    The GPU total includes every node that can fit the smallest remaining worker. Slot
    counts use the current worker size. Only the candidate list applies the upper bound
    from the previous placement to avoid equivalent permutations.
    """
    avail_gpu = 0
    avail_slots = 0
    usable: list[int] = []
    state_key: list[tuple[int, int]] = []
    for cap in sorted(caps_state, reverse=True):
        if cap < min_size:
            continue
        node_count = min(caps_state[cap], remaining_pods)
        avail_gpu += cap * node_count
        if cap >= worker_size:
            avail_slots += (cap // worker_size) * node_count
            if cap <= max_cap_allowed:
                usable.append(cap)
        state_key.append((cap, node_count))
    return avail_gpu, avail_slots, usable, tuple(state_key)


def _decrement_cap(caps_state: Counter[int], cap: int, delta: int) -> Counter[int]:
    """Copy the capacity histogram and remove the requested number of nodes of one size."""
    next_caps = caps_state.copy()
    if next_caps[cap] == delta:
        del next_caps[cap]
    else:
        next_caps[cap] -= delta
    return next_caps


def _can_pack_general_dfs(
    demands: list[tuple[int, int]], cap_counts: Counter[int]
) -> bool:
    """Search non-divisible sizes largest first, memoizing equivalent node capacities."""
    min_size = demands[-1][0]
    max_cap = max(cap_counts)
    group_count = len(demands)
    suffix_pods = [0] * (group_count + 1)
    suffix_gpu = [0] * (group_count + 1)
    for idx in range(group_count - 1, -1, -1):
        suffix_pods[idx] = suffix_pods[idx + 1] + demands[idx][1]
        suffix_gpu[idx] = suffix_gpu[idx + 1] + demands[idx][0] * demands[idx][1]
    memo: dict[Any, bool] = {}

    def _dfs(
        idx: int, workers_left: int, max_cap_allowed: int, caps_state: Counter[int]
    ) -> bool:
        """Place the remaining workers of this size before moving to the next demand group."""
        while workers_left == 0:
            idx += 1
            if idx >= group_count:
                return True
            workers_left = demands[idx][1]
            max_cap_allowed = max_cap
        worker_size = demands[idx][0]
        exact_avail = caps_state.get(worker_size, 0)
        if exact_avail > 0 and max_cap_allowed >= worker_size:
            take = min(workers_left, exact_avail)
            return _dfs(
                idx, workers_left - take, max_cap_allowed,
                _decrement_cap(caps_state, worker_size, take),
            )
        remaining_pods = workers_left + suffix_pods[idx + 1]
        remaining_gpus = worker_size * workers_left + suffix_gpu[idx + 1]
        if any(cap >= remaining_gpus for cap in caps_state):
            return True
        avail_gpu, avail_slots, usable, state_key = _scan_pack_caps_state(
            caps_state, min_size, worker_size, remaining_pods, max_cap_allowed
        )
        if avail_gpu < remaining_gpus or avail_slots < workers_left or not usable:
            return False
        key = (idx, workers_left, min(max_cap_allowed, usable[0]), state_key)
        if key in memo:
            return memo[key]
        found = False
        for cap in usable:
            next_caps = _decrement_cap(caps_state, cap, 1)
            if cap - worker_size >= min_size:
                next_caps[cap - worker_size] += 1
            if _dfs(idx, workers_left - 1, cap, next_caps):
                found = True
                break
        memo[key] = found
        return found

    return _dfs(0, demands[0][1], max_cap, cap_counts)


def fits_pool(job: ReadonlyJob, capacities: Iterable[Decimal]) -> bool:
    """Check whether this job alone fits across the available worker slots."""
    share = job.spec.gpu_per_worker
    return sum(int(cap // share) for cap in capacities if cap >= share) >= job.spec.worker_num


def _largest_pool_subset(
    pool_caps: list[Decimal], pool_jobs: list[ReadonlyJob], started_ids: set[str]
) -> tuple[ReadonlyJob, ...]:
    """Find a largest packable HP subset, preferring to extend the current starts."""
    feasible = [job for job in pool_jobs if fits_pool(job, pool_caps)]
    if len(feasible) <= 1 or can_pack_pool(pool_caps, feasible):
        return tuple(feasible)

    feasible_sorted = sorted(
        feasible,
        key=lambda j: (
            float(j.spec.total_demand),
            int(j.spec.worker_num),
            float(j.spec.gpu_per_worker),
            j.spec.job_id,
        ),
    )
    total_cap = sum(pool_caps, Decimal("0"))
    used_gpus = Decimal("0")
    upper_bound = 0
    for job in feasible_sorted:
        if used_gpus + job.spec.total_demand <= total_cap:
            used_gpus += job.spec.total_demand
            upper_bound += 1
        else:
            break

    started_in_feasible = [j for j in feasible_sorted if j.spec.job_id in started_ids]
    min_known = len(started_in_feasible)
    if min_known >= upper_bound:
        return tuple(started_in_feasible)

    grouped: dict[tuple[Decimal, int], list[ReadonlyJob]] = defaultdict(list)
    for job in feasible_sorted:
        grouped[(job.spec.gpu_per_worker, int(job.spec.worker_num))].append(job)
    groups = sorted(
        grouped.items(), key=lambda kv: (kv[0][0] * kv[0][1], kv[0][1], kv[0][0])
    )

    # Each group is contiguous in the demand prefix. The cheapest 'need' jobs
    # still available give a lower bound in constant time at every branch.
    offsets = []
    prefix = [Decimal("0")]
    for (size, workers), jobs in groups:
        offsets.append(len(prefix) - 1)
        for _ in jobs:
            prefix.append(prefix[-1] + size * workers)

    def _search(
        idx: int, need: int, chosen: list[ReadonlyJob], load: Decimal
    ) -> tuple[ReadonlyJob, ...] | None:
        """Try more jobs from cheaper groups first, rejecting infeasible prefixes."""
        if need == 0:
            return tuple(chosen) if can_pack_pool(pool_caps, chosen) else None
        if idx == len(groups):
            return None
        start = offsets[idx]
        if start + need >= len(prefix) or load + (prefix[start + need] - prefix[start]) > total_cap:
            return None
        if chosen and not can_pack_pool(pool_caps, chosen):
            return None
        (size, workers), jobs = groups[idx]
        for take in range(min(len(jobs), need), -1, -1):
            result = _search(
                idx + 1, need - take, chosen + jobs[:take], load + size * workers * take
            )
            if result is not None:
                return result
        return None

    best = tuple(started_in_feasible)
    if best:
        for job in feasible_sorted:
            if job.spec.job_id not in started_ids and can_pack_pool(pool_caps, (*best, job)):
                best = (*best, job)
                break
    for target in range(len(best) + 1, upper_bound + 1):
        witness = _search(0, target, [], Decimal("0"))
        if witness is None:
            break
        best = witness
    return best


def repack_ready_hps(
    snapshot: PublicSnapshot,
    ready_hps: list[ReadonlyJob],
    started_ids: set[str],
    rel_caps: Mapping[str, Decimal],
    active_spots: Mapping[str, list[str]],
) -> dict[str, Pattern] | None:
    """Select and place HP jobs per GPU model only if total coverage can increase."""
    nodes: dict[str, list[str]] = defaultdict(list)
    jobs: dict[str, list[ReadonlyJob]] = defaultdict(list)
    for nid, node in snapshot.nodes.items():
        nodes[node.spec.gpu_model].append(nid)
    for job in ready_hps:
        jobs[job.spec.gpu_model].append(job)
    selected = {
        pool: _largest_pool_subset([rel_caps[n] for n in nodes[pool]], group, started_ids)
        for pool, group in jobs.items()
    }
    if sum(map(len, selected.values())) <= len(started_ids):
        return None

    repacked: dict[str, Pattern] = {}
    for pool, witness in selected.items():
        if not witness:
            continue
        pool_nodes = sorted(nodes[pool])
        ordered = sorted(
            witness,
            key=lambda j: (
                -float(j.spec.gpu_per_worker), -j.spec.worker_num, j.spec.submit_at, j.spec.job_id
            ),
        )
        placed = _pack_greedy(snapshot, pool_nodes, rel_caps, ordered, active_spots)
        if placed is None:
            placed = _pack_backtrack(pool_nodes, rel_caps, ordered)
        if placed is None or len(placed) != len(witness):
            return None
        repacked.update(placed)
    return repacked


def find_extensible_ready_hps(
    snapshot: PublicSnapshot,
    rel_caps: Mapping[str, Decimal],
    started_hp_patterns: Iterable[Pattern],
    ready_hps: Iterable[ReadonlyJob],
) -> tuple[str, ...]:
    """Return unstarted ready HP IDs fitting on residual released capacity."""
    post_caps = dict(rel_caps)
    started_ids: set[str] = set()
    for pat in started_hp_patterns:
        started_ids.add(pat.task_id)
        worker_size = snapshot.jobs[pat.task_id].spec.gpu_per_worker
        for nid, cnt in pat.pods:
            post_caps[nid] = post_caps[nid] - worker_size * cnt
    extensible: list[str] = []
    for job in ready_hps:
        if job.spec.job_id in started_ids:
            continue
        capacities = (
            post_caps[nid] for nid, node in snapshot.nodes.items()
            if node.spec.gpu_model == job.spec.gpu_model
        )
        if fits_pool(job, capacities):
            extensible.append(job.spec.job_id)
    return tuple(sorted(extensible))


def _spot_redo(job: ReadonlyJob) -> float:
    """Compute lost GPU ticks as total demand times unsaved progress."""
    return float(job.spec.total_demand) * float(job.unsaved_progress)


def _free_after_evictions(node: ReadonlyNode, evicted: set[str]) -> Decimal:
    """Return capacity available after whole-job evictions on this node."""
    if not evicted:
        return node.free_capacity
    return node.spec.capacity - sum(
        (placement_gpu(entry) for tid, entry in node.placements.items() if tid not in evicted),
        Decimal("0"),
    )


def compute_evictions_for_hp_pods(
    snapshot: PublicSnapshot,
    pods_by_node: Mapping[str, Decimal],
    existing_evictions: Iterable[str],
    active_spots_by_node: Mapping[str, list[str]],
) -> set[str] | None:
    """Identify additional Spot evictions needed to fit the proposed HP workers."""
    evicted = set(existing_evictions)

    for nid, need_cap in sorted(pods_by_node.items()):
        free_here = _free_after_evictions(snapshot.nodes[nid], evicted)
        if free_here >= need_cap:
            continue
        deficit = need_cap - free_here
        candidates: list[tuple[float, float, str, Decimal]] = []
        for tid in active_spots_by_node.get(nid, ()):
            if tid in evicted:
                continue
            job = snapshot.jobs[tid]
            freed = placement_gpu(snapshot.nodes[nid].placements[tid])
            redo = _spot_redo(job)
            candidates.append((redo / max(1e-9, float(freed)), redo, tid, freed))
        for _, _, tid, freed in sorted(candidates):
            evicted.add(tid)
            deficit -= freed
            if deficit <= 0:
                break
        else:
            return None
    return evicted


def reserve_placement(
    free: dict[str, Decimal], worker_size: Decimal, pods: tuple[tuple[str, int], ...]
) -> bool:
    """Deduct a complete placement only if every node has room for its workers."""
    if any(free.get(nid, 0) < worker_size * count for nid, count in pods):
        return False
    for nid, count in pods:
        free[nid] -= worker_size * count
    return True


def place_single_hp(
    snapshot: PublicSnapshot,
    job: ReadonlyJob,
    released_free: Mapping[str, Decimal],
    rem_free: Mapping[str, Decimal],
    evicted_spots: set[str],
    active_spots_by_node: Mapping[str, list[str]],
    hp_started_nodes: Container[str],
) -> Pattern | None:
    """Try to place one HP job against the capacity available after releasing Spot jobs."""
    worker_size = job.spec.gpu_per_worker
    workers = int(job.spec.worker_num)
    eligible = [
        nid
        for nid, node in snapshot.nodes.items()
        if node.spec.gpu_model == job.spec.gpu_model
        and released_free.get(nid, Decimal("0")) >= worker_size
    ]
    if sum(int(released_free[nid] // worker_size) for nid in eligible) < workers:
        return None
    free_slots = sum(
        int(max(Decimal("0"), rem_free.get(nid, Decimal("0"))) // worker_size) for nid in eligible
    )
    if free_slots >= workers:
        return _place_hp_free(snapshot, job, eligible, rem_free, hp_started_nodes)
    return _place_hp_with_evictions(
        snapshot,
        job,
        eligible,
        released_free,
        rem_free,
        evicted_spots,
        active_spots_by_node,
        hp_started_nodes,
    )


def _place_hp_free(
    snapshot: PublicSnapshot,
    job: ReadonlyJob,
    eligible: list[str],
    rem_free: Mapping[str, Decimal],
    hp_started_nodes: Container[str],
) -> Pattern | None:
    """Try a complete HP placement on currently free slots."""
    worker_size = job.spec.gpu_per_worker
    workers = int(job.spec.worker_num)
    partial = snapshot.is_partial_worker(job)

    def _free_key(nid: str) -> tuple[Any, ...]:
        """Rank free nodes by their occupancy and available slots for this worker size."""
        avail = int(max(Decimal("0"), rem_free[nid]) // worker_size)
        node_has_hp = nid in hp_started_nodes or nid in snapshot.hp_nodes
        used_now = snapshot.nodes[nid].used_capacity > 0 or nid in hp_started_nodes
        if partial:
            tier = 0 if node_has_hp else (1 if used_now else 2)
            rem_after = rem_free[nid] - Decimal(avail) * worker_size
            return (tier, float(rem_after), -avail, nid)
        is_empty = (
            0
            if (not used_now and rem_free[nid] == snapshot.nodes[nid].spec.capacity)
            else 1
        )
        return (is_empty, -avail, nid)

    chosen: dict[str, int] = defaultdict(int)
    workers_left = workers
    for nid in sorted(eligible, key=_free_key):
        take = min(workers_left, int(max(Decimal("0"), rem_free[nid]) // worker_size))
        if take > 0:
            chosen[nid] = take
            workers_left -= take
            if workers_left == 0:
                return Pattern(job.spec.job_id, 0, tuple(sorted(chosen.items())))
    return None


def _place_hp_with_evictions(
    snapshot: PublicSnapshot,
    job: ReadonlyJob,
    eligible: list[str],
    released_free: Mapping[str, Decimal],
    rem_free: Mapping[str, Decimal],
    evicted_spots: set[str],
    active_spots_by_node: Mapping[str, list[str]],
    hp_started_nodes: Container[str],
) -> Pattern | None:
    """Find a complete HP placement using free capacity and simulated Spot evictions.

    The released capacity assumes active Spot jobs can be removed. For each node,
    subtract the Spot usage that would remain after simulated evictions, then cover any
    deficit by taking the lowest redo cost per GPU first.

    Rank choices by additional redo and victim count, followed by placement tie-breaks.
    Track each victim once across nodes. Return a complete pattern or None without
    changing the caller's eviction set.
    """
    worker_size = job.spec.gpu_per_worker
    workers = int(job.spec.worker_num)
    partial = snapshot.is_partial_worker(job)

    def _eval_take(
        nid: str, take: int, simulated_evictions: set[str]
    ) -> tuple[tuple[Any, ...] | None, tuple[str, ...]]:
        """Score a proposed worker count on one node and identify the additional victims."""
        need = worker_size * take
        spot_usage = Decimal("0")
        candidates: list[tuple[float, float, str, Decimal]] = []
        for tid in active_spots_by_node.get(nid, ()):
            if tid in simulated_evictions:
                continue
            spot_job = snapshot.jobs[tid]
            used = placement_gpu(snapshot.nodes[nid].placements[tid])
            spot_usage += used
            redo = _spot_redo(spot_job)
            candidates.append((redo / max(1e-9, float(used)), redo, tid, used))
        free_now = released_free[nid] - spot_usage
        if free_now >= need:
            release_penalty = 1 if rem_free.get(nid, Decimal("0")) < need else 0
            node_has_hp = nid in hp_started_nodes or nid in snapshot.hp_nodes
            is_empty = (
                1
                if snapshot.is_full_size(nid)
                and snapshot.nodes[nid].used_capacity == 0
                and nid not in hp_started_nodes
                else 0
            )
            tier = (0 if node_has_hp else (2 if is_empty else 1)) if partial else is_empty
            return (0.0, 0, release_penalty, tier, float(free_now - need)), ()
        deficit = need - free_now
        candidates.sort()
        new_victims: list[str] = []
        new_redo = 0.0
        for _, redo, tid, used in candidates:
            new_victims.append(tid)
            new_redo += redo
            deficit -= used
            if deficit <= 0:
                break
        if deficit > 0:
            return None, ()
        return (new_redo, len(new_victims), 1, 3, float(-deficit)), tuple(new_victims)

    chosen: dict[str, int] = defaultdict(int)
    simulated_evictions = set(evicted_spots)
    slots_by_node = {nid: int(released_free[nid] // worker_size) for nid in eligible}
    workers_left = workers
    while workers_left > 0:
        best: tuple[Any, ...] | None = None
        for nid, max_slots in slots_by_node.items():
            if max_slots <= 0:
                continue
            take = min(workers_left, max_slots)
            score, new_victims = _eval_take(nid, take, simulated_evictions)
            if score is None:
                continue
            candidate = (*score, -take, nid, take, new_victims)
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        nid, take, new_victims = best[-3], best[-2], best[-1]
        chosen[nid] += take
        slots_by_node[nid] -= take
        workers_left -= take
        simulated_evictions.update(new_victims)
    return Pattern(job.spec.job_id, 0, tuple(sorted(chosen.items())))


def _pack_greedy(
    snapshot: PublicSnapshot,
    pool_nodes: list[str],
    rel_caps: Mapping[str, Decimal],
    ordered: list[ReadonlyJob],
    active_spots_by_node: Mapping[str, list[str]],
) -> dict[str, Pattern] | None:
    """Place the ordered HP jobs while tracking residual capacity and simulated evictions."""
    remaining = {nid: rel_caps[nid] for nid in pool_nodes}
    simulated_evictions: set[str] = set()
    hp_nodes: set[str] = set()
    placements: dict[str, Pattern] = {}
    for job in ordered:
        rem_free = {
            nid: remaining[nid]
            - sum(
                (
                    placement_gpu(snapshot.nodes[nid].placements[tid])
                    for tid in active_spots_by_node.get(nid, ())
                    if tid not in simulated_evictions
                ),
                Decimal("0"),
            )
            for nid in pool_nodes
        }
        pat = place_single_hp(
            snapshot, job, remaining, rem_free, simulated_evictions,
            active_spots_by_node, hp_nodes,
        )
        if pat is None:
            return None
        placements[job.spec.job_id] = pat
        for nid, cnt in pat.pods:
            remaining[nid] -= job.spec.gpu_per_worker * cnt
            hp_nodes.add(nid)
        next_evictions = compute_evictions_for_hp_pods(
            snapshot,
            {nid: rel_caps[nid] - remaining[nid] for nid in hp_nodes},
            simulated_evictions,
            active_spots_by_node,
        )
        if next_evictions is None:
            return None
        simulated_evictions = next_evictions
    return placements


def all_gangs(
    job: ReadonlyJob,
    capacities: Mapping[str, Decimal],
    check: Callable[[], None] | None = None,
) -> Iterator[Pattern]:
    """Enumerate full placements in the order required by the caller.

    Bounded reference repair counts every visit, even infeasible prefixes, in node ID
    order. Repacking tries tight nodes first and prunes insufficient suffixes.
    """
    size = job.spec.gpu_per_worker
    nodes = [(nid, int(cap // size)) for nid, cap in capacities.items() if cap >= size]
    suffix = [0] * (len(nodes) + 1)
    if check is None:
        nodes.sort(key=lambda pair: (pair[1], pair[0]))
        for pos in range(len(nodes) - 1, -1, -1):
            suffix[pos] = suffix[pos + 1] + nodes[pos][1]
    else:
        nodes.sort()
    pods: list[tuple[str, int]] = []

    def _visit(pos: int, left: int) -> Iterator[Pattern]:
        """Try the largest allocation first and restore the prefix after each branch."""
        if check is not None:
            check()
        elif suffix[pos] < left:
            return
        if left == 0:
            yield Pattern(job.spec.job_id, 0, tuple(sorted(pods)))
            return
        if pos == len(nodes):
            return
        nid, slots = nodes[pos]
        for take in range(min(slots, left), -1, -1):
            if take:
                pods.append((nid, take))
            yield from _visit(pos + 1, left - take)
            if take:
                pods.pop()

    yield from _visit(0, job.spec.worker_num)


def _pack_backtrack(
    pool_nodes: list[str],
    rel_caps: Mapping[str, Decimal],
    ordered: list[ReadonlyJob],
) -> dict[str, Pattern] | None:
    """Find the first joint placement, undoing each gang if a later one cannot fit."""
    remaining = {nid: rel_caps[nid] for nid in pool_nodes}
    placed: dict[str, Pattern] = {}

    def _backtrack(idx: int) -> bool:
        """Reserve a full gang before descending to the next job."""
        if idx == len(ordered):
            return True
        job = ordered[idx]
        for pattern in all_gangs(job, remaining):
            for nid, count in pattern.pods:
                remaining[nid] -= job.spec.gpu_per_worker * count
            placed[job.spec.job_id] = pattern
            if _backtrack(idx + 1):
                return True
            del placed[job.spec.job_id]
            for nid, count in pattern.pods:
                remaining[nid] += job.spec.gpu_per_worker * count
        return False

    return placed if _backtrack(0) else None


def compute_rem_free_map(
    snapshot: PublicSnapshot,
    cur_ev: set[str],
    cur_hp_load: Mapping[str, Decimal],
    cur_spot_starts: Iterable[Pattern],
) -> dict[str, Decimal]:
    """Compute residual free capacity after accounting for retained and starting Spot jobs."""
    spot_load: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for pat in cur_spot_starts:
        worker_size = snapshot.jobs[pat.task_id].spec.gpu_per_worker
        for nid, cnt in pat.pods:
            spot_load[nid] += worker_size * cnt
    return {
        nid: _free_after_evictions(node, cur_ev)
        - cur_hp_load.get(nid, Decimal("0"))
        - spot_load.get(nid, Decimal("0"))
        for nid, node in snapshot.nodes.items()
    }
