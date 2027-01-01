# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Reference fallback and initial feasible witnesses for the local model."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from math import fsum
from typing import Any

from ..modeling import encode_selection
from .admission import current_policy
from .objective import ActionObjective, new_hp_nodes, ready_hp
from .packing import (
    all_gangs, compute_released_capacities, compute_rem_free_map, fits_pool, reserve_placement,
)
from .types import (
    ACTIVE_STATUSES,
    Budget,
    EncodedProblem,
    FrozenMap,
    JobStatus,
    JobType,
    Pattern,
    PreparedProblem,
    PublicSnapshot,
    ReadonlyJob,
    ReferencePlan,
    RoundContext,
    ScheduleAction,
    freeze,
)
from .validation import SLOValidator, hp_hold_certificate


class LightweightReferencePolicy:
    """Deterministic HP-first Best-Fit heuristic with transactional Spot preemption."""

    def __init__(
        self,
        objective: ActionObjective,
        ticks_per_second: int = 1,
    ) -> None:
        """Store the scoring policy and tick rate for reference planning."""
        self.objective = objective
        self.ticks_per_second = ticks_per_second

    @staticmethod
    def _place_best_fit(
        snapshot: PublicSnapshot,
        job: ReadonlyJob,
        free: dict[str, Decimal],
        context: RoundContext,
    ) -> Pattern | None:
        """Plan against admission limits, charging physical capacity only on success."""
        context.check()
        allowed = {
            nid: free[nid] for nid, node in snapshot.nodes.items()
            if node.spec.gpu_model == job.spec.gpu_model
        }
        policy = current_policy()
        if policy is not None and job.spec.job_type == JobType.SPOT:
            if not policy.allows(snapshot, job) or policy.cooldown(job) > snapshot.at:
                return None
            allowed = policy.capacities(job, allowed)
        if not fits_pool(job, allowed.values()):
            return None

        # The tightest fitting node remains tightest until it cannot fit another worker.
        size = job.spec.gpu_per_worker
        left = job.spec.worker_num
        pods = []
        for nid in sorted(allowed, key=lambda n: (allowed[n], n)):
            take = min(left, int(allowed[nid] // size))
            if take:
                for _ in range(take):
                    context.check()
                pods.append((nid, take))
                left -= take
                if not left:
                    break
        for nid, count in pods:
            free[nid] -= size * count
        return Pattern(job.spec.job_id, 0, tuple(pods))

    def _try_place_hp(
        self,
        snapshot: PublicSnapshot,
        job: ReadonlyJob,
        free: dict[str, Decimal],
        evictions: set[str],
        context: RoundContext,
    ) -> Pattern | None:
        """Commit only a complete HP placement and its necessary whole-job evictions."""
        pattern = self._place_best_fit(snapshot, job, free, context)
        if pattern is not None:
            return pattern

        compatible = {
            nid for nid, node in snapshot.nodes.items()
            if node.spec.gpu_model == job.spec.gpu_model
            and node.spec.capacity >= job.spec.gpu_per_worker
        }
        candidates = sorted(
            (
                spot for spot in snapshot.jobs.values()
                if spot.status in ACTIVE_STATUSES
                and spot.spec.job_type == JobType.SPOT
                and spot.spec.gpu_model == job.spec.gpu_model
                and spot.spec.job_id not in evictions
                and any(nid in compatible for nid, _ in spot.placement or ())
            ),
            key=lambda spot: (
                self.objective.eviction_cost(spot),
                spot.spec.total_demand * spot.unsaved_progress,
                spot.spec.job_id,
            ),
        )
        trial = free.copy()
        victims = []
        for spot in candidates:
            context.check()
            for nid, count in spot.placement or ():
                trial[nid] += spot.spec.gpu_per_worker * count
            victims.append(spot)
            pattern = self._place_best_fit(snapshot, job, trial, context)
            if pattern is not None:
                break
        else:
            return None

        # A timeout during restoration must leave both caller-owned collections intact.
        retained = []
        for spot in reversed(victims):
            context.check()
            if not reserve_placement(trial, spot.spec.gpu_per_worker, spot.placement or ()):
                retained.append(spot.spec.job_id)
        free.update(trial)
        evictions.update(retained)
        return pattern

    def fill_spot(
        self,
        snapshot: PublicSnapshot,
        action: ScheduleAction,
        context: RoundContext,
    ) -> ScheduleAction:
        """Extend an action with eligible Spot starts in submission order.

        Account for planned evictions and starts before placing new jobs. Skip pools
        with unserved eligible HP jobs. Within other pools, use best fit and break equal
        submission times by job ID.

        Return an action with the original eviction set. If the budget expires, retain
        the Spot starts already placed.
        """
        free = compute_rem_free_map(snapshot, set(action.evictions), {}, action.starts)
        starts = list(action.starts)
        started = {pattern.task_id for pattern in starts}
        blocked = {
            job.spec.gpu_model
            for job in snapshot.jobs.values()
            if job.spec.job_type == JobType.HP
            and job.status == JobStatus.WAITING
            and snapshot.at >= job.eligible_at
            and job.spec.job_id not in started
        }
        waiting_spots = sorted(
            (
                job
                for job in snapshot.jobs.values()
                if job.status == JobStatus.WAITING
                and job.spec.job_type == JobType.SPOT
                and snapshot.at >= job.eligible_at
                and job.spec.job_id not in started
            ),
            key=lambda job: (job.spec.submit_at, job.spec.job_id),
        )
        try:
            for job in waiting_spots:
                context.check()
                if job.spec.gpu_model in blocked:
                    continue
                pattern = self._place_best_fit(snapshot, job, free, context)
                if pattern is not None:
                    starts.append(pattern)
        except TimeoutError:
            pass
        return replace(action, starts=tuple(starts))

    def propose(
        self,
        snapshot: PublicSnapshot,
        context: RoundContext,
    ) -> tuple[ScheduleAction, FrozenMap]:
        """Construct a deterministic reference action and planning diagnostics.

        Return an empty action immediately when the HP capacity check certifies a hold.
        Otherwise process eligible HP jobs in priority order, trying free placement
        before speculative Spot preemption.

        Keep completed HP placements if the HP pass times out and record that timeout.
        Fill remaining eligible pools with Spot jobs and return the resulting action and
        frozen diagnostics.
        """
        context.check(snapshot)
        hold = ScheduleAction(
            snapshot.at, snapshot.structural_revision, snapshot.at + self.ticks_per_second, (), ()
        )
        if hp_hold_certificate(snapshot.jobs, snapshot.nodes, snapshot.at, context.check):
            return hold, freeze({"reference_timeout": False, "hp_capacity_certified_hold": True})
        free = {nid: node.free_capacity for nid, node in snapshot.nodes.items()}
        starts: list[Pattern] = []
        evictions: set[str] = set()
        timed_out = False
        try:
            for tid in ready_hp(snapshot):
                context.check()
                pattern = self._try_place_hp(snapshot, snapshot.jobs[tid], free, evictions, context)
                if pattern is not None:
                    starts.append(pattern)
        except TimeoutError:
            timed_out = True
        action = replace(hold, starts=tuple(starts), evictions=tuple(sorted(evictions)))
        action = self.fill_spot(snapshot, action, context)
        return action, freeze({"reference_timeout": timed_out})


def repair_hp(
    snapshot: PublicSnapshot,
    original: ScheduleAction,
    validator: SLOValidator,
    budget: Budget | None = None,
    *,
    objective: ActionObjective,
    max_states: int = 10000,
) -> tuple[ScheduleAction, str]:
    """Search for a reference action that starts every eligible waiting HP gang.

    Enumerate complete placements on capacity left after active HP jobs. At each
    complete assignment, retain compatible Spot placements and validate both physical
    feasibility and HP coverage. Stop at the first valid witness.

    Return the action and status found on success. Return the original action with
    search_exhausted if no witness exists, or budget_exhausted if the state limit or
    time budget interrupts the search.
    """
    if budget is not None and budget.remaining_ms() <= 0:
        return original, "budget_exhausted"
    waiting_hp = _order_repair_hp(snapshot)
    free = compute_released_capacities(snapshot)
    active_spots = [
        job for job in snapshot.jobs.values()
        if job.status in ACTIVE_STATUSES and job.spec.job_type == JobType.SPOT
    ]
    count = 0

    def _check() -> None:
        """Count search states and enforce both the state limit and the time budget."""
        nonlocal count
        count += 1
        if count > max_states:
            raise TimeoutError("HP repair state limit reached")
        if budget is not None:
            budget.checkpoint()

    def _evaluate_leaf(
        caps: dict[str, Decimal], starts: list[Pattern]
    ) -> ScheduleAction | None:
        """Resolve Spot conflicts and accept the first valid complete placement."""
        evictions = _evict_conflicting_spots(caps, active_spots, objective)
        action = ScheduleAction(
            snapshot.at,
            snapshot.structural_revision,
            original.expires_at,
            tuple(starts),
            tuple(sorted(evictions)),
        )
        report = validator.validate(snapshot, action)
        return action if report.is_valid() and report.hp_service_ok else None

    def _search(
        pos: int, caps: dict[str, Decimal], starts: list[Pattern]
    ) -> ScheduleAction | None:
        """Return the first validated placement of every remaining HP job."""
        _check()
        if pos == len(waiting_hp):
            return _evaluate_leaf(caps, starts)
        job = waiting_hp[pos]
        pool_caps = {
            nid: cap
            for nid, cap in caps.items()
            if snapshot.nodes[nid].spec.gpu_model == job.spec.gpu_model
        }
        for pattern in all_gangs(job, pool_caps, _check):
            trial = dict(caps)
            for nid, cnt in pattern.pods:
                trial[nid] -= job.spec.gpu_per_worker * cnt
            result = _search(pos + 1, trial, starts + [pattern])
            if result is not None:
                return result
        return None

    try:
        found = _search(0, free, [])
    except TimeoutError:
        return original, "budget_exhausted"
    return (found, "found") if found is not None else (original, "search_exhausted")


def _order_repair_hp(snapshot: PublicSnapshot) -> list[ReadonlyJob]:
    """Order eligible waiting HP jobs for the bounded repair search."""
    waiting_hp = [
        job
        for job in snapshot.jobs.values()
        if job.status == JobStatus.WAITING
        and job.spec.job_type == JobType.HP
        and snapshot.at >= job.eligible_at
    ]
    compat: dict[tuple[str, Decimal], int] = {}
    for job in waiting_hp:
        key = (job.spec.gpu_model, job.spec.gpu_per_worker)
        if key not in compat:
            compat[key] = sum(
                node.spec.gpu_model == key[0] and node.spec.capacity >= key[1]
                for node in snapshot.nodes.values()
            )
    waiting_hp.sort(
        key=lambda job: (
            compat[(job.spec.gpu_model, job.spec.gpu_per_worker)],
            -job.spec.total_demand,
            job.spec.job_id,
        )
    )
    return waiting_hp


def _evict_conflicting_spots(
    caps: dict[str, Decimal],
    active_spots: list[ReadonlyJob],
    objective: ActionObjective,
) -> set[str]:
    """Keep compatible Spot placements in descending eviction-cost order and return the victims."""
    evictions: set[str] = set()
    remaining = dict(caps)
    ordered = sorted(
        active_spots,
        key=lambda job: (-objective.eviction_cost(job), job.spec.job_id),
    )
    for job in ordered:
        if not reserve_placement(remaining, job.spec.gpu_per_worker, job.placement or ()):
            evictions.add(job.spec.job_id)
    return evictions


class ReferencePlanner:  # pylint: disable=too-few-public-methods
    """Validate lightweight reference actions and run bounded HP repair."""

    def __init__(
        self,
        policy: LightweightReferencePolicy,
        validator: SLOValidator,
    ) -> None:
        """Configure the reference planner and action validator."""
        self.policy = policy
        self.validator = validator

    def plan(
        self,
        snapshot: PublicSnapshot,
        context: RoundContext,
    ) -> ReferencePlan:
        """Compute a physically validated ``ReferencePlan`` for ``snapshot``."""
        context.check(snapshot)
        action, diagnostics = self.policy.propose(snapshot, context)
        validation = self.validator.validate(snapshot, action)
        status = "not_needed"
        if not validation.is_valid():
            action = ScheduleAction(
                snapshot.at,
                snapshot.structural_revision,
                action.expires_at,
                (),
                (),
            )
            validation = self.validator.validate(snapshot, action)
        certified_hold = bool(
            diagnostics.get("hp_capacity_certified_hold", False)
        )
        if not validation.hp_service_ok and not certified_hold:
            action, status = repair_hp(
                snapshot,
                action,
                self.validator,
                context.budget,
                objective=self.policy.objective,
            )
            if status == "found":
                action = self.policy.fill_spot(snapshot, action, context)
            validation = self.validator.validate(snapshot, action)
        elif not validation.hp_service_ok and certified_hold:
            status = "capacity_certified_hold"
        return ReferencePlan(
            action=action,
            hp_missing=validation.hp_missing,
            all_hp_served=validation.is_valid() and validation.hp_service_ok,
            repair_status=status,
            diagnostics=diagnostics,
        )


def no_eviction_witness(
    prepared: PreparedProblem,
    encoded: EncodedProblem,
) -> tuple[int, ...] | None:
    """Pack HP then positive-gain Spot into real free capacity from retained patterns.

    Args:
        prepared: Prepared local scheduling problem.
        encoded: Encoded QUBO problem containing variable layout and weights.

    Returns:
        tuple[int, ...] | None: Feasible binary bitstring, or ``None`` if no
        zero-eviction addition can be made.
    """
    model = encoded.solver_input
    snapshot = prepared.snapshot
    modeled_hp = set(encoded.objective_metadata.get("effective_hp", ()))
    hp_order = {
        task: rank for rank, task in enumerate(ready_hp(snapshot)) if task in modeled_hp
    }
    waiting = set(prepared.waiting_spot) | hp_order.keys()
    patterns = encoded.decode_map.patterns
    whole_node = "whole_node_encoding" in encoded.objective_metadata
    candidates = sorted(
        (
            key
            for key in patterns
            if key[0] in waiting and encoded.weights[key] > 0
        ),
        key=lambda key: (
            hp_order.get(key[0], len(hp_order)),
            -encoded.weights[key],
            len(new_hp_nodes(snapshot, (patterns[key],)))
            if whole_node
            else 0,
            key,
        ),
    )
    if not candidates:
        return None
    free = {
        nid: snapshot.nodes[nid].free_capacity
        for key in candidates
        for nid, _ in patterns[key].pods
    }
    started: set[str] = set()
    additions: list[int] = []
    for key in candidates:
        task = key[0]
        if task in started:
            continue
        gpu = snapshot.jobs[task].spec.gpu_per_worker
        pods = patterns[key].pods
        if reserve_placement(free, gpu, pods):
            started.add(task)
            additions.append(model.layout.task_pattern_vars[key])
    if not additions or (hp_order and not hp_order.keys() & started):
        return None
    held = [
        idx
        for idx in model.layout.task_pattern_vars.values()
        if model.reference_bits[idx]
    ]
    return tuple(encode_selection(model, held + additions))


def _reserve_rows(free: list[int], demand: dict[int, int]) -> bool:
    """Reserve a pattern on the original integer rows, including peeled conflicts."""
    if any(amount > free[row] for row, amount in demand.items()):
        return False
    for row, amount in demand.items():
        free[row] -= amount
    return True


def _pick_best_hp_candidate(
    model: Any,
    tid: str,
    selected: set[int],
    running: set[int],
    free: list[int],
    uses: dict[int, dict[int, int]],
    weights: dict[int, float],
    pattern_nodes: dict[int, set[str]],
    touched: set[str],
    whole_node: bool,
) -> tuple[int, list[int], set[int]] | None:
    """Compare HP patterns by the changes needed to resolve overloaded rows."""
    best: tuple[int, list[int], set[int]] | None = None
    best_rank: Any = None
    for var_idx in model.task_groups.get(tid, ()):
        over = {
            row_idx
            for row_idx, amount in uses[var_idx].items()
            if amount > free[row_idx]
        }
        kicked = {
            victim
            for victim in selected & running
            if over.intersection(uses[victim])
        }
        trial = free.copy()
        for victim in kicked:
            for row, amount in uses[victim].items():
                trial[row] += amount
        if not _reserve_rows(trial, uses[var_idx]):
            continue
        removed = set()
        for victim in sorted(kicked, key=lambda v: (-weights[v], v)):
            if not _reserve_rows(trial, uses[victim]):
                removed.add(victim)
        gain = weights[var_idx] - fsum(weights[v] for v in sorted(removed))
        rank: Any = (
            (gain, -len(pattern_nodes[var_idx] - touched), -var_idx)
            if whole_node
            else (gain, -var_idx)
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = (var_idx, trial, removed)
    return best


def _fill_positive_spots(
    prepared: PreparedProblem,
    indices: Mapping[tuple[str, int], int],
    weights: dict[int, float],
    selected: set[int],
    free: list[int],
    uses: dict[int, dict[int, int]],
) -> None:
    """Fill remaining capacity with positive-weight Spot patterns for unselected tasks."""
    occupied_tasks = {tid for (tid, _), idx in indices.items() if idx in selected}
    spot_vars = [
        (tid, idx)
        for (tid, _), idx in indices.items()
        if prepared.snapshot.jobs[tid].spec.job_type == JobType.SPOT
        and weights[idx] > 0
    ]
    for tid, var_idx in sorted(spot_vars, key=lambda item: (-weights[item[1]], item[1])):
        if tid not in occupied_tasks and _reserve_rows(free, uses[var_idx]):
            occupied_tasks.add(tid)
            selected.add(var_idx)


def greedy_witness(
    prepared: PreparedProblem,
    encoded: EncodedProblem,
) -> tuple[int, ...]:
    """Build a binary starting point for the solver from the reference selection.

    Track loads against original capacity rows when available. Visit HP jobs in ready
    order and choose the feasible pattern with the best net gain after restoring
    compatible running Spot jobs.

    Fill remaining capacity with positive-weight Spot placements for unselected jobs.
    Return encoded bits including auxiliary variables. The caller validates the decoded
    action before using it.
    """
    model = encoded.solver_input
    indices = model.layout.task_pattern_vars
    weights = {idx: encoded.weights[key] for key, idx in indices.items()}
    whole_node = "whole_node_encoding" in encoded.objective_metadata
    pattern_nodes = (
        {
            idx: new_hp_nodes(prepared.snapshot, (encoded.decode_map.patterns[key],))
            for key, idx in indices.items()
        }
        if whole_node
        else {}
    )
    touched: set[str] = set()
    uses: dict[int, dict[int, int]] = {idx: {} for idx in indices.values()}
    capacity_rows = model.original_capacity_rows or model.constraints
    free = [row.rhs for row in capacity_rows]
    for row_idx, row in enumerate(capacity_rows):
        for var_idx, amount in row.coefficients.items():
            if var_idx in uses:
                uses[var_idx][row_idx] = amount
    selected = {idx for idx in uses if model.reference_bits[idx]}
    running = {
        idx
        for tid in prepared.running_spot
        for idx in model.task_groups.get(tid, ())
    }
    for var_idx in selected:
        for row, amount in uses[var_idx].items():
            free[row] -= amount
    for tid in ready_hp(prepared.snapshot):
        best = _pick_best_hp_candidate(
            model, tid, selected, running, free, uses, weights, pattern_nodes, touched, whole_node
        )
        if best is not None:
            var_idx, free, removed = best
            selected.difference_update(removed)
            selected.add(var_idx)
            if whole_node:
                touched.update(pattern_nodes[var_idx])
    _fill_positive_spots(prepared, indices, weights, selected, free, uses)
    return tuple(encode_selection(model, selected))


def build_initial_witness(
    prepared: PreparedProblem,
    encoded: EncodedProblem,
) -> tuple[tuple[int, ...] | None, str | None]:
    """Choose the lower-energy feasible start, preferring no eviction on ties."""
    model = encoded.solver_input
    effective_hp = encoded.objective_metadata.get("effective_hp", ())
    candidates: list[tuple[float, tuple[int, ...], str]] = []
    bits_no_ev = no_eviction_witness(prepared, encoded)
    if bits_no_ev is not None:
        candidates.append((model.energy(bits_no_ev), bits_no_ev, "no_eviction"))
    if effective_hp:
        bits_hp = greedy_witness(prepared, encoded)
        if any(
            bits_hp[idx]
            for task in effective_hp
            for idx in model.task_groups.get(task, ())
        ):
            candidates.append((model.energy(bits_hp), bits_hp, "hp_preemption"))
    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[0][2]
