# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Screen the snapshot and prepare a bounded catalog of feasible placements."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from typing import Any

from .config import CatalogConfig
from .modeling import LocalProblem, compact_capacity_spec, ordered_patterns
from .util.admission import current_policy
from .util.guards import compact_pods, huge_spot, promote_pattern
from .util.objective import ActionObjective, ready_hp
from .util.packing import ready_hp_jobs, reserve_placement
from .util.patterns import (
    base_patterns,
    free_pattern,
    low_rollback_pattern,
    partial_hp_pattern,
    prefer_whole_node_witness,
)
from .util.pruning import (
    passes_admission,
    reduce_catalog,
    trim_with_checkpoints,
)
from .util.types import (
    ACTIVE_STATUSES,
    Budget,
    EmptyCandidateCatalogError,
    JobStatus,
    JobType,
    ModelError,
    Pattern,
    PreparedProblem,
    PublicSnapshot,
    ReadonlyJob,
    Reason,
    RoundContext,
    StageFailure,
    common_gpu_unit,
    derive_seed,
    freeze,
)


def online_variable_count(problem: LocalProblem) -> int:
    """Compute exact compact conflict-graph binary variable count."""
    ordered = ordered_patterns(problem)
    pattern_vars = {
        (item.task_id, item.pattern_id): idx for idx, item in enumerate(ordered)
    }
    rows = compact_capacity_spec(problem, pattern_vars, collect_pairs=False, ordered=ordered).rows
    return len(problem.patterns) + sum(row.rhs.bit_length() for _, row in rows)


def _assemble_patterns(
    by_task: dict[str, list[Pattern]],
    running: set[str],
    check: Callable[[], None],
) -> tuple[list[Pattern], list[int]]:
    """Flatten task groups in ID order and record the first pattern of each reference task."""
    patterns: list[Pattern] = []
    ref_indices: list[int] = []
    for tid in sorted(by_task):
        check()
        if tid in running:
            ref_indices.append(len(patterns))
        patterns.extend(by_task[tid])
    return patterns, ref_indices


def build_all_nodes_problem(
    snapshot: PublicSnapshot,
    config: CatalogConfig,
    seed: int,
    budget: Budget,
    measure: Callable[[LocalProblem], int],
    *,
    expires_at: int,
    objective: ActionObjective,
) -> LocalProblem | None:
    """Screen the full GPU pool and build a closed whole-gang candidate catalog."""
    check = budget.checkpoint
    check()
    # Admission records individual checks. Keep the pool scan and the selected
    # pool's Spot scan separate so that guard statistics retain their meaning.
    pool = min(
        (
            job.spec.gpu_model for job in snapshot.jobs.values()
            if job.status == JobStatus.WAITING and passes_admission(snapshot, job)
        ),
        default=None,
    )
    if pool is None:
        return None
    waiting = {
        job.spec.job_id
        for job in snapshot.jobs.values()
        if job.status == JobStatus.WAITING
        and job.spec.job_type == JobType.SPOT
        and job.spec.gpu_model == pool
        and passes_admission(snapshot, job)
    }
    hp = ready_hp(snapshot, pool)
    ctx = _screen_pool(snapshot, pool, hp, config, seed, check, objective)
    by_task = _enumerate_pool_tasks(ctx, waiting | set(hp))
    if not by_task:
        raise EmptyCandidateCatalogError("empty_candidate_catalog")
    protected = _reserve_spot_witnesses(ctx, waiting, hp, by_task)
    return _close_and_pack_all_nodes(
        ctx, waiting, hp, by_task, protected, budget, measure, expires_at
    )


@dataclass(frozen=True)
class _PoolScreenContext:
    """Share the pool's capacity and running gangs from enumeration through closure."""

    snapshot: PublicSnapshot
    pool: str
    capacities: dict[str, Decimal]
    free: dict[str, Decimal]
    hp_used: set[str]
    spot_tiers: dict[str, int]
    losses: dict[str, float]
    running_at: dict[str, set[str]]
    config: CatalogConfig
    seed: int
    check: Callable[[], None]
    objective: ActionObjective


def _screen_pool(
    snapshot: PublicSnapshot,
    pool: str,
    hp: tuple[str, ...],
    config: CatalogConfig,
    seed: int,
    check: Callable[[], None],
    objective: ActionObjective,
) -> _PoolScreenContext:
    """Index active Spot gangs and subtract fixed loads in one snapshot pass."""
    loads = {
        nid: Decimal(0) for nid, node in snapshot.nodes.items() if node.spec.gpu_model == pool
    }
    active = set()
    running_at = defaultdict(set)
    for tid, job in snapshot.jobs.items():
        if job.status not in ACTIVE_STATUSES:
            continue
        if job.spec.job_type == JobType.SPOT and job.spec.gpu_model == pool:
            active.add(tid)
            for nid, _ in job.placement or ():
                running_at[nid].add(tid)
        else:
            for nid, count in job.placement or ():
                if nid in loads:
                    loads[nid] += job.spec.gpu_per_worker * count
    capacities = {}
    tiers = {}
    for nid in sorted(loads):
        node = snapshot.nodes[nid]
        capacities[nid] = node.spec.capacity - loads[nid]
        if capacities[nid] < 0:
            raise ModelError("Fixed placements exceed capacity")
        non_clean = node.used_capacity > 0 or not snapshot.is_full_size(nid)
        tiers[nid] = 0 if nid in snapshot.hp_nodes else (1 if non_clean else 2)
    losses = {}
    if hp:
        running = [Pattern(tid, 0, ()) for tid in active]
        losses = {tid: w for (tid, _), w in objective.weights(snapshot, running).items()}
    return _PoolScreenContext(
        snapshot=snapshot,
        pool=pool,
        capacities=capacities,
        free={nid: snapshot.nodes[nid].free_capacity for nid in capacities},
        hp_used={nid for nid, load in loads.items() if load > 0},
        spot_tiers=tiers,
        losses=losses,
        running_at=running_at,
        config=config,
        seed=seed,
        check=check,
        objective=objective,
    )


def _enumerate_pool_tasks(
    ctx: _PoolScreenContext,
    initial_ids: set[str],
) -> dict[str, list[Pattern]]:
    """Enumerate placements per task, using topology-aware ordering for partial Spot workers."""
    by_task = {}
    policy = current_policy()
    top_k = ctx.config.top_k
    for tid in sorted(initial_ids):
        ctx.check()
        job = ctx.snapshot.jobs[tid]
        partial_spot = job.spec.job_type == JobType.SPOT and ctx.snapshot.is_partial_worker(job)
        tiers = ctx.spot_tiers if partial_spot else None
        capacities = ctx.capacities
        compact = ()
        if policy is not None and job.spec.job_type == JobType.SPOT:
            capacities, tiers = policy.route(job, capacities, tiers)
            if huge_spot(job, ctx.snapshot.profile(job)):
                compact = compact_pods(job, capacities, (), ctx.check)
                if not compact:
                    continue
        patterns = base_patterns(
            job, capacities, top_k, derive_seed(ctx.seed, ctx.snapshot.at, ctx.pool, tid),
            check=ctx.check, node_tiers=tiers,
        )
        if compact:
            eligible = [p for p in patterns if len(p.pods) == len(compact)]
            patterns = promote_pattern(job, eligible, compact, top_k)
        if job.spec.job_type == JobType.HP:
            patterns = _apply_hp_witnesses(ctx, job, patterns)
        if patterns:
            by_task[tid] = patterns
    return by_task


def _apply_hp_witnesses(
    ctx: _PoolScreenContext,
    job: ReadonlyJob,
    patterns: list[Pattern],
) -> list[Pattern]:
    """Protect the coordinated free placement before and after eviction alternatives."""
    policy = current_policy()
    top_k, check = ctx.config.top_k, ctx.check
    if policy is not None:
        patterns = policy.rank_small_hp_patterns(job, patterns, ctx.capacities, top_k, check)
    patterns = free_pattern(job, patterns, ctx.free, top_k, check)
    # The plan was built from the same snapshot, charging earlier HPs to residual
    # capacity. HP placements never use the Spot reserve or fragment masks.
    planned = policy.planned.get(job.spec.job_id) if policy is not None else None
    if planned and patterns:
        policy.chosen[job.spec.job_id] = planned
        patterns = promote_pattern(job, patterns, planned, top_k)
    if ctx.hp_used:
        patterns = prefer_whole_node_witness(job, patterns, ctx.free, ctx.hp_used, check)
    patterns = low_rollback_pattern(
        job, patterns, ctx.snapshot, ctx.capacities, top_k, check,
        objective=ctx.objective, extended_search=policy is not None,
    )
    patterns = partial_hp_pattern(
        job, patterns, ctx.snapshot, ctx.capacities, ctx.free, ctx.losses, top_k, check,
    )
    return promote_pattern(job, patterns, planned, top_k) if planned and patterns else patterns


def _free_spot_pattern(
    job: ReadonlyJob,
    patterns: list[Pattern],
    free: dict[str, Decimal],
    top_k: int,
    check: Callable[[], None],
    *,
    node_tiers: dict[str, int] | None,
) -> list[Pattern]:
    """Use the same Spot masks for residual and individual no-eviction placements."""
    policy = current_policy()
    if policy is not None:
        free, node_tiers = policy.route(job, free, node_tiers, witness=True)
        if huge_spot(job, policy.snapshot.profile(job)):
            pods = compact_pods(job, free, (), check)
            if not pods or len(pods) > min(len(p.pods) for p in patterns):
                return patterns
            eligible = [p for p in patterns if len(p.pods) == len(pods)]
            return promote_pattern(job, eligible, pods, top_k)
    return free_pattern(job, patterns, free, top_k, check, node_tiers=node_tiers)


def _reserve_spot_witnesses(
    ctx: _PoolScreenContext,
    waiting: set[str],
    optional_hp: tuple[str, ...],
    by_task: dict[str, list[Pattern]],
) -> dict[tuple[str, int], float]:
    """Promote free Spot placements and return their protection weights for catalog trimming.

    Skip this pass when an optional HP job has candidates. Otherwise visit waiting jobs
    in submission order, breaking ties by job ID. Charge each fitting first choice
    against residual capacity and update the affected node tiers.

    If the residual capacity is insufficient, try the original free capacity for that
    job alone. Update by_task in place and protect positive-gain first choices that fit
    individually. The returned keys do not imply joint feasibility.
    """
    if optional_hp and any(tid in by_task for tid in optional_hp):
        return {}
    residual = ctx.free.copy()
    residual_tiers = ctx.spot_tiers.copy()
    protected: dict[tuple[str, int], float] = {}
    ordered_wait = sorted(
        waiting & by_task.keys(),
        key=lambda tid: (ctx.snapshot.jobs[tid].spec.submit_at, tid),
    )
    gains = ctx.objective.weights(ctx.snapshot, (Pattern(tid, 0, ()) for tid in ordered_wait))
    for tid in ordered_wait:
        ctx.check()
        job = ctx.snapshot.jobs[tid]
        size = job.spec.gpu_per_worker
        partial = ctx.snapshot.is_partial_worker(job)
        patterns = _free_spot_pattern(
            job, by_task[tid], residual, ctx.config.top_k, ctx.check,
            node_tiers=residual_tiers if partial else None,
        )
        if reserve_placement(residual, size, patterns[0].pods):
            for nid, _ in patterns[0].pods:
                if (
                    residual_tiers[nid] == 2
                    and residual[nid] < ctx.snapshot.nodes[nid].spec.capacity
                ):
                    residual_tiers[nid] = 1
        else:
            patterns = _free_spot_pattern(
                job, patterns, ctx.free, ctx.config.top_k, ctx.check,
                node_tiers=ctx.spot_tiers if partial else None,
            )
        head = patterns[0]
        gain = gains.get((tid, 0), 0.0)
        if gain > 0.0 and all(ctx.free[nid] >= size * count for nid, count in head.pods):
            protected[(tid, head.pattern_id)] = gain
        by_task[tid] = patterns
    return protected


def _expand_all_nodes_closure(
    ctx: _PoolScreenContext,
    by_task: dict[str, list[Pattern]],
) -> tuple[set[str], set[str]]:
    """Include every running Spot gang touched by any node in the closure."""
    nodes = {
        nid
        for task_patterns in by_task.values()
        for p in task_patterns
        for nid, _ in p.pods
    }
    pending = deque(sorted(nodes))
    running: set[str] = set()
    while pending:
        ctx.check()
        nid = pending.popleft()
        for tid in sorted(ctx.running_at[nid] - running):
            running.add(tid)
            pods = ctx.snapshot.jobs[tid].placement or ()
            by_task[tid] = [Pattern(tid, 0, pods)]
            for pod_nid, _ in pods:
                if pod_nid not in nodes:
                    nodes.add(pod_nid)
                    pending.append(pod_nid)
    return nodes, running


def _close_and_pack_all_nodes(
    ctx: _PoolScreenContext,
    waiting: set[str],
    hp: tuple[str, ...],
    by_task: dict[str, list[Pattern]],
    protected_spot: dict[tuple[str, int], float],
    budget: Budget,
    measure: Callable[[LocalProblem], int],
    expires_at: int,
) -> LocalProblem:
    """Close the gang catalog before applying the variable budget and pruning."""
    snapshot, pool, check = ctx.snapshot, ctx.pool, ctx.check
    nodes, running = _expand_all_nodes_closure(ctx, by_task)
    waiting.intersection_update(by_task)
    pod_sizes = {tid: snapshot.jobs[tid].spec.gpu_per_worker for tid in set(by_task)}
    # Closure includes every running Spot on these nodes. Their fixed loads
    # therefore match the values computed for the full pool.
    capacities = {nid: ctx.capacities[nid] for nid in sorted(nodes)}
    patterns, ref_indices = _assemble_patterns(by_task, running, check)
    for pattern in patterns:
        gpu_req = pod_sizes[pattern.task_id]
        if any(gpu_req * cnt > capacities[nid] for nid, cnt in pattern.pods):
            raise ModelError("Full-pool pattern conflicts with fixed capacity")
    pool_cap = sum(
        (snapshot.nodes[nid].spec.capacity for nid in ctx.capacities), Decimal("0")
    )
    unit = common_gpu_unit([*capacities.values(), *pod_sizes.values(), pool_cap])
    problem = LocalProblem(
        patterns=patterns,
        remaining_capacity=capacities,
        gpu_unit=unit,
        reference_pattern_indices=ref_indices,
        snapshot=snapshot,
        running_spot=tuple(sorted(running)),
        waiting_spot=tuple(sorted(waiting)),
        pod_sizes=pod_sizes,
        pools=dict.fromkeys(pod_sizes, pool),
        expires_at=expires_at,
        joint_hp=hp,
        protected_spot_patterns=protected_spot,
    )
    limit = ctx.config.max_binary_variables
    if budget.deadline_ns is None and all(map(isfinite, protected_spot.values())):
        problem = reduce_catalog(problem, limit, measure, ctx.objective)
    else:
        problem = trim_with_checkpoints(problem, limit, check, measure)
    used_nodes = {nid for p in problem.patterns for nid, _ in p.pods}
    problem.remaining_capacity = {
        nid: cap
        for nid, cap in problem.remaining_capacity.items()
        if nid in used_nodes
    }
    check()
    return problem


class LocalPreprocessor:  # pylint: disable=too-few-public-methods
    """Preprocessing stage turning a snapshot into a bounded ``PreparedProblem``."""

    def __init__(
        self,
        config: CatalogConfig,
        *,
        objective: ActionObjective,
    ) -> None:
        """Store catalog limits and the objective used to rank candidate placements."""
        self.config = config
        self.objective = objective

    def _hp_lower_bound_failure(
        self, snapshot: PublicSnapshot
    ) -> StageFailure | None:
        """Check the HP-only lower bound before enumerating patterns when no Spot jobs compete."""
        if any(
            j.spec.job_type == JobType.SPOT
            and j.status in (*ACTIVE_STATUSES, JobStatus.WAITING)
            for j in snapshot.jobs.values()
        ):
            return None
        ready = ready_hp_jobs(snapshot)
        if not ready:
            return None
        pool = min(j.spec.gpu_model for j in ready)
        free = [
            n.free_capacity
            for n in snapshot.nodes.values()
            if n.spec.gpu_model == pool
        ]
        requests = [j.spec for j in ready if j.spec.gpu_model == pool]
        slots = {
            size: sum(int(cap // size) for cap in free)
            for size in {spec.gpu_per_worker for spec in requests}
        }
        minimum = sum(slots[spec.gpu_per_worker] >= spec.worker_num for spec in requests)
        if minimum > self.config.max_binary_variables:
            return StageFailure(
                Reason.LOCAL_BUDGET_EXCEEDED,
                f"HP_TASK_BIT_LOWER_BOUND: {minimum} > "
                f"{self.config.max_binary_variables}",
            )
        return None

    def prepare(
        self,
        snapshot: PublicSnapshot,
        context: RoundContext,
        *,
        expires_at: int,
    ) -> PreparedProblem | StageFailure:
        """Build a bounded local candidate problem or return ``StageFailure``."""
        if context.key != snapshot.key:
            return StageFailure(Reason.SNAPSHOT_MISMATCH)
        try:
            context.check()
            if context.budget.deadline_ns is not None:
                lb_fail = self._hp_lower_bound_failure(snapshot)
                if lb_fail is not None:
                    return lb_fail
            problem = build_all_nodes_problem(
                snapshot,
                self.config,
                context.seed,
                context.budget,
                online_variable_count,
                expires_at=expires_at,
                objective=self.objective,
            )
            if problem is None:
                return StageFailure(Reason.NO_OPPORTUNITY)
            if len(problem.patterns) == len(problem.running_spot):
                return StageFailure(
                    Reason.NO_PATTERN,
                    "No waiting patterns within variable budget",
                )
            return self._pack_prepared(snapshot, problem)
        except (TimeoutError, ModelError, ValueError) as exc:
            return self._failure_from_exception(exc)

    @staticmethod
    def _failure_from_exception(exc: Exception) -> StageFailure:
        """Translate catalog exceptions into stage failures for the scheduler fallback path."""
        if isinstance(exc, EmptyCandidateCatalogError):
            return StageFailure(Reason.NO_OPPORTUNITY, str(exc))
        if isinstance(exc, TimeoutError):
            return StageFailure(Reason.LOCAL_BUDGET_EXCEEDED)
        msg = str(exc)
        reason = Reason.LOCAL_BUDGET_EXCEEDED if "BUDGET" in msg else Reason.NO_PATTERN
        return StageFailure(reason, msg)

    @staticmethod
    def _pack_prepared(
        snapshot: PublicSnapshot,
        problem: LocalProblem,
    ) -> PreparedProblem:
        """Attach scope and candidate counts to the prepared local problem."""
        diagnostics: dict[str, Any] = {
            "node_selection": (
                "hp_joint_all_nodes" if problem.joint_hp else "all_nodes"
            ),
            "modeled_nodes": len(problem.remaining_capacity),
            "candidate_patterns": len(problem.patterns),
            "local_tasks": len({p.task_id for p in problem.patterns}),
        }
        if problem.retention_certificate is not None:
            diagnostics["spot_retention_certificate"] = problem.retention_certificate
        if problem.protected_spot_patterns:
            diagnostics["protected_spot_witnesses"] = tuple(
                p.task_id
                for p in problem.patterns
                if (p.task_id, p.pattern_id) in problem.protected_spot_patterns
            )
        return PreparedProblem(
            snapshot=snapshot,
            patterns=tuple(problem.patterns),
            expires_at=problem.expires_at,
            remaining_capacity=freeze(problem.remaining_capacity),
            gpu_unit=problem.gpu_unit,
            reference_pattern_indices=tuple(problem.reference_pattern_indices),
            running_spot=problem.running_spot,
            waiting_spot=problem.waiting_spot,
            pod_sizes=freeze(problem.pod_sizes),
            pools=freeze(problem.pools),
            diagnostics=freeze(diagnostics),
            joint_hp=problem.joint_hp,
        )
