# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""HP service priorities and shared objective terms for encoding and selection."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from fractions import Fraction
from math import fsum
from typing import Any

from ..config import ObjectiveConfig
from .types import (
    ACTIVE_STATUSES,
    EncodedProblem,
    JobStatus,
    JobType,
    ModelError,
    Pattern,
    PreparedProblem,
    PublicSnapshot,
    ReadonlyJob,
    ScheduleAction,
)


def hp_priority_key(job: ReadonlyJob) -> tuple[float, int, str]:
    """Return canonical HP priority ordering key ``(deadline, submit, id)``."""
    return (
        job.spec.hp_deadline_at
        if job.spec.hp_deadline_at is not None
        else float("inf"),
        job.spec.submit_at,
        job.spec.job_id,
    )


def ready_hp(
    snapshot: PublicSnapshot,
    pool: str | None = None,
) -> tuple[str, ...]:
    """Return eligible waiting HP job IDs ordered by deadline, submit, ID."""
    eligible = [
        job
        for job in snapshot.jobs.values()
        if job.status == JobStatus.WAITING
        and job.spec.job_type == JobType.HP
        and job.eligible_at <= snapshot.at
        and (pool is None or job.spec.gpu_model == pool)
    ]
    eligible.sort(key=hp_priority_key)
    return tuple(job.spec.job_id for job in eligible)


def admission_vector(
    hp_order: tuple[str, ...],
    action: ScheduleAction,
) -> tuple[int, ...]:
    """Return binary indicator vector for HP jobs admitted by ``action``."""
    started = {pattern.task_id for pattern in action.starts}
    return tuple(int(task_id in started) for task_id in hp_order)


def count_hp_free_nodes(
    snapshot: PublicSnapshot,
    pods: tuple[tuple[str, int], ...],
) -> int:
    """Count distinct full-size nodes without active HP jobs touched by ``pods``."""
    nodes = {node_id for node_id, _ in pods}
    return sum(
        1
        for node_id in nodes
        if snapshot.is_full_size(node_id)
        and node_id not in snapshot.hp_nodes
    )


def count_empty_nodes(
    snapshot: PublicSnapshot,
    pods: tuple[tuple[str, int], ...],
) -> int:
    """Count distinct completely empty full-size nodes touched by ``pods``."""
    nodes = {node_id for node_id, _ in pods}
    return sum(
        1
        for node_id in nodes
        if snapshot.is_full_size(node_id)
        and snapshot.nodes[node_id].used_capacity == 0
    )


def effective_hp_whole_node_penalty(
    snapshot: PublicSnapshot,
    pool: str,
    config: ObjectiveConfig,
) -> float:
    """Return active soft whole-node HP penalty for ``pool``."""
    ramp_start = config.hp_whole_node_ramp_start
    ramp_full = config.hp_whole_node_ramp_full
    usage = snapshot.pool_usage.get(pool)
    empty_clean = len(usage.empty_nodes) if usage else 0
    factor = max(
        0.0,
        min(1.0, (ramp_start - empty_clean) / (ramp_start - ramp_full)),
    )
    return config.hp_whole_node_penalty * factor


def hp_tiebreak_bonuses(
    snapshot: PublicSnapshot,
    hp_ids: Iterable[str],
    config: ObjectiveConfig,
    ticks_per_second: int = 1,
) -> dict[str, float]:
    """Compute bounded linear wait/FIFO tiebreak bonuses for count-mode HP."""
    rank_map = {tid: idx for idx, tid in enumerate(ready_hp(snapshot))}
    bonuses = {}
    for task_id in hp_ids:
        wait = snapshot.jobs[task_id].wait_ticks / ticks_per_second
        wait_term = config.hp_wait_delta * min(wait / config.wait_horizon_s, 1.0)
        rank = rank_map.get(task_id, config.hp_fifo_max_ranks)
        fifo_term = config.hp_fifo_delta * max(0, config.hp_fifo_max_ranks - rank)
        bonuses[task_id] = wait_term + fifo_term
    return bonuses


def hp_reachable_spot_bound(
    patterns: tuple[Pattern, ...],
    hp_set: set[str],
    weights: dict[tuple[str, int], float],
) -> float:
    """Bound the Spot reward that a different HP placement could displace.

    One HP task can select one pattern, so take the worst loss over its choices.
    Multiple HP tasks can affect different nodes at once. The union covers all
    such choices and the per-task maximum counts a multi-node gang only once.
    """
    hp_nodes = [
        {node_id for node_id, _ in pattern.pods}
        for pattern in patterns
        if pattern.task_id in hp_set
    ]
    by_node: dict[str, dict[str, float]] = defaultdict(dict)
    for pattern in patterns:
        task_id = pattern.task_id
        reward = weights[(task_id, pattern.pattern_id)]
        if task_id not in hp_set and reward > 0.0:
            for node_id, _ in pattern.pods:
                prev = by_node[node_id].get(task_id, 0.0)
                if reward > prev:
                    by_node[node_id][task_id] = reward

    def _loss(nodes: set[str]) -> float:
        """Sum the best reward per task across the affected nodes, counting each task once."""
        by_task: dict[str, float] = {}
        for node_id in nodes:
            for task_id, reward in by_node.get(node_id, {}).items():
                if reward > by_task.get(task_id, 0.0):
                    by_task[task_id] = reward
        return math.fsum(by_task.values())

    if len(hp_set) == 1:
        return max((_loss(nodes) for nodes in hp_nodes), default=0.0)
    if not hp_nodes:
        return 0.0
    return _loss(set().union(*hp_nodes))


def _compute_hp_wn_penalties(
    prepared: PreparedProblem,
    effective_hp: tuple[str, ...],
    objective: ActionObjective,
) -> tuple[dict[tuple[str, int], float], dict[str, float]]:
    """Compute whole-node penalties for eligible HP patterns in the selected pool."""
    if not effective_hp:
        return {}, {}
    pool = str(prepared.pools[effective_hp[0]])
    unit_penalty = effective_hp_whole_node_penalty(
        prepared.snapshot, pool, objective.config
    )
    if unit_penalty <= 0.0:
        return {}, {}
    eff_set = set(effective_hp)
    penalties: dict[tuple[str, int], float] = {}
    max_by_task: dict[str, float] = defaultdict(float)
    for pattern in prepared.patterns:
        task_id = pattern.task_id
        if (
            task_id in eff_set
            and prepared.snapshot.is_partial_worker(prepared.snapshot.jobs[task_id])
        ):
            loss_val = unit_penalty * count_hp_free_nodes(
                prepared.snapshot, pattern.pods
            )
            penalties[(task_id, pattern.pattern_id)] = loss_val
            if loss_val > max_by_task[task_id]:
                max_by_task[task_id] = loss_val
    return penalties, max_by_task


def joint_admission_weights(
    prepared: PreparedProblem,
    spot_weights: dict[tuple[str, int], float],
    *,
    objective: ActionObjective,
) -> tuple[dict[tuple[str, int], float], dict[str, Any]]:
    """Set a common reward for each additional admitted HP task.

    Bound the possible Spot loss plus the full swing in HP bonuses and whole-node
    costs. Each HP contributes at most one bonus and one pattern penalty. Rounding
    the bound plus one up leaves at least one unit of margin for the HP count
    before secondary tie-breaking. This comparison assumes feasible assignments.
    """
    catalog_ids = {pattern.task_id for pattern in prepared.patterns}
    effective = tuple(
        tid for tid in prepared.joint_hp if tid in catalog_ids
    )
    hp_bonuses = objective.hp_tiebreak_bonuses(prepared.snapshot, effective)
    wn_penalties, wn_by_task = _compute_hp_wn_penalties(
        prepared, effective, objective
    )
    bonus_bound = math.fsum(hp_bonuses.values()) + math.fsum(
        wn_by_task.values()
    )
    spot_bound = (
        hp_reachable_spot_bound(
            prepared.patterns, set(effective), spot_weights
        )
        + bonus_bound
    )
    scale = float(math.ceil(spot_bound + 1.0))
    if not math.isfinite(scale) or scale <= spot_bound:
        raise ModelError(
            "HP_JOINT_PRECISION_EXCEEDED: no strict HP/Spot reward margin"
        )
    rewards = {tid: scale + hp_bonuses.get(tid, 0.0) for tid in effective}
    weights = {
        key: (
            rewards[key[0]] - wn_penalties.get(key, 0.0)
            if key[0] in rewards
            else val
        )
        for key, val in spot_weights.items()
    }
    metadata: dict[str, Any] = {
        "effective_hp": effective,
        "hp_scale": scale,
        "spot_bound": spot_bound,
        "hp_spot_margin": scale - spot_bound,
    }
    return weights, metadata


def check_encoded_hp_priority(encoded: EncodedProblem) -> dict[str, Any]:
    """Check the HP reward margin and binary64 resolution after encoding."""
    meta = encoded.objective_metadata
    effective = set(meta.get("effective_hp", ()))
    if encoded.objective_kind != "hp_joint" or not effective:
        return {"checked": False, "ok": True}
    scale = float(meta["hp_scale"])
    bound = float(meta["spot_bound"])
    margin = float(meta["hp_spot_margin"])
    minimum_hp = min((w for (t, _), w in encoded.weights.items() if t in effective),
                     default=scale)
    minimum_spot = meta.get("min_abs_spot_weight") or min(
        (abs(w) for (t, _), w in encoded.weights.items() if t not in effective and w),
        default=1.0,
    )
    resolution = meta["coefficient_ulp"]
    ulp_ok = resolution <= minimum_spot / 1024.0
    ok = (math.isfinite(scale) and math.isfinite(bound) and scale > bound
          and margin >= 1.0 - 1e-9 and minimum_hp > 0.0 and ulp_ok)
    return {
        "checked": True,
        "ok": ok,
        "effective_hp_count": len(effective),
        "hp_scale": scale,
        "spot_B": bound,
        "hp_spot_margin": margin,
        "min_hp_weight": minimum_hp,
        "max_abs_q": meta["max_abs_coefficient"],
        "min_pos_spot": minimum_spot,
        "ulp_max_q": resolution,
        "ulp_limit": minimum_spot / 1024.0,
        "ulp_ok": ulp_ok,
    }


class ActionObjective:
    """Pure public-state objective shared by reference, QUBO, and selection.

    Args:
        config: Frozen ``ObjectiveConfig`` parameters.
        ticks_per_second: Conversion factor from logical ticks to seconds.
    """

    def __init__(
        self,
        config: ObjectiveConfig | None = None,
        ticks_per_second: int = 1,
    ) -> None:
        """Store objective settings and the tick rate used to convert waits to seconds."""
        if ticks_per_second <= 0:
            raise ValueError("ticks_per_second must be positive")
        self.config = config or ObjectiveConfig()
        self.ticks_per_second = ticks_per_second

    def eviction_cost(self, job: ReadonlyJob) -> float:
        """Compute explicit eviction penalty ``C_i`` for an active Spot job."""
        unsaved_s = job.unsaved_progress / self.ticks_per_second
        demand = float(job.spec.total_demand)
        return (
            self.config.redo_gpu_weight * demand * unsaved_s
            + self.config.eviction_penalty
        )

    def hp_tiebreak_bonuses(
        self,
        snapshot: PublicSnapshot,
        hp_ids: Iterable[str],
    ) -> dict[str, float]:
        """Compute bounded wait and FIFO bonuses for count-mode HP tasks."""
        return hp_tiebreak_bonuses(
            snapshot, hp_ids, self.config, self.ticks_per_second
        )

    def _pattern_weight(
        self,
        snapshot: PublicSnapshot,
        pattern: Pattern,
        saturate_waiting: bool,
    ) -> float:
        """Score a Spot pattern; HP scoring happens in the joint objective."""
        job = snapshot.jobs[pattern.task_id]
        # HP patterns are priced later by joint_admission_weights() so their
        # dominant reward strictly exceeds the reachable Spot trade-off bound.
        if job.spec.job_type == JobType.HP:
            return 0.0
        demand = float(job.spec.total_demand)
        wait_s = job.wait_ticks / self.ticks_per_second
        # Use 1.0 when computing optimistic upper bounds for hold screening.
        wait_factor = (
            1.0
            if saturate_waiting and job.status == JobStatus.WAITING
            else min(wait_s / self.config.wait_horizon_s, 1.0)
        )
        service = self.config.delta * (
            1.0 + self.config.wait_gain * wait_factor
        )
        # segment_weight <= 0, so subtracting it boosts previously preempted
        # Spots to counteract repeated starvation.
        history = 0.0
        if job.exec_segments >= 1:
            extra = min(job.exec_segments - 1, self.config.segment_max_extra)
            history = -self.config.segment_weight * extra * demand
        value = service + self.config.gpu_reward * demand + history
        if job.status in ACTIVE_STATUSES:
            # Keeping an active Spot avoids eviction cost C:
            # -r*x + C*(1 - x) = C - (r + C)*x.
            value += self.eviction_cost(job)
        elif job.status == JobStatus.WAITING:
            # Mildly discourage waiting Spots from consuming empty full-size nodes.
            value -= self.config.spot_clean_node_penalty * count_empty_nodes(
                snapshot, pattern.pods
            )
        return value

    def weights(
        self,
        snapshot: PublicSnapshot,
        patterns: Iterable[Pattern],
        *,
        saturate_waiting: bool = False,
    ) -> dict[tuple[str, int], float]:
        """Compute linear QUBO reward coefficients for each ``Pattern``."""
        return {
            (pattern.task_id, pattern.pattern_id): self._pattern_weight(
                snapshot, pattern, saturate_waiting
            )
            for pattern in patterns
        }

    def score(
        self,
        snapshot: PublicSnapshot,
        action: ScheduleAction,
    ) -> float:
        """Evaluate complete-action proxy objective ``J_t(action)`` (lower is better)."""
        eligible_spots = [
            job
            for job in snapshot.jobs.values()
            if job.spec.job_type == JobType.SPOT
            and (
                job.status in ACTIVE_STATUSES
                or (
                    job.status == JobStatus.WAITING
                    and snapshot.at >= job.eligible_at
                )
            )
        ]
        started_map = {pattern.task_id: pattern for pattern in action.starts}
        eval_patterns = tuple(
            Pattern(job.spec.job_id, 0, started_map[job.spec.job_id].pods)
            if job.status == JobStatus.WAITING and job.spec.job_id in started_map
            else Pattern(job.spec.job_id, 0, ())
            for job in eligible_spots
        )
        weight_map = self.weights(snapshot, eval_patterns)
        evicted = set(action.evictions)
        value = 0.0
        for job in eligible_spots:
            tid = job.spec.job_id
            cost = self.eviction_cost(job) if job.status in ACTIVE_STATUSES else 0.0
            reward = weight_map[(tid, 0)] - cost
            retained = job.status in ACTIVE_STATUSES and tid not in evicted
            if retained or tid in started_map:
                value -= reward
            if job.status in ACTIVE_STATUSES and tid in evicted:
                value += cost
        value -= self._hp_bonus_term(snapshot, action)
        value += self._hp_whole_node_term(snapshot, action)
        return value

    def _hp_bonus_term(
        self, snapshot: PublicSnapshot, action: ScheduleAction
    ) -> float:
        """Compute the wait and FIFO bonuses for HP jobs started by the action."""
        hp_started = [
            pattern.task_id
            for pattern in action.starts
            if snapshot.jobs[pattern.task_id].spec.job_type == JobType.HP
        ]
        if not hp_started:
            return 0.0
        return math.fsum(self.hp_tiebreak_bonuses(snapshot, hp_started).values())

    def _hp_whole_node_term(
        self, snapshot: PublicSnapshot, action: ScheduleAction
    ) -> float:
        """Sum the applicable whole-node penalties for HP starts across pools."""
        pool_penalties: dict[str, float] = {}
        total = 0.0
        for pattern in action.starts:
            job = snapshot.jobs[pattern.task_id]
            if job.spec.job_type == JobType.HP and snapshot.is_partial_worker(job):
                pool = job.spec.gpu_model
                if pool not in pool_penalties:
                    pool_penalties[pool] = effective_hp_whole_node_penalty(
                        snapshot, pool, self.config
                    )
                if pool_penalties[pool] > 0.0:
                    total += pool_penalties[pool] * count_hp_free_nodes(
                        snapshot, pattern.pods
                    )
        return total


def new_hp_nodes(
    snapshot: PublicSnapshot,
    starts: tuple[Pattern, ...],
) -> set[str]:
    """Return full-size nodes newly touched by HP jobs in ``starts``."""
    return {
        node_id
        for pattern in starts
        if snapshot.jobs[pattern.task_id].spec.job_type == JobType.HP
        for node_id, _ in pattern.pods
        if snapshot.is_full_size(node_id) and node_id not in snapshot.hp_nodes
    }


def linear_whole_node_weights(
    prepared: PreparedProblem,
    weights: dict[tuple[str, int], float],
    metadata: dict[str, Any],
) -> tuple[dict[tuple[str, int], float], dict[str, Any]]:
    """Use a small linear penalty to break ties by the number of newly occupied whole nodes.

    If multiple HP tasks can touch the same new node,
    a per-pattern penalty would count it twice. Leave the weights
    unchanged and defer the tie-break to selection.

    Bound the penalty by the HP margin and the estimated gap between Spot rewards. If it
    is too small for binary64 precision, defer to selection as well. Return the weights
    and metadata describing the chosen encoding.
    """
    snapshot = prepared.snapshot
    hp_set = set(metadata["effective_hp"])
    tasks_by_node: dict[str, set[str]] = defaultdict(set)
    losses: dict[tuple[str, int], int] = {}
    for pattern in prepared.patterns:
        if pattern.task_id not in hp_set:
            continue
        touched = new_hp_nodes(snapshot, (pattern,))
        losses[(pattern.task_id, pattern.pattern_id)] = len(touched)
        for node_id in touched:
            tasks_by_node[node_id].add(pattern.task_id)

    max_loss = len(tasks_by_node)
    if not max_loss:
        return weights, {"whole_node_encoding": "constant"}
    if any(len(tasks) > 1 for tasks in tasks_by_node.values()):
        return weights, {"whole_node_encoding": "selector_shared_nodes"}

    epsilon = min(1.0, metadata["hp_spot_margin"] / (2.0 * max_loss))
    spot_weights = [
        Fraction(val)
        for (tid, _), val in weights.items()
        if tid not in hp_set and val
    ]
    if spot_weights:
        rationals = [val.limit_denominator(1_000_000) for val in spot_weights]
        common_denominator = math.lcm(*(val.denominator for val in rationals))
        approx_err = sum(
            (abs(orig - rational) for orig, rational in zip(spot_weights, rationals)),
            Fraction(0),
        )
        gap = float(Fraction(1, common_denominator) - approx_err)
        epsilon = min(epsilon, gap / (4.0 * max_loss))
    max_weight = max((abs(val) for val in weights.values()), default=0.0)
    if epsilon <= 8.0 * math.ulp(max_weight):
        return weights, {"whole_node_encoding": "selector_precision"}

    encoded = {
        key: val - epsilon * losses.get(key, 0) for key, val in weights.items()
    }
    return encoded, {
        "whole_node_encoding": "linear",
        "whole_node_epsilon": epsilon,
    }


def trial_prices(waiting: list[tuple[float, float]]) -> list[float]:
    """Return candidate GPU shadow prices derived from waiting Spot ratios."""
    return sorted({0.0, *(gain / cards for cards, gain in waiting if gain > 0.0)})


def dual_bound(
    free_gpus: float,
    waiting: list[tuple[float, float]],
    running: list[tuple[float, float]],
    price: float,
) -> float:
    """Upper-bound the gain from moves that evict at least one running gang.

    At GPU price p, relax capacity by adding p * (free + released - demand)
    to gain minus loss. For p >= 0 this can only raise a feasible move's score.
    Take all positive adjusted gains and all negative adjusted eviction costs.
    If no cost is negative, the cheapest eviction is still mandatory because
    the free-placement screen has already ruled out a gain without eviction.
    """
    adjusted = [loss - price * cards for cards, loss in running]
    negative = [val for val in adjusted if val < 0.0]
    min_eviction = fsum(negative) if negative else min(adjusted)
    return fsum(
        (
            price * free_gpus,
            *(max(0.0, gain - price * cards) for cards, gain in waiting),
            -min_eviction,
        )
    )


def dual_search_prices(
    free_gpus: float,
    waiting: list[tuple[float, float]],
    running: list[tuple[float, float]],
) -> tuple[float, float, float]:
    """Bracket the convex dual bound's minimum via binary search."""
    low = 0.0
    high = max(
        0.0, *(gain / cards for cards, gain in (*waiting, *running) if cards > 0.0)
    )
    for _ in range(35):
        price = (low + high) / 2.0
        adjusted = [(loss - price * cards, cards) for cards, loss in running]
        released = fsum(cards for val, cards in adjusted if val <= 0.0)
        if not released:
            _, released = min(adjusted, key=lambda item: (item[0], -item[1]))
        demand = fsum(cards for cards, gain in waiting if gain > price * cards)
        if fsum((free_gpus, released, -demand)) < 0.0:
            low = price
        else:
            high = price
    return (0.0, low, high)


def min_cost_to_free(
    losses: list[tuple[float, float]], deficit: float
) -> float:
    """Sound LP fractional-cover lower bound to release at least ``deficit`` GPUs."""
    if not losses:
        return float("inf") if deficit > 0.0 else 0.0
    min_single = min(loss for _, loss in losses)
    if deficit <= 1e-12 or any(loss <= 0.0 or cards <= 0.0 for cards, loss in losses):
        return min_single
    remaining_deficit = deficit
    cost = 0.0
    for cards, loss in sorted(losses, key=lambda item: item[1] / item[0]):
        take = min(cards, remaining_deficit)
        cost += loss * (take / cards)
        remaining_deficit -= take
        if remaining_deficit <= 1e-12:
            break
    if remaining_deficit > 1e-12:
        return float("inf")
    return max(cost, min_single)
