# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Select a feasible action, complete HP placements and refine Spot decisions."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

from .modeling import decode_selected_action, encode_selection
from .solver import validate_bits
from .util.guards import is_small_waiting_spot
from .util.objective import (
    ActionObjective,
    admission_vector,
    new_hp_nodes,
    ready_hp,
)
from .util.packing import (
    compute_evictions_for_hp_pods,
    compute_released_capacities,
    compute_rem_free_map,
    find_extensible_ready_hps,
    place_single_hp,
    ready_hp_jobs,
    repack_ready_hps,
    reserve_placement,
)
from .util.types import (
    ACTIVE_STATUSES,
    Decision,
    EncodedProblem,
    JobStatus,
    JobType,
    ModelError,
    Pattern,
    PreparedProblem,
    PublicSnapshot,
    ReadonlyJob,
    Reason,
    RoundContext,
    ScheduleAction,
    SnapshotMismatchError,
    SolverResult,
    StageFailure,
    freeze,
    placement_gpu,
)
from .util.validation import SLOValidator, retain_unneeded_evictions


def canonical_key(action: ScheduleAction) -> tuple[Any, ...]:
    """Return a canonical hashable identity key for deduplicating actions."""
    return (
        tuple((p.task_id, p.pods) for p in action.starts),
        action.evictions,
    )


def decode_online(
    bits: list[int] | tuple[int, ...],
    encoded: EncodedProblem,
) -> ScheduleAction:
    """Decode binary solver output using only ``encoded.decode_map``."""
    dmap = encoded.decode_map
    return decode_selected_action(
        bits,
        dmap.task_pattern_vars,
        dmap.patterns,
        dmap.running_spot,
        dmap.waiting_tasks,
        dmap.key,
        dmap.expires_at,
    )


@dataclass
class _SelectionState:
    """Best feasible action and distinct candidates considered in one round."""

    snapshot: PublicSnapshot
    prepared: PreparedProblem
    encoded: EncodedProblem
    context: RoundContext
    hp_order: tuple[str, ...]
    reason: Reason
    diagnostics: dict[str, Any] = field(default_factory=dict)
    selected: ScheduleAction | None = None
    selected_admission: tuple[int, ...] = ()
    hp_missing: tuple[str, ...] = ()
    best_score: float | None = None
    processing: str = "reference"
    cleanup_index: int | None = None
    considered: int = 0
    seen: set[tuple[Any, ...]] = field(default_factory=set)
    cleanup_records: list[dict[str, Any]] = field(default_factory=list)


class CandidateSelector:  # pylint: disable=too-few-public-methods
    """Decode, validate, clean up, and select the best feasible action."""

    def __init__(
        self,
        validator: SLOValidator,
        objective: ActionObjective,
        *,
        rounding_tolerance: float = 1e-9,
    ) -> None:
        """Configure physical validation and the score tolerance for equivalent actions."""
        self.validator = validator
        self.objective = objective
        self.tolerance = rounding_tolerance

    def select(
        self,
        snapshot: PublicSnapshot,
        prepared: PreparedProblem,
        encoded: EncodedProblem,
        solved: SolverResult,
        context: RoundContext,
    ) -> Decision | StageFailure:
        """Select the strictly best physically valid action from solver samples."""
        if context.key != snapshot.key:
            raise SnapshotMismatchError("Selection snapshot key mismatch")
        reason = {
            "timeout": Reason.SOLVER_TIMEOUT,
            "ok": Reason.SOLVER_EMPTY,
            "empty": Reason.SOLVER_EMPTY,
            "infeasible": Reason.MODEL_INFEASIBLE,
        }.get(solved.status, Reason.SOLVER_UNAVAILABLE)
        state = _SelectionState(
            snapshot, prepared, encoded, context,
            ready_hp(snapshot) if prepared.joint_hp else (), reason,
        )
        if solved.status in ("ok", "timeout"):
            polished = set(map(tuple, solved.diagnostics.get("polished_candidates", ())))
            try:
                for sample in solved.samples:
                    context.check(snapshot)
                    self._evaluate_one_sample(state, sample, polished)
            except TimeoutError:
                if state.selected is None:
                    state.reason = Reason.SELECTION_TIMEOUT
        if state.selected is None:
            return StageFailure(state.reason, str(state.diagnostics.get("rejected_sample", "")))
        return self._finalize_decision(state, solved)

    def _consider(
        self,
        state: _SelectionState,
        action: ScheduleAction,
        score: float,
        processing: str,
        hp_missing: tuple[str, ...],
        cleanup_idx: int | None = None,
    ) -> None:
        """Update the current best action and its selection metadata in place.

        Joint selection compares HP admission priority and score, then uses newly
        occupied HP nodes to break eligible ties. Spot-only selection minimizes score
        and uses a canonical action key for ties within tolerance.

        A canonical Spot tie changes the placement but keeps the original score.
        """
        admission = admission_vector(state.hp_order, action) if state.hp_order else ()
        current = state.selected
        if current is not None:
            assert state.best_score is not None
            # HP count takes precedence over score, including for cleanup proposals.
            hp_delta = sum(admission) - sum(state.selected_admission)
            better_score = score < state.best_score - self.tolerance
            tied = abs(score - state.best_score) <= self.tolerance
            if hp_delta < 0:
                return
            if hp_delta == 0 and not better_score:
                if not tied:
                    return
                if state.prepared.joint_hp:
                    if len(new_hp_nodes(state.snapshot, action.starts)) >= len(
                        new_hp_nodes(state.snapshot, current.starts)
                    ):
                        return
                elif canonical_key(action) < canonical_key(current):
                    score = state.best_score
                else:
                    return
        state.selected_admission = admission
        state.hp_missing = hp_missing
        state.best_score = score
        state.selected = action
        state.processing = processing
        state.cleanup_index = cleanup_idx

    def _evaluate_one_sample(
        self,
        state: _SelectionState,
        sample: tuple[int, ...],
        polished: set[tuple[int, ...]],
    ) -> None:
        """Decode a solver sample and consider its physical action at most once.

        Reject invalid bits or infeasible actions. Outside joint mode, also require HP
        coverage. Deduplicate by action rather than raw bits because different auxiliary
        assignments can represent the same placements.

        Score the decoded action, record whether it came from polishing and consider it
        for selection. Try cleanup when it evicts jobs. Record decoding errors without
        discarding an earlier valid candidate.
        """
        snapshot, encoded = state.snapshot, state.encoded
        try:
            bits = validate_bits(sample, encoded.solver_input.layout.total_vars)
            action = decode_online(bits, encoded)
            key = canonical_key(action)
            if key in state.seen:
                return
            report = self.validator.validate(snapshot, action)
            if not report.is_valid() or (
                not state.prepared.joint_hp and not report.hp_service_ok
            ):
                if state.selected is None:
                    state.reason = Reason.PHYSICAL_INVALID
                return
            state.seen.add(key)
            state.considered += 1
            indices = [
                idx
                for idx in encoded.solver_input.layout.task_pattern_vars.values()
                if bits[idx]
            ]
            if encode_selection(encoded.solver_input, indices) != bits:
                state.diagnostics["aux_reencoded"] = True
            score = self.objective.score(snapshot, action)
            state.context.check(snapshot)
            processing = "matrix_polish" if tuple(bits) in polished else "raw_solver"
            self._consider(state, action, score, processing, report.hp_missing)
            if action.evictions:
                self._try_eviction_cleanup(state, action, score, indices, report.hp_missing)
        except (ModelError, ValueError, TypeError) as exc:
            state.diagnostics["rejected_sample"] = str(exc)
            if state.selected is None:
                state.reason = Reason.INVALID_BITS

    def _try_eviction_cleanup(
        self, state: _SelectionState, action: ScheduleAction, score: float,
        indices: list[int], hp_missing: tuple[str, ...],
    ) -> None:
        """Try restoring running Spot gangs that have one retention variable each.

        Cleanup only restores running Spots, so the validated HP omissions stay unchanged.
        Set a cleanup budget of 20 ms or half the remaining selection time, whichever is
        smaller. Rebuild the selected indices for restored jobs and verify that the
        cleaned choice can be encoded before comparing it with the current best.

        Append a cleanup record even when nothing is restored. Encoding errors and
        deadline expiry keep the raw candidate available.
        """
        snapshot, context = state.snapshot, state.context
        model = state.encoded.solver_input
        eligible = {
            tid
            for tid in action.evictions
            if len(model.task_groups.get(tid, ())) == 1
        }
        cleanup_budget = min(20.0, context.budget.remaining_ms() / 2.0)
        cleanup = retain_unneeded_evictions(
            snapshot,
            action,
            eligible,
            self.objective,
            self.validator,
            context.child(cleanup_budget),
            score,
        )
        record: dict[str, Any] = {
            "status": cleanup.status,
            "restored": cleanup.restored,
            "raw_score": score,
            "cleaned_score": cleanup.score,
        }
        if cleanup.restored:
            try:
                restored = [model.task_groups[tid][0] for tid in cleanup.restored]
                encode_selection(model, indices + restored)
                context.check(snapshot)
                self._consider(
                    state, cleanup.action, cleanup.score,
                    "eviction_cleanup", hp_missing, len(state.cleanup_records),
                )
                state.seen.add(canonical_key(cleanup.action))
            except (ModelError, ValueError, TimeoutError) as exc:
                record["status"] = "encoding_or_deadline_kept_raw"
                record["error"] = str(exc)
        state.cleanup_records.append(record)

    def _finalize_decision(self, state: _SelectionState, solved: SolverResult) -> Decision:
        """Collect matrix and solver diagnostics only for a validated decision."""
        assert state.selected is not None
        snapshot, encoded = state.snapshot, state.encoded
        model = encoded.solver_input
        q_vals = model.qubo_matrix.values()
        diagnostics = {
            "backend": solved.backend,
            "solver_status": solved.status,
            "solver_diagnostics": solved.diagnostics,
            "objective_kind": encoded.objective_kind,
            "objective_metadata": encoded.objective_metadata,
            "variables": model.layout.total_vars,
            "rounding_tolerance": self.tolerance,
            "objective_constant": encoded.objective_constant,
            "reference_energy": encoded.reference_energy,
            "coefficient_range": (min(q_vals, default=0.0), max(q_vals, default=0.0)),
            "capacity_stats": model.capacity_stats,
            "capacity_conflict_pairs": len(model.conflict_pairs),
            **state.diagnostics,
            "candidate_count": state.considered,
            "selected_score": state.best_score,
            "selected_admission": state.selected_admission,
            "hp_order": state.hp_order,
            "selected_processing": state.processing,
            "selected_cleanup_candidate": state.cleanup_index,
            "eviction_cleanup_candidates": state.cleanup_records,
        }
        if state.prepared.joint_hp:
            diagnostics["selected_whole_node_loss"] = len(
                new_hp_nodes(snapshot, state.selected.starts)
            )
        return Decision(
            key=snapshot.key,
            action=state.selected,
            source="qubo",
            reason=Reason.OK,
            hp_missing=state.hp_missing,
            diagnostics=freeze(diagnostics),
        )


def complete_hp_decision(
    snapshot: PublicSnapshot,
    decision: Decision,
    validator: SLOValidator,
) -> tuple[Decision, dict[str, Any]]:
    """Increase HP coverage by appending starts and, if needed, repacking the pool.

    Try to extend existing HP placements first. If ready jobs remain, attempt
    a larger feasible subset, which may change earlier placements.
    Validate proposed actions before accepting them.

    Return the resulting decision and completion statistics. If neither pass succeeds,
    return the original decision. A successful change updates missing HP jobs and
    diagnostics. Only a hold decision changes its source to hp_completion and its reason
    to OK.
    """
    stats: dict[str, Any] = {
        "append_rounds": 0,
        "append_hps": 0,
        "repack_rounds": 0,
        "repack_hps": 0,
        "validation_failures": 0,
        "elapsed_ms": 0.0,
    }
    hps = ready_hp_jobs(snapshot)
    if not hps:
        return decision, stats
    started_hp_pats = [
        pat
        for pat in decision.action.starts
        if snapshot.jobs[pat.task_id].spec.job_type == JobType.HP
    ]
    started_ids = {pat.task_id for pat in started_hp_pats}
    if len(started_ids) >= len(hps):
        return decision, stats

    started_ns = time.perf_counter_ns()
    rel_caps = compute_released_capacities(snapshot)
    active_spots = {}
    for nid, node in snapshot.nodes.items():
        active_spots[nid] = sorted(
            tid for tid in node.placements
            if snapshot.jobs[tid].spec.job_type == JobType.SPOT
            and snapshot.jobs[tid].status in ACTIVE_STATUSES
        )

    action = decision.action
    orig_hp_count = len(started_ids)
    added_ids: list[str] = []
    if find_extensible_ready_hps(snapshot, rel_caps, started_hp_pats, hps):
        action, started_ids, added_ids = _run_hp_append(
            snapshot, validator, hps, started_hp_pats, action, rel_caps, active_spots, stats
        )

    appended = len(added_ids)
    if appended:
        stats.update(append_rounds=1, append_hps=appended)
    repacked = None
    if len(started_ids) < len(hps):
        repacked = _run_hp_repack(
            snapshot, validator, hps, started_ids, started_hp_pats, action,
            rel_caps, active_spots, stats,
        )
        if repacked is not None:
            action, added_ids = repacked

    elapsed_ms = round((time.perf_counter_ns() - started_ns) / 1e6, 3)
    stats["elapsed_ms"] = elapsed_ms
    if not appended and repacked is None:
        return decision, stats
    started_all = {pat.task_id for pat in action.starts}
    mode = "append" if repacked is None else ("append+repack" if appended else "repack")
    diag = dict(decision.diagnostics)
    diag["hp_completion_details"] = {
        "mode": mode,
        "orig_hp_starts": orig_hp_count,
        "final_hp_starts": orig_hp_count + appended + stats["repack_hps"],
        "added_hp_ids": tuple(added_ids),
        "elapsed_ms": elapsed_ms,
    }
    return (
        replace(
            decision,
            action=action,
            source="hp_completion" if decision.source == "hold" else decision.source,
            reason=Reason.OK if decision.source == "hold" else decision.reason,
            hp_missing=tuple(
                j.spec.job_id for j in hps if j.spec.job_id not in started_all
            ),
            diagnostics=freeze(diag),
        ),
        stats,
    )


def _hp_load(snapshot: PublicSnapshot, starts: list[Pattern]) -> dict[str, Decimal]:
    """Sum the complete HP placements by node for append and repack trials."""
    load = defaultdict(Decimal)
    for pat in starts:
        size = snapshot.jobs[pat.task_id].spec.gpu_per_worker
        for nid, count in pat.pods:
            load[nid] += size * count
    return load


def _spot_starts(snapshot: PublicSnapshot, action: ScheduleAction) -> list[Pattern]:
    """Preserve the current Spot order when HP placement leaves limited room."""
    return [p for p in action.starts if snapshot.jobs[p.task_id].spec.job_type == JobType.SPOT]


def _completion_trial(
    snapshot: PublicSnapshot,
    validator: SLOValidator,
    current: ScheduleAction,
    hp_starts: list[Pattern],
    spot_starts: list[Pattern],
    hp_load: Mapping[str, Decimal],
    active_spots: Mapping[str, list[str]],
    stats: dict[str, Any],
    *,
    repack: bool,
) -> tuple[ScheduleAction, list[Pattern], dict[str, Decimal]] | None:
    """Reconcile whole-job evictions and Spot starts before accepting an HP trial.

    Charge each retained Spot gang once, in the current action's order. Only repacking
    may retry validation without Spot starts. Failed trials never affect later attempts.
    """
    victims = compute_evictions_for_hp_pods(snapshot, hp_load, current.evictions, active_spots)
    if victims is None:
        return None
    free = compute_rem_free_map(snapshot, victims, hp_load, ())
    kept = []
    for pat in spot_starts:
        size = snapshot.jobs[pat.task_id].spec.gpu_per_worker
        if reserve_placement(free, size, pat.pods):
            kept.append(pat)
    action = ScheduleAction(
        snapshot.at, snapshot.structural_revision, max(current.expires_at, snapshot.at + 1),
        tuple(sorted(hp_starts + kept, key=lambda p: p.task_id)), tuple(sorted(victims)),
    )
    if validator.validate(snapshot, action).is_valid():
        return action, kept, free
    if repack:
        action = replace(action, starts=tuple(sorted(hp_starts, key=lambda p: p.task_id)))
        if validator.validate(snapshot, action).is_valid():
            return action, [], compute_rem_free_map(snapshot, victims, hp_load, ())
    stats["validation_failures"] += 1
    return None


def _run_hp_append(
    snapshot: PublicSnapshot,
    validator: SLOValidator,
    ready_hps: list[ReadonlyJob],
    started_hp_pats: list[Pattern],
    current_action: ScheduleAction,
    rel_caps: Mapping[str, Decimal],
    active_spots: Mapping[str, list[str]],
    stats: dict[str, Any],
) -> tuple[ScheduleAction, set[str], list[str]]:
    """Try to add ready HP jobs while keeping the current HP placements.

    For each missing job, try a free placement or simulate additional Spot evictions.
    Recheck the existing Spot starts against the trial HP load and validate the entire
    action before accepting it.

    Return the updated action, all started HP IDs and the newly added IDs in admission
    order. Failed trials leave the current action intact and validation failures
    increment the supplied statistics.
    """
    hp_load = _hp_load(snapshot, started_hp_pats)
    released_free = {nid: cap - hp_load.get(nid, 0) for nid, cap in rel_caps.items()}
    spot_starts = _spot_starts(snapshot, current_action)
    evictions = set(current_action.evictions)
    hp_starts = list(started_hp_pats)
    started_ids = {pat.task_id for pat in started_hp_pats}
    added_ids: list[str] = []
    rem_free = compute_rem_free_map(snapshot, evictions, hp_load, spot_starts)

    for job in ready_hps:
        if job.spec.job_id in started_ids:
            continue
        pat = place_single_hp(
            snapshot, job, released_free, rem_free, evictions, active_spots, hp_load.keys()
        )
        if pat is None:
            continue
        trial_load = dict(hp_load)
        for nid, cnt in pat.pods:
            trial_load[nid] = trial_load.get(nid, Decimal("0")) + job.spec.gpu_per_worker * cnt
        result = _completion_trial(
            snapshot, validator, current_action, [*hp_starts, pat], spot_starts, trial_load,
            active_spots, stats, repack=False,
        )
        if result is None:
            continue
        current_action, spot_starts, rem_free = result
        evictions = set(current_action.evictions)
        hp_starts.append(pat)
        started_ids.add(job.spec.job_id)
        added_ids.append(job.spec.job_id)
        for nid, cnt in pat.pods:
            released_free[nid] -= job.spec.gpu_per_worker * cnt
        hp_load = trial_load
    return current_action, started_ids, added_ids


def _run_hp_repack(
    snapshot: PublicSnapshot,
    validator: SLOValidator,
    ready_hps: list[ReadonlyJob],
    started_ids: set[str],
    started_hp_pats: list[Pattern],
    current_action: ScheduleAction,
    rel_caps: dict[str, Decimal],
    active_spots: Mapping[str, list[str]],
    stats: dict[str, Any],
) -> tuple[ScheduleAction, list[str]] | None:
    """Replace the current HP starts only if a larger feasible set can be placed.

    Find a maximum-cardinality witness and construct placements by GPU model. Compute
    the required Spot evictions and retain compatible Spot starts. If validation fails,
    retry with just the repacked HP starts.

    Return the validated action and IDs newly present relative to started_hp_pats.
    Return None when the count cannot increase, packing fails or both actions fail
    validation.
    """
    repacked = repack_ready_hps(snapshot, ready_hps, started_ids, rel_caps, active_spots)
    if repacked is None:
        return None
    hp_starts = list(repacked.values())
    result = _completion_trial(
        snapshot, validator, current_action, hp_starts,
        _spot_starts(snapshot, current_action), _hp_load(snapshot, hp_starts),
        active_spots, stats, repack=True,
    )
    if result is None:
        return None
    candidate, _, _ = result
    stats["repack_rounds"] = 1
    stats["repack_hps"] = len(repacked) - len(started_ids)
    added = sorted(set(repacked) - {pat.task_id for pat in started_hp_pats})
    return candidate, added


def _hp_node_stats(snapshot: PublicSnapshot, node_id: str) -> tuple[int, float]:
    """Return the greatest HP progress and total HP GPU usage on the node."""
    max_prog = -1
    hp_used = 0.0
    for tid, entry in snapshot.nodes[node_id].placements.items():
        job = snapshot.jobs[tid]
        if job.spec.job_type != JobType.HP:
            continue
        prog = int(job.saved_progress + job.unsaved_progress)
        max_prog = max(max_prog, prog)
        hp_used += float(placement_gpu(entry))
    return max_prog, hp_used


def relocate_small_spots_to_hp_nodes(
    snapshot: PublicSnapshot,
    action: ScheduleAction,
    validator: SLOValidator,
    *,
    repeat_spot_forbids_hp_fn: Callable[[ReadonlyJob], bool],
) -> tuple[ScheduleAction, dict[str, int]]:
    """Move eligible single-worker Spot starts onto nodes already hosting HP jobs.

    Consider larger workers first. Exclude starts already on HP nodes and jobs blocked
    by the supplied predicate. Choose a compatible destination using HP progress,
    remaining capacity and HP usage, updating free capacity after each move.

    Validate the combined action with the original eviction set. Return the revised
    action and statistics, or the original action if nothing moved or validation failed.
    """
    stats = {"considered": 0, "relocated": 0, "validation_failed": 0}
    if not action.starts:
        return action, stats
    # Relocation cannot spend capacity released by evictions in the same action.
    residual_free = compute_rem_free_map(snapshot, set(), {}, action.starts)

    hp_nodes_by_pool: dict[str, list[str]] = {}
    hp_meta: dict[str, tuple[int, float]] = {}
    for nid, node in snapshot.nodes.items():
        if nid in snapshot.hp_nodes:
            hp_nodes_by_pool.setdefault(node.spec.gpu_model, []).append(nid)
            hp_meta[nid] = _hp_node_stats(snapshot, nid)
    if not hp_nodes_by_pool:
        return action, stats

    eligible: list[tuple[int, Pattern, ReadonlyJob, str]] = []
    for idx, pat in enumerate(action.starts):
        job = snapshot.jobs[pat.task_id]
        if (not is_small_waiting_spot(snapshot, job)
                or len(pat.pods) != 1 or int(pat.pods[0][1]) != 1):
            continue
        orig_nid = pat.pods[0][0]
        if orig_nid in snapshot.hp_nodes:
            continue
        if repeat_spot_forbids_hp_fn(job):
            continue
        eligible.append((idx, pat, job, orig_nid))
    if not eligible:
        return action, stats

    stats["considered"] = len(eligible)
    eligible.sort(key=lambda item: (-float(item[2].spec.gpu_per_worker), item[2].spec.job_id))
    new_starts = list(action.starts)
    relocated = 0
    for idx, pat, job, orig_nid in eligible:
        worker_size = job.spec.gpu_per_worker
        candidates = [
            (hp_meta[nid][0], residual_free[nid] - worker_size, -hp_meta[nid][1], nid)
            for nid in hp_nodes_by_pool.get(job.spec.gpu_model, ())
            if residual_free[nid] >= worker_size
        ]
        if not candidates:
            continue
        best_nid = min(candidates)[3]
        residual_free[orig_nid] += worker_size
        residual_free[best_nid] -= worker_size
        new_starts[idx] = replace(pat, pods=((best_nid, 1),))
        relocated += 1
    if relocated == 0:
        return action, stats

    revised = replace(action, starts=tuple(new_starts))
    if validator.validate(snapshot, revised).is_valid():
        stats["relocated"] = relocated
        return revised, stats
    stats["validation_failed"] = 1
    return action, stats


def minimize_whole_spot_redo(
    snapshot: PublicSnapshot,
    action: ScheduleAction,
    validator: SLOValidator,
) -> tuple[ScheduleAction, list[dict[str, Any]]]:
    """Reduce lost work by changing which whole-node Spot jobs an HP start displaces.

    For each eligible HP pod, compare its current single-worker victim with the cheapest
    available alternative in the same GPU pool. Move the pod and exchange the victims
    only for a strict reduction in redo.

    Return the validated action and a list of swaps with saved GPU time. If there are no
    improvements or validation fails, return the original action and an empty list.
    """

    def _is_whole_spot(job: ReadonlyJob) -> bool:
        """Identify a running Spot job occupying one whole node with a single worker."""
        return (
            job.status == JobStatus.RUNNING
            and job.spec.job_type == JobType.SPOT
            and snapshot.is_whole_worker(job)
            and job.spec.worker_num == 1
            and len(job.placement or ()) == 1
        )

    victims = set(action.evictions)
    victim_by_node = {
        snapshot.jobs[tid].placement[0][0]: tid
        for tid in victims
        if _is_whole_spot(snapshot.jobs[tid])
    }
    if not victim_by_node:
        return action, []
    occupied_by_starts = {nid for pat in action.starts for nid, _ in pat.pods}
    alternatives: dict[str, list[tuple[Decimal, str, str]]] = {}
    for tid, job in snapshot.jobs.items():
        if tid not in victims and _is_whole_spot(job):
            nid = job.placement[0][0]
            if nid not in occupied_by_starts and snapshot.is_full_size(nid):
                cost = job.spec.total_demand * Decimal(job.unsaved_progress)
                alternatives.setdefault(job.spec.gpu_model, []).append((cost, tid, nid))
    for entries in alternatives.values():
        entries.sort(reverse=True)
    starts: list[Pattern] = []
    swaps: list[dict[str, Any]] = []
    for pat in action.starts:
        job = snapshot.jobs[pat.task_id]
        options = alternatives.get(job.spec.gpu_model)
        if job.spec.job_type != JobType.HP or not snapshot.is_whole_worker(job) or not options:
            starts.append(pat)
            continue
        pods: list[tuple[str, int]] = []
        for nid, count in pat.pods:
            old_tid = victim_by_node.get(nid)
            if (
                count == 1
                and old_tid is not None
                and options
                and snapshot.is_full_size(nid)
            ):
                old = snapshot.jobs[old_tid]
                old_cost = old.spec.total_demand * Decimal(old.unsaved_progress)
                cost, new_tid, new_node = options[-1]
                if cost < old_cost:
                    options.pop()
                    victims.remove(old_tid)
                    victims.add(new_tid)
                    swaps.append(
                        {
                            "saved": old_tid,
                            "evicted": new_tid,
                            "redo_gpu_s_saved": float(old_cost - cost),
                        }
                    )
                    nid = new_node
            pods.append((nid, count))
        starts.append(replace(pat, pods=tuple(pods)))
    if not swaps:
        return action, []
    revised = replace(action, starts=tuple(starts), evictions=tuple(sorted(victims)))
    if not validator.validate(snapshot, revised).is_valid():
        return action, []
    return revised, swaps
