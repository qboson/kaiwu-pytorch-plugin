# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Build a compact QUBO from placement weights and integer capacity rows."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations
from math import gcd
from typing import Any

from .util.objective import ActionObjective, joint_admission_weights, linear_whole_node_weights
from .util.types import (
    DecodeMap,
    EncodedLayout,
    EncodedProblem,
    EncodedRow,
    ModelError,
    Pattern,
    PreparedProblem,
    PublicSnapshot,
    Reason,
    RoundContext,
    ScheduleAction,
    SnapshotKey,
    SolverInput,
    StageFailure,
    freeze,
    is_exact_int,
    to_units_exact,
)
from .util.validation import SLOValidator


@dataclass
class ConstraintRow:
    """Exact integer linear constraint row with row-GCD metadata."""

    coefficients: dict[int, int]
    rhs: int
    original_coefficients: dict[int, int] | None = None
    original_rhs: int | None = None
    divisor: int = 1
    name: str = ""


@dataclass
class CompactCapacity:
    """Compact capacity decomposition into pairwise conflicts and residual slack rows."""

    rows: list[tuple[str, ConstraintRow]]
    original_rows: list[ConstraintRow]
    conflict_pairs: set[tuple[int, int]]
    forbidden_vars: set[int]
    stats: dict[str, int]


def ordered_patterns(problem: LocalProblem | PreparedProblem) -> list[Pattern]:
    """Use the same canonical variable order in budget estimates and encoding."""
    return sorted(problem.patterns, key=lambda item: (item.task_id, item.pattern_id))


def node_capacity_rows(
    problem: LocalProblem | PreparedProblem,
    pattern_vars: dict[tuple[str, int], int],
    *,
    ordered: list[Pattern] | None = None,
) -> Iterator[tuple[str, ConstraintRow]]:
    """Yield non-tautological GCD-reduced integer capacity rows."""
    capacities = {
        node_id: to_units_exact(cap, problem.gpu_unit)
        for node_id, cap in sorted(problem.remaining_capacity.items())
    }
    if not capacities:
        return
    if any(rhs < 0 for rhs in capacities.values()):
        raise ModelError("Negative node capacity")
    rows: dict[str, dict[int, int]] = defaultdict(dict)
    if ordered is None:
        ordered = ordered_patterns(problem)
    for pattern in ordered:
        pod_size = to_units_exact(
            problem.pod_sizes.get(pattern.task_id, problem.gpu_unit),
            problem.gpu_unit,
        )
        counts: dict[str, int] = defaultdict(int)
        for node_id, count in pattern.pods:
            if node_id in capacities:
                counts[node_id] += count
        var_idx = pattern_vars[(pattern.task_id, pattern.pattern_id)]
        for node_id, count in counts.items():
            if count:
                coeff = count * pod_size
                if coeff <= 0:
                    raise ModelError("Node occupancy must be a positive integer")
                rows[node_id][var_idx] = coeff
    for node_id, rhs in capacities.items():
        coeffs = rows.get(node_id, {})
        if sum(coeffs.values()) <= rhs:
            continue
        # Every possible load is a multiple of the divisor. Rounding the
        # capacity down in those units preserves exactly the feasible loads.
        divisor = gcd(*coeffs.values())
        yield node_id, ConstraintRow(
            coefficients={idx: val // divisor for idx, val in coeffs.items()},
            rhs=rhs // divisor,
            original_coefficients=dict(coeffs),
            original_rhs=rhs,
            divisor=divisor,
            name=f"node:{node_id}",
        )


def bounded_slack(rhs: int) -> list[int]:
    """Return bounded binary slack weights summing to exactly ``rhs``."""
    if rhs < 0:
        raise ModelError("Negative slack capacity")
    if rhs == 0:
        return []
    weights = [1 << bit for bit in range(rhs.bit_length() - 1)]
    return weights + [rhs - sum(weights)]


def has_pairwise_compatible_overload(
    groups: dict[str, list[tuple[int, int]]],
    rhs: int,
) -> bool:
    """Check whether pairwise exclusions alone can miss an overload.

    Fix the largest selected coefficient L. Each other task can contribute at
    most one value bounded by both L and rhs - L. Those values are mutually
    compatible since their maximum is at most rhs / 2. If the resulting total
    can exceed capacity, keep a slack row for the higher-order constraint.
    """
    coefficients = {
        task_id: {coeff for _, coeff in entries}
        for task_id, entries in groups.items()
    }
    if len(coefficients) <= 2:
        return False
    for task_id, values in coefficients.items():
        for largest in values:
            limit = min(largest, rhs - largest)
            possible = largest + sum(
                max((coeff for coeff in other_vals if coeff <= limit), default=0)
                for other_id, other_vals in coefficients.items()
                if other_id != task_id
            )
            if possible > rhs:
                return True
    return False


def _peel_all_conflicting(
    groups: dict[str, list[tuple[int, int]]],
    rhs: int,
) -> set[int]:
    """Flag patterns that exceed capacity even with the smallest demand from any other task."""
    peeled: set[int] = set()
    minima = sorted(
        (min(coeff for _, coeff in entries), task_id)
        for task_id, entries in groups.items()
    )
    for task_id, entries in groups.items():
        smallest_other = minima[1 if minima[0][1] == task_id else 0][0]
        peeled.update(
            idx for idx, coeff in entries if coeff + smallest_other > rhs
        )
    return peeled


def compact_capacity_spec(
    problem: LocalProblem | PreparedProblem,
    pattern_vars: dict[tuple[str, int], int],
    *,
    collect_pairs: bool = True,
    ordered: list[Pattern] | None = None,
) -> CompactCapacity:
    """Decompose node capacity rows into forbidden vars, conflict pairs, and slack rows."""
    task_for_index = {idx: task_id for (task_id, _), idx in pattern_vars.items()}
    stats = {
        "redundant_rows": 0,
        "pairwise_rows": 0,
        "slack_rows": 0,
        "peeled_variables": 0,
    }
    spec = CompactCapacity([], [], set(), set(), stats)
    for node_id, row in node_capacity_rows(problem, pattern_vars, ordered=ordered):
        spec.original_rows.append(row)
        groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, coeff in row.coefficients.items():
            if coeff > row.rhs:
                spec.forbidden_vars.add(idx)
            else:
                groups[task_for_index[idx]].append((idx, coeff))
        max_sum = sum(
            max(coeff for _, coeff in entries) for entries in groups.values()
        )
        if max_sum <= row.rhs:
            stats["redundant_rows"] += 1
            continue
        needs_slack = has_pairwise_compatible_overload(groups, row.rhs)
        peeled = _peel_all_conflicting(groups, row.rhs) if needs_slack else set()
        stats["peeled_variables"] += len(peeled)
        if collect_pairs:
            _collect_row_conflicts(groups, row.rhs, needs_slack, peeled, spec)
        if needs_slack:
            _append_peeled_slack_row(node_id, row, groups, peeled, spec)
            stats["slack_rows"] += 1
        else:
            stats["pairwise_rows"] += 1
    stats["forbidden_variables"] = len(spec.forbidden_vars)
    stats["original_slack_bits"] = sum(
        row.rhs.bit_length() for row in spec.original_rows
    )
    return spec


def _collect_row_conflicts(
    groups: dict[str, list[tuple[int, int]]],
    rhs: int,
    needs_slack: bool,
    peeled: set[int],
    spec: CompactCapacity,
) -> None:
    """Record cross-task pairs whose combined demand exceeds the row capacity."""
    for left, right in combinations(groups.values(), 2):
        spec.conflict_pairs.update(
            (min(idx_a, idx_b), max(idx_a, idx_b))
            for idx_a, val_a in left
            for idx_b, val_b in right
            if val_a + val_b > rhs
            and (not needs_slack or idx_a in peeled or idx_b in peeled)
        )


def _append_peeled_slack_row(
    node_id: str,
    row: ConstraintRow,
    groups: dict[str, list[tuple[int, int]]],
    peeled: set[int],
    spec: CompactCapacity,
) -> None:
    """Build a slack constraint for the remaining coefficients in the original GPU units."""
    assert row.original_coefficients is not None and row.original_rhs is not None
    orig_map = row.original_coefficients
    orig_rhs = row.original_rhs
    kept = {
        idx: orig_map[idx]
        for entries in groups.values()
        for idx, _ in entries
        if idx not in peeled
    }
    divisor = gcd(*kept.values())
    spec.rows.append(
        (
            node_id,
            ConstraintRow(
                coefficients={idx: val // divisor for idx, val in kept.items()},
                rhs=orig_rhs // divisor,
                name=row.name,
            ),
        )
    )


def scaled_monotone_penalty(
    deletion_cost: float,
    scale: float,
    *,
    hp_only: bool = False,
) -> float:
    """Charge strictly more than the reward lost by resolving a violation.

    The strict inequality is the invariant. The relative margins and caps are
    tuning choices. HP-only conflicts use a smaller margin to limit coefficient
    spread when HP rewards already dominate the Spot terms.
    """
    cost = max(0.0, deletion_cost)
    if hp_only:
        margin = max(min(20.0, max(1.0, 0.02 * scale)), 0.02 * cost)
    else:
        margin = max(min(20.0, max(2.0, 0.05 * scale)), 0.25 * cost)
    penalty = cost + margin
    if not math.isfinite(penalty) or penalty <= cost:
        raise ValueError("Scaled local penalty lacks a strict margin")
    return penalty


def add_square(
    qubo: dict[tuple[int, int], float],
    coeffs: dict[int, int | float],
    rhs: int | float,
    penalty: float,
) -> float:
    """Add quadratic penalty ``penalty * (sum(c_k x_k) - rhs)^2``."""
    keys = list(coeffs.keys())
    for var_k in keys:
        coef_k = coeffs[var_k]
        diag = penalty * (coef_k * coef_k - 2.0 * rhs * coef_k)
        qubo[(var_k, var_k)] = qubo.get((var_k, var_k), 0.0) + diag
    for pos_i, var_i in enumerate(keys):
        for var_j in keys[pos_i + 1 :]:
            pair = (var_i, var_j) if var_i <= var_j else (var_j, var_i)
            cross = 2.0 * penalty * coeffs[var_i] * coeffs[var_j]
            qubo[pair] = qubo.get(pair, 0.0) + cross
    return float(penalty * rhs * rhs)


@dataclass
class VariableLayout:
    """Mutable variable layout assembled during QUBO construction."""

    task_pattern_vars: dict[tuple[str, int], int] = field(default_factory=dict)
    total_vars: int = 0


@dataclass
class LocalProblem:
    """Internal local subproblem passed from catalog building to QUBO encoding."""

    patterns: list[Pattern]
    remaining_capacity: dict[str, Decimal]
    gpu_unit: Decimal
    reference_pattern_indices: list[int]
    snapshot: PublicSnapshot
    running_spot: tuple[str, ...]
    waiting_spot: tuple[str, ...]
    pod_sizes: dict[str, Decimal]
    pools: dict[str, str]
    expires_at: int
    joint_hp: tuple[str, ...] = ()
    protected_spot_patterns: dict[tuple[str, int], float] = field(
        default_factory=dict
    )
    retention_certificate: dict[str, int] | None = None

    def __post_init__(self) -> None:
        """Pruning and physical validation require the same source snapshot."""
        if self.snapshot is None:
            raise ModelError("Local problem requires a public snapshot")


@dataclass
class QuboModel:
    """Mutable QUBO model assembled by ``QUBOBuilder``."""

    qubo_matrix: dict[tuple[int, int], float]
    constant: float
    layout: VariableLayout
    reference_bits: list[int]
    constraints: list[ConstraintRow] = field(default_factory=list)
    weights: dict[tuple[str, int], float] = field(default_factory=dict)
    task_groups: dict[str, list[int]] = field(default_factory=dict)
    slack_groups: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    compact_capacity: CompactCapacity | None = None
    reference_action: ScheduleAction | None = None

    def energy(self, bits: list[int] | tuple[int, ...]) -> float:
        """Evaluate QUBO energy ``constant + x^T Q x``."""
        return self.constant + sum(
            weight * bits[idx_i] * bits[idx_j]
            for (idx_i, idx_j), weight in self.qubo_matrix.items()
        )


def constraints_satisfied(
    model: QuboModel | SolverInput, bits: list[int] | tuple[int, ...]
) -> bool:
    """Return True if binary vector ``bits`` satisfies every encoded hard constraint."""
    if len(bits) != model.layout.total_vars or any(val not in (0, 1) for val in bits):
        return False
    for indices in model.task_groups.values():
        if sum(bits[idx] for idx in indices) > 1:
            return False
    compact = model.compact_capacity if isinstance(model, QuboModel) else model
    if compact is not None and (
        any(bits[idx] for idx in compact.forbidden_vars) or _has_conflict(compact, bits)
    ):
        return False
    return all(
        sum(coef * bits[idx] for idx, coef in row.coefficients.items()) == row.rhs
        for row in model.constraints
    )


def _has_conflict(
    compact: CompactCapacity | SolverInput, bits: list[int] | tuple[int, ...]
) -> bool:
    """Detect a conflicting pair among selected patterns, using bit masks for large sets."""
    if isinstance(compact, SolverInput) and len(compact.conflict_pairs) >= 4096:
        active = [i for i, bit in enumerate(bits) if bit]
        mask = sum(1 << i for i in active)
        neighbors = compact.conflict_neighbors
        return any(mask & neighbors[i] for i in active)
    return any(
        bits[idx_a] and bits[idx_b]
        for idx_a, idx_b in compact.conflict_pairs
    )


def encode_selection(model: Any, selected_indices: Any) -> list[int]:
    """Encode logical pattern indices plus exact binary capacity slack bits."""
    bits = [0] * model.layout.total_vars
    logical = set(model.layout.task_pattern_vars.values())
    if not set(selected_indices) <= logical:
        raise ModelError("Unknown pattern variable index")
    for idx in selected_indices:
        bits[idx] = 1
    for row, group in zip(model.constraints, model.slack_groups.values()):
        residual = row.rhs - sum(
            coef * bits[idx] for idx, coef in row.coefficients.items()
        )
        if residual < 0 or residual != int(residual):
            raise ModelError("Infeasible capacity selection")
        rem = int(residual)
        for idx, coef in reversed(group):
            if rem >= coef:
                bits[idx] = 1
                rem -= coef
        if rem:
            raise ModelError("Slack bits cannot encode residual")
    if not constraints_satisfied(model, bits):
        raise ModelError("Encoded selection violates a hard constraint")
    return bits


def decode_selected_action(
    bits: list[int] | tuple[int, ...],
    task_pattern_vars: Mapping[tuple[str, int], int],
    patterns: Mapping[tuple[str, int], Pattern],
    running_spot: Iterable[str],
    waiting_tasks: Iterable[str],
    snapshot_key: SnapshotKey,
    expires_at: int,
) -> ScheduleAction:
    """Decode binary pattern variables into a complete ``ScheduleAction``."""
    selected: dict[str, Pattern] = {}
    for key, idx in task_pattern_vars.items():
        if bits[idx]:
            if key[0] in selected:
                raise ModelError("Multiple patterns selected for a task")
            selected[key[0]] = patterns[key]
    evictions = set(running_spot).difference(selected)
    waiting_set = set(waiting_tasks)
    starts = (pat for tid, pat in selected.items() if tid in waiting_set)
    return ScheduleAction(
        snapshot_key.at,
        snapshot_key.structural_revision,
        expires_at,
        tuple(sorted(starts, key=lambda item: item.task_id)),
        tuple(sorted(evictions)),
    )


class QUBOBuilder:  # pylint: disable=too-few-public-methods
    """Construct compact conflict-graph QUBO models with scaled local penalties."""

    def __init__(self, *, hp_scale: float | None = None) -> None:
        """Store the HP multiplier used when setting local penalties."""
        self.hp_scale = hp_scale

    def _validate_problem(
        self,
        problem: LocalProblem | PreparedProblem,
    ) -> None:
        """Check GPU units, reference indices and the local problem's encoding prerequisites."""
        if problem.gpu_unit <= 0 or not problem.gpu_unit.is_finite():
            raise ModelError("Invalid GPU unit")
        for idx in problem.reference_pattern_indices:
            if not is_exact_int(idx) or not 0 <= idx < len(problem.patterns):
                raise ModelError("Invalid reference pattern index")

    def build(
        self,
        problem: LocalProblem | PreparedProblem,
        weights: dict[tuple[str, int], float],
    ) -> QuboModel:
        """Build a verified ``QuboModel`` and zero-penalty reference bitstring."""
        self._validate_problem(problem)
        patterns = ordered_patterns(problem)
        keys = [(item.task_id, item.pattern_id) for item in patterns]
        layout = VariableLayout(task_pattern_vars={key: idx for idx, key in enumerate(keys)})
        if len(layout.task_pattern_vars) != len(keys):
            raise ModelError("Duplicate pattern identifier")
        if any(not math.isfinite(val) for val in weights.values()):
            raise ModelError("Non-finite objective weight")
        model = QuboModel(
            qubo_matrix={},
            constant=0.0,
            layout=layout,
            reference_bits=[],
            weights={key: weights.get(key, 0.0) for key in keys},
        )
        by_index = list(model.weights.values())
        penalty_scale = (
            self.hp_scale
            if self.hp_scale is not None
            else max((abs(val) for val in by_index), default=0.0)
        )
        pairs = self._encode_task_groups(model)
        compact = compact_capacity_spec(problem, layout.task_pattern_vars, ordered=patterns)
        model.compact_capacity = compact
        pairs.update(compact.conflict_pairs)
        self._apply_pairs_and_forbidden(
            model,
            keys,
            by_index,
            pairs,
            set(compact.forbidden_vars),
            set(problem.joint_hp),
            penalty_scale,
        )
        self._encode_capacity_rows(model, compact.rows, by_index, penalty_scale)
        self._finalize_witness(model, problem)
        return model

    @staticmethod
    def _encode_task_groups(model: QuboModel) -> set[tuple[int, int]]:
        """Write pattern rewards to the diagonal and collect task-level exclusions."""
        pairs: set[tuple[int, int]] = set()
        for key, idx in model.layout.task_pattern_vars.items():
            model.qubo_matrix[(idx, idx)] = -model.weights[key]
            model.task_groups.setdefault(key[0], []).append(idx)
        for indices in model.task_groups.values():
            pairs.update(combinations(indices, 2))
        return pairs

    def _apply_pairs_and_forbidden(
        self,
        model: QuboModel,
        keys: list[tuple[str, int]],
        by_index: list[float],
        pairs: set[tuple[int, int]],
        forbidden: set[int],
        hp_set: set[str],
        penalty_scale: float,
    ) -> None:
        """Add penalties for incompatible pairs and individually forbidden patterns."""
        for pair in sorted(pairs):
            # Either endpoint can resolve a pair conflict. Removing the cheaper
            # one loses at most its reward, so the penalty must exceed that loss.
            cost = min(by_index[pair[0]], by_index[pair[1]])
            hp_only = keys[pair[0]][0] in hp_set and keys[pair[1]][0] in hp_set
            row_penalty = scaled_monotone_penalty(cost, penalty_scale, hp_only=hp_only)
            model.qubo_matrix[pair] = model.qubo_matrix.get(pair, 0.0) + row_penalty
        for var_idx in sorted(forbidden):
            row_penalty = scaled_monotone_penalty(by_index[var_idx], penalty_scale)
            model.qubo_matrix[(var_idx, var_idx)] = (
                model.qubo_matrix.get((var_idx, var_idx), 0.0) + row_penalty
            )

    def _encode_capacity_rows(
        self,
        model: QuboModel,
        rows: list[tuple[str, ConstraintRow]],
        by_index: list[float],
        penalty_scale: float,
    ) -> None:
        """Encode node capacity constraints and allocate any required slack variables."""
        next_var = len(model.layout.task_pattern_vars)
        for _, row in rows:
            coeffs = dict(row.coefficients)
            max_cost = max((by_index[idx] for idx in coeffs), default=0.0)
            row_penalty = scaled_monotone_penalty(max_cost, penalty_scale)
            group: list[tuple[int, int]] = []
            for coef in bounded_slack(row.rhs):
                coeffs[next_var] = coef
                group.append((next_var, coef))
                next_var += 1
            model.slack_groups[row.name] = group
            model.constraints.append(ConstraintRow(coefficients=coeffs, rhs=row.rhs))
            model.constant += add_square(model.qubo_matrix, coeffs, row.rhs, row_penalty)
        model.layout.total_vars = next_var

    @staticmethod
    def _finalize_witness(
        model: QuboModel, problem: LocalProblem | PreparedProblem
    ) -> None:
        """Encode the reference patterns as a complete binary witness."""
        selected = [
            model.layout.task_pattern_vars[
                (problem.patterns[idx].task_id, problem.patterns[idx].pattern_id)
            ]
            for idx in problem.reference_pattern_indices
        ]
        model.reference_bits = encode_selection(model, selected)
        model.reference_action = decode_selected_action(
            model.reference_bits,
            model.layout.task_pattern_vars,
            {(p.task_id, p.pattern_id): p for p in problem.patterns},
            problem.running_spot,
            problem.waiting_spot + problem.joint_hp,
            problem.snapshot.key,
            problem.expires_at,
        )
        report = SLOValidator().validate(problem.snapshot, model.reference_action)
        if not report.is_valid() or (not problem.joint_hp and not report.hp_service_ok):
            raise ModelError("Reference witness failed independent physical validation")


def _encode_row(row: ConstraintRow) -> EncodedRow:
    """Freeze a capacity row's coefficients and right-hand side."""
    return EncodedRow(freeze(row.coefficients), row.rhs)


class OnlineQUBOBuilder:  # pylint: disable=too-few-public-methods
    """Encoding stage separating pure ``SolverInput`` from physical ``DecodeMap``."""

    def __init__(self, objective: ActionObjective) -> None:
        """Store the objective used to score prepared patterns."""
        self.objective = objective

    def build(
        self,
        prepared: PreparedProblem,
        context: RoundContext,
    ) -> EncodedProblem | StageFailure:
        """Encode ``prepared`` into a pure ``SolverInput`` and ``DecodeMap``."""
        if prepared.snapshot.key != context.key:
            return StageFailure(Reason.SNAPSHOT_MISMATCH)
        joint_objective = bool(prepared.joint_hp)
        try:
            context.check()
            weights = self.objective.weights(prepared.snapshot, prepared.patterns)
            metadata: dict[str, Any] = {}
            if joint_objective:
                weights, metadata = joint_admission_weights(
                    prepared, weights, objective=self.objective
                )
            model = self._build_model(prepared, weights, metadata)
            context.check()
            return self._pack_encoded(prepared, model, weights, metadata)
        except TimeoutError:
            return StageFailure(Reason.LOCAL_BUDGET_EXCEEDED, "encoding deadline")
        except OverflowError as exc:
            reason = (
                Reason.HP_JOINT_PRECISION_EXCEEDED
                if joint_objective
                else Reason.MODEL_INVALID
            )
            return StageFailure(reason, str(exc))
        except (ModelError, ValueError) as exc:
            reason = (
                Reason.HP_JOINT_PRECISION_EXCEEDED
                if "HP_JOINT_PRECISION_EXCEEDED" in str(exc)
                else Reason.MODEL_INVALID
            )
            return StageFailure(reason, str(exc))

    def _build_model(
        self,
        prepared: PreparedProblem,
        weights: dict[tuple[str, int], float],
        metadata: dict[str, Any],
    ) -> QuboModel:
        """Build directly from the immutable catalog. Retry without tiny tie-breaks."""
        builder = QUBOBuilder(hp_scale=metadata.get("hp_scale"))
        if not prepared.joint_hp:
            return builder.build(prepared, weights)
        matrix_weights, wn_meta = linear_whole_node_weights(prepared, weights, metadata)
        metadata.update(wn_meta)
        model = builder.build(prepared, matrix_weights)
        max_q = max((abs(val) for val in model.qubo_matrix.values()), default=0.0)
        if (
            metadata.get("whole_node_encoding") == "linear"
            and metadata["whole_node_epsilon"] <= 8.0 * math.ulp(max_q)
        ):
            model = builder.build(prepared, weights)
            max_q = max((abs(val) for val in model.qubo_matrix.values()), default=0.0)
            metadata.pop("whole_node_epsilon", None)
            metadata["whole_node_encoding"] = "selector_precision"
        self._check_joint_precision(prepared, model, metadata, max_q)
        return model

    @staticmethod
    def _check_joint_precision(
        prepared: PreparedProblem,
        model: QuboModel,
        metadata: dict[str, Any],
        largest: float,
    ) -> None:
        """Check the matrix coefficient range against the smaller Spot rewards."""
        spot_weights = [
            abs(val)
            for (tid, _), val in model.weights.items()
            if tid not in prepared.joint_hp and val
        ]
        resolution = math.ulp(largest)
        min_spot = min(spot_weights, default=math.inf)
        metadata.update(
            max_abs_coefficient=largest,
            coefficient_ulp=resolution,
            min_abs_spot_weight=min(spot_weights, default=0.0),
        )
        if not math.isfinite(largest) or not math.isfinite(model.constant):
            raise ModelError("HP_JOINT_PRECISION_EXCEEDED: non-finite matrix")
        if resolution > min_spot / 1024.0:
            raise ModelError(
                "HP_JOINT_PRECISION_EXCEEDED: insufficient Spot resolution"
            )
        if resolution > metadata["hp_scale"] / 1024.0:
            raise ModelError(
                "HP_JOINT_PRECISION_EXCEEDED: insufficient HP resolution"
            )

    def _pack_encoded(
        self,
        prepared: PreparedProblem,
        model: QuboModel,
        weights: dict[tuple[str, int], float],
        metadata: dict[str, Any],
    ) -> EncodedProblem:
        """Package the QUBO and the data needed to decode its binary solutions.

        Freeze the matrix, variable layout, constraints, compact capacity information
        and reference bits. Keep the original capacity rows available for feasibility
        checks and map each pattern key back to its placement.

        Compute the reference energy and objective offset from the decoded reference
        action. The joint HP objective uses the reference Spot contribution for this
        offset, while the Spot-only objective uses the full reference energy.
        """
        assert model.compact_capacity is not None
        layout = EncodedLayout(
            freeze(model.layout.task_pattern_vars),
            model.layout.total_vars,
        )
        compact = model.compact_capacity
        weight_scale = max((abs(val) for val in model.weights.values()), default=0.0)
        solver_input = SolverInput(
            qubo_matrix=freeze(model.qubo_matrix),
            constant=model.constant,
            layout=layout,
            reference_bits=tuple(model.reference_bits),
            task_groups=freeze(model.task_groups),
            constraints=tuple(_encode_row(row) for row in model.constraints),
            slack_groups=freeze(model.slack_groups),
            conflict_pairs=tuple(sorted(compact.conflict_pairs)),
            forbidden_vars=tuple(sorted(compact.forbidden_vars)),
            original_capacity_rows=tuple(
                _encode_row(row) for row in compact.original_rows
            ),
            capacity_stats=freeze(compact.stats),
            objective_weight_scale=weight_scale,
        )
        decode_map = DecodeMap(
            patterns=freeze(
                {(p.task_id, p.pattern_id): p for p in prepared.patterns}
            ),
            task_pattern_vars=layout.task_pattern_vars,
            running_spot=prepared.running_spot,
            waiting_tasks=prepared.joint_hp + prepared.waiting_spot,
            key=prepared.snapshot.key,
            expires_at=prepared.expires_at,
        )
        ref_energy = model.energy(model.reference_bits)
        assert model.reference_action is not None
        ref_score = self.objective.score(prepared.snapshot, model.reference_action)
        if prepared.joint_hp:
            spot_ref = math.fsum(
                val * model.reference_bits[model.layout.task_pattern_vars[key]]
                for key, val in model.weights.items()
                if key[0] not in prepared.joint_hp
            )
            obj_const = ref_score + spot_ref
        else:
            obj_const = ref_score - ref_energy
        return EncodedProblem(
            solver_input=solver_input,
            decode_map=decode_map,
            weights=freeze(weights),
            objective_constant=obj_const,
            reference_energy=ref_energy,
            objective_kind="hp_joint" if prepared.joint_hp else "spot",
            objective_metadata=freeze(metadata),
        )
