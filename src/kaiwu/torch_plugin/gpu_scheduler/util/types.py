# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Immutable task, node, snapshot and scheduling stage contracts."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from functools import cached_property
from types import MappingProxyType
from typing import Any, Protocol


MAX_SOLVER_CANDIDATES = 10


class DataError(Exception):
    """Raised when input trace or cluster data violates schema invariants."""


class InvariantError(Exception):
    """Raised when an internal physical invariant is violated."""


class ModelError(Exception):
    """Raised when local scope construction, encoding, or decoding fails."""


class EmptyCandidateCatalogError(ModelError):
    """Raised when model-first screening finishes cleanly with zero candidates."""


class SnapshotMismatchError(ValueError):
    """Raised when stage inputs belong to inconsistent snapshot keys."""


class Reason(Enum):
    """Diagnostic reason codes attached to scheduling decisions."""

    OK = "OK"
    NO_OPPORTUNITY = "NO_OPPORTUNITY"
    HP_WITNESS_MISSING = "HP_WITNESS_MISSING"
    HP_JOINT_PRECISION_EXCEEDED = "HP_JOINT_PRECISION_EXCEEDED"
    LOCAL_BUDGET_EXCEEDED = "LOCAL_BUDGET_EXCEEDED"
    NO_PATTERN = "NO_PATTERN"
    MODEL_INFEASIBLE = "MODEL_INFEASIBLE"
    MODEL_INVALID = "MODEL_INVALID"
    SNAPSHOT_MISMATCH = "SNAPSHOT_MISMATCH"
    SELECTION_TIMEOUT = "SELECTION_TIMEOUT"
    SOLVER_TIMEOUT = "SOLVER_TIMEOUT"
    SOLVER_UNAVAILABLE = "SOLVER_UNAVAILABLE"
    SOLVER_EMPTY = "SOLVER_EMPTY"
    INVALID_BITS = "INVALID_BITS"
    PHYSICAL_INVALID = "PHYSICAL_INVALID"
    STALE_SNAPSHOT = "STALE_SNAPSHOT"
    COMMIT_DEADLINE = "COMMIT_DEADLINE"


class JobType(Enum):
    """Supported cluster job priority classes."""

    HP = "HP"
    SPOT = "Spot"


class JobStatus(Enum):
    """Public lifecycle states of a cluster job."""

    WAITING = "WAITING"
    RUNNING = "RUNNING"
    CHECKPOINTING = "CHECKPOINTING"
    RECOVERING = "RECOVERING"
    COMPLETED = "COMPLETED"


ACTIVE_STATUSES: tuple[JobStatus, ...] = (
    JobStatus.RUNNING,
    JobStatus.CHECKPOINTING,
    JobStatus.RECOVERING,
)


def is_exact_int(value: Any) -> bool:
    """Return True if value is an integer and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def parse_decimal(value: str | int | Decimal) -> Decimal:
    """Parse a string, int, or Decimal into an exact finite Decimal.

    Args:
        value: Numeric representation excluding raw floats.

    Returns:
        Exact finite ``Decimal`` instance.

    Raises:
        ValueError: If ``value`` is a float or not finite.
    """
    if isinstance(value, float):
        raise ValueError(
            "Cannot parse float directly to Decimal; pass a str, int, or Decimal."
        )
    parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    if not parsed.is_finite():
        raise ValueError(f"Non-finite Decimal value: {value!r}")
    return parsed


def common_gpu_unit(values: list[Decimal]) -> Decimal:
    """Return the largest exact unit dividing every positive GPU quantity.

    Decimal ratios are already reduced. Their common unit is the GCD of the
    numerators divided by the LCM of the denominators. Zeros impose no constraint.
    """
    numerator, denominator = 0, 1
    for value in values:
        if value:
            num, den = value.as_integer_ratio()
            numerator = math.gcd(numerator, num) if numerator else num
            denominator = math.lcm(denominator, den)
    return Decimal(numerator or 1) / denominator


def to_units_exact(value: Decimal, unit: Decimal) -> int:
    """Convert an exact multiple of ``unit`` to an integer count."""
    count, remainder = divmod(value, unit)
    if remainder:
        raise ValueError(f"Value {value} is not an exact multiple of unit {unit}")
    return int(count)


class FrozenMap(Mapping[Any, Any]):
    """Read-only mapping wrapper used to enforce snapshot immutability."""

    __slots__ = ("_data",)
    _data: MappingProxyType[Any, Any]

    def __init__(self, values: Any = ()) -> None:
        """Copy the input into a read-only mapping proxy."""
        object.__setattr__(self, "_data", MappingProxyType(dict(values)))

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject attribute reassignment after construction."""
        raise TypeError("FrozenMap is read-only")

    def __getitem__(self, key: Any) -> Any:
        """Look up the stored value by key."""
        return self._data[key]

    def __iter__(self) -> Iterator[Any]:
        """Iterate over keys in insertion order."""
        return iter(self._data)

    def __contains__(self, key: object) -> bool:
        """Test key membership in the frozen mapping."""
        return key in self._data

    def __len__(self) -> int:
        """Return the number of stored entries."""
        return len(self._data)

    def keys(self):
        """Return a direct view over the immutable backing keys."""
        return self._data.keys()

    def values(self):
        """Return a direct view over the immutable backing values."""
        return self._data.values()

    def get(self, key: Any, default: Any = None) -> Any:
        """Look up ``key`` directly on the immutable backing map."""
        return self._data.get(key, default)

    def items(self):
        """Iterate the immutable backing map directly on the solver hot path."""
        return self._data.items()

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenMap:
        """Share the frozen mapping when copying a snapshot."""
        return self

    def __repr__(self) -> str:
        """Show the mapping contents in constructor form."""
        return f"FrozenMap({dict(self._data)!r})"


_IMMUTABLE_VALUES = (str, int, float, bool, Decimal, bytes, FrozenMap)


def freeze(value: Any) -> Any:
    """Recursively freeze mappings, lists, tuples, and sets."""
    if value is None or isinstance(value, _IMMUTABLE_VALUES):
        return value
    if isinstance(value, Mapping):
        return FrozenMap((key, freeze(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(value)
    return value


@dataclass(frozen=True)
class JobSpec:
    """Immutable specification of a cluster job.

    Corresponds to paper symbols ``w_i`` (``worker_num``), ``g_i``
    (``gpu_per_worker``), and ``d_i = w_i * g_i`` (``total_demand``).
    """

    job_id: str
    organization: str
    gpu_model: str
    job_type: JobType
    worker_num: int
    gpu_per_worker: Decimal
    submit_at: int
    hp_deadline_at: int | None = None

    def __post_init__(self) -> None:
        """Validate job identity and worker requirements and normalize GPU quantities."""
        if not self.job_id:
            raise ValueError("job_id must be non-empty")
        if not self.gpu_model:
            raise ValueError("gpu_model must be non-empty")
        if not is_exact_int(self.worker_num) or self.worker_num <= 0:
            raise ValueError(
                f"Job {self.job_id} has non-positive worker_num {self.worker_num}"
            )
        gpu_req = parse_decimal(self.gpu_per_worker)
        if gpu_req <= 0:
            raise ValueError(
                f"Job {self.job_id} has non-positive gpu_per_worker {gpu_req}"
            )
        object.__setattr__(self, "gpu_per_worker", gpu_req)
        if not is_exact_int(self.submit_at) or self.submit_at < 0:
            raise ValueError(
                f"Job {self.job_id} has invalid submit_at {self.submit_at}"
            )
        if self.hp_deadline_at is not None and (
            not is_exact_int(self.hp_deadline_at)
            or self.hp_deadline_at < self.submit_at
        ):
            raise ValueError("hp_deadline_at must be an integer tick >= submit_at")

    @property
    def total_demand(self) -> Decimal:
        """Total GPU demand ``worker_num * gpu_per_worker``."""
        return Decimal(self.worker_num) * self.gpu_per_worker


@dataclass(frozen=True)
class NodeSpec:
    """Immutable specification of a GPU node (paper symbol ``S_j``)."""

    node_id: str
    gpu_model: str
    capacity: Decimal

    def __post_init__(self) -> None:
        """Validate node identity and normalize the positive GPU capacity."""
        if not self.node_id:
            raise ValueError("node_id must be non-empty")
        if not self.gpu_model:
            raise ValueError("gpu_model must be non-empty")
        cap = parse_decimal(self.capacity)
        if cap <= 0:
            raise ValueError(f"Node {self.node_id} has non-positive capacity {cap}")
        object.__setattr__(self, "capacity", cap)


@dataclass(frozen=True)
class SnapshotKey:
    """Unique logical timestamp and structural revision of a cluster snapshot."""

    at: int
    structural_revision: int


@dataclass(frozen=True)
class ReadonlyJob:
    """Public read-only view of a job at scheduling time.

    Field mapping to paper notation:
    - ``exec_segments``: ``E_i`` (started/resumed execution segments)
    - ``eviction_count``: ``v_i`` (number of preemptions)
    - ``saved_progress``: ``c_i`` (checkpointed effective ticks)
    - ``unsaved_progress``: ``r_i`` (uncheckpointed effective ticks)
    - ``wait_ticks``: ``Q_i`` (cumulative waiting ticks)
    """

    spec: JobSpec
    status: JobStatus
    exec_segments: int = 0
    eviction_count: int = 0
    saved_progress: int = 0
    unsaved_progress: int = 0
    wait_ticks: int = 0
    placement: tuple[tuple[str, int], ...] | None = None
    eligible_at: int = 0

    @classmethod
    def from_mutable(cls, job: Any) -> ReadonlyJob:
        """Create a ``ReadonlyJob`` from any compatible job object."""
        return cls(
            spec=job.spec,
            status=job.status,
            exec_segments=job.exec_segments,
            eviction_count=job.eviction_count,
            saved_progress=job.saved_progress,
            unsaved_progress=job.unsaved_progress,
            wait_ticks=job.wait_ticks,
            placement=job.placement,
            eligible_at=job.eligible_at,
        )


def placement_gpu(entry: tuple[Decimal, int]) -> Decimal:
    """Return the occupied GPU capacity for a node placement entry."""
    return entry[0] * entry[1]


@dataclass(frozen=True)
class ReadonlyNode:
    """Public read-only view of a GPU node and its current placements."""

    spec: NodeSpec
    placements: FrozenMap = field(default_factory=FrozenMap)

    @cached_property
    def used_capacity(self) -> Decimal:
        """Total occupied capacity, fixed for this immutable node."""
        return sum(map(placement_gpu, self.placements.values()), Decimal("0"))

    @property
    def free_capacity(self) -> Decimal:
        """Unallocated GPU capacity on this node."""
        return self.spec.capacity - self.used_capacity


@dataclass(frozen=True)
class NodeProfile:
    """Largest physical node of one GPU model, independent of occupancy."""

    capacity: Decimal

    def is_whole(self, job: ReadonlyJob) -> bool:
        """A whole worker occupies one full-size node, regardless of gang width."""
        return job.spec.gpu_per_worker == self.capacity

    def is_partial(self, job: ReadonlyJob) -> bool:
        """A worker smaller than a full-size node may share a node."""
        return job.spec.gpu_per_worker < self.capacity

    def half_slots(self, free: int) -> int:
        """Count half-node slots after the guard's existing free-GPU rounding."""
        return int(Decimal(2 * free) // self.capacity)


@dataclass(frozen=True)
class _PoolUsage:
    """Node counts and residual slots used by admission, guards and scoring."""

    full_nodes: int
    hp_free: int
    empty_nodes: tuple[str, ...]
    half_slots: int
    free_on_hp: int


@dataclass(frozen=True)
class PublicSnapshot:
    """Immutable public cluster state visible to all scheduling stages."""

    key: SnapshotKey
    jobs: FrozenMap
    nodes: FrozenMap

    @cached_property
    def node_profiles(self) -> FrozenMap:
        """Derive immutable profiles once per snapshot, never from job demand."""
        largest: dict[str, Decimal] = {}
        for node in self.nodes.values():
            model, capacity = node.spec.gpu_model, node.spec.capacity
            if model not in largest or capacity > largest[model]:
                largest[model] = capacity
        return FrozenMap({model: NodeProfile(size) for model, size in largest.items()})

    @cached_property
    def hp_nodes(self) -> frozenset[str]:
        """Nodes occupied by HP, including smaller nodes in heterogeneous pools."""
        return frozenset(
            nid for nid, node in self.nodes.items()
            if any(self.jobs[tid].spec.job_type == JobType.HP for tid in node.placements)
        )

    @cached_property
    def pool_usage(self) -> FrozenMap:
        """Share one snapshot's counts across guards without caching across revisions."""
        groups: dict[str, list[str]] = {}
        for nid, node in self.nodes.items():
            groups.setdefault(node.spec.gpu_model, []).append(nid)
        usage = {}
        hp_nodes = self.hp_nodes
        for pool, nodes in groups.items():
            profile = self.node_profiles[pool]
            full = hp_free = half_slots = free_on_hp = 0
            empty = []
            for nid in nodes:
                node = self.nodes[nid]
                if node.spec.capacity == profile.capacity:
                    full += 1
                    hp_free += nid not in hp_nodes
                    if not node.used_capacity:
                        empty.append(nid)
                # Partial nodes contribute HP fragments too, but never full-node slots.
                if nid in hp_nodes:
                    free = round(float(node.free_capacity))
                    if free > 0:
                        half_slots += profile.half_slots(free)
                        free_on_hp += free
            usage[pool] = _PoolUsage(full, hp_free, tuple(empty), half_slots, free_on_hp)
        return FrozenMap(usage)

    def profile(self, job: ReadonlyJob) -> NodeProfile:
        """Return the node specification for a job in a known GPU pool."""
        return self.node_profiles[job.spec.gpu_model]

    def is_whole_worker(self, job: ReadonlyJob) -> bool:
        """A job without a matching GPU pool cannot claim a whole node."""
        profile = self.node_profiles.get(job.spec.gpu_model)
        return profile is not None and profile.is_whole(job)

    def is_partial_worker(self, job: ReadonlyJob) -> bool:
        """Classify the worker against its own GPU pool."""
        profile = self.node_profiles.get(job.spec.gpu_model)
        return profile is not None and profile.is_partial(job)

    def is_full_size(self, node_id: str, available: Decimal | None = None) -> bool:
        """Optionally require that all of the node's capacity is available."""
        spec = self.nodes[node_id].spec
        return spec.capacity == self.node_profiles[spec.gpu_model].capacity and (
            available is None or available == spec.capacity
        )

    @property
    def at(self) -> int:
        """Current logical tick."""
        return self.key.at

    @property
    def structural_revision(self) -> int:
        """Monotonic structural revision counter."""
        return self.key.structural_revision


@dataclass(frozen=True)
class Pattern:
    """Complete whole-gang placement pattern for a single job."""

    task_id: str
    pattern_id: int
    pods: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        """Canonicalize the placement by sorting worker counts by node ID."""
        if not isinstance(self.pods, tuple) or len(self.pods) > 1:
            object.__setattr__(self, "pods", tuple(sorted(self.pods, key=lambda item: item[0])))


@dataclass(frozen=True)
class ScheduleAction:
    """Atomic scheduling action containing job starts and whole-gang evictions."""

    snapshot_at: int
    structural_revision: int
    expires_at: int
    starts: tuple[Pattern, ...]
    evictions: tuple[str, ...]


def resolve_unsaved_progress(
    *,
    unsaved_progress: int | None = None,
    segment_runtime: int | None = None,
    checkpoint_interval_s: int = 3600,
    ticks_per_second: int = 1,
) -> int:
    """Return measured unsaved ticks (including zero), or estimate them.

    Count only effective running ticks since the latest start or recovery.
    A zero checkpoint interval means the whole segment would be lost.
    """
    if unsaved_progress is not None:
        if not is_exact_int(unsaved_progress) or unsaved_progress < 0:
            raise ValueError("unsaved_progress must be a nonnegative integer")
        return unsaved_progress
    if segment_runtime is None or not is_exact_int(segment_runtime) or segment_runtime < 0:
        raise ValueError("segment_runtime must be a nonnegative integer")
    if not is_exact_int(checkpoint_interval_s) or checkpoint_interval_s < 0:
        raise ValueError("checkpoint_interval_s must be a nonnegative integer")
    if not is_exact_int(ticks_per_second) or ticks_per_second <= 0:
        raise ValueError("ticks_per_second must be a positive integer")
    if checkpoint_interval_s == 0:
        return segment_runtime
    return segment_runtime % (checkpoint_interval_s * ticks_per_second)


@dataclass(frozen=True)
class NodeState:
    """User-friendly node description for single-round scheduling."""

    node_id: str
    gpu_model: str
    capacity: str | int | Decimal


@dataclass(frozen=True)
class JobState:
    """User-friendly job description for single-round scheduling."""

    job_id: str
    gpu_model: str
    job_type: str | JobType
    worker_num: int
    gpu_per_worker: str | int | Decimal
    submit_at: int = 0
    status: str | JobStatus = JobStatus.WAITING
    organization: str = "default"
    hp_deadline_at: int | None = None
    placement: tuple[tuple[str, int], ...] | Mapping[str, int] | None = None
    exec_segments: int = 0
    eviction_count: int = 0
    saved_progress: int = field(default=0)
    unsaved_progress: int = 0
    wait_ticks: int = 0
    eligible_at: int | None = None


def derive_seed(master_seed: int, *parts: Any) -> int:
    """Derive a deterministic 64-bit seed independent of process hash."""
    payload = json.dumps(
        [master_seed, *parts], ensure_ascii=False, separators=(",", ":")
    )
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class Budget:
    """Monotonic wall-clock deadline supporting bounded child stage budgets."""

    def __init__(
        self,
        deadline_ns: int | None,
        clock: Callable[[], int] | None = None,
    ) -> None:
        """Store the absolute deadline and the clock used for cooperative budget checks."""
        self.deadline_ns = deadline_ns
        self.clock = clock or time.perf_counter_ns

    @classmethod
    def for_ms(
        cls,
        milliseconds: float,
        clock: Callable[[], int] | None = None,
    ) -> Budget:
        """Create a budget expiring ``milliseconds`` from now."""
        active_clock = clock or time.perf_counter_ns
        return cls(active_clock() + int(milliseconds * 1e6), active_clock)

    def remaining_ms(self) -> float:
        """Return remaining wall-clock budget in milliseconds."""
        if self.deadline_ns is None:
            return float("inf")
        return max(0.0, (self.deadline_ns - self.clock()) / 1e6)

    def checkpoint(self) -> None:
        """Raise ``TimeoutError`` when the budget deadline has expired."""
        if self.deadline_ns is not None and self.clock() >= self.deadline_ns:
            raise TimeoutError("Budget exceeded")

    def child(self, milliseconds: float, reserve_ms: float = 0.0) -> Budget:
        """Derive a child budget bounded by the parent deadline minus reserve."""
        deadline = self.clock() + int(milliseconds * 1e6)
        if self.deadline_ns is not None:
            parent_cap = self.deadline_ns - int(reserve_ms * 1e6)
            deadline = min(parent_cap, deadline)
        return Budget(deadline, self.clock)


@dataclass(frozen=True)
class RoundContext:
    """Immutable per-round context binding snapshot key, seed, and budget."""

    key: SnapshotKey
    seed: int
    budget: Budget
    solve_only_timing: bool = False

    def child(
        self,
        milliseconds: float,
        reserve_ms: float = 0.0,
        *,
        solver: bool = False,
    ) -> RoundContext:
        """Create a child context with a sub-stage wall-clock budget."""
        if self.solve_only_timing and not solver:
            return self
        return RoundContext(
            self.key,
            self.seed,
            self.budget.child(milliseconds, reserve_ms),
        )

    def check(self, snapshot: PublicSnapshot | None = None) -> None:
        """Verify deadline and optional snapshot key consistency."""
        self.budget.checkpoint()
        if snapshot is not None and snapshot.key != self.key:
            raise SnapshotMismatchError("Round snapshot key mismatch")


@dataclass(frozen=True)
class StageFailure:
    """Explicit structured stage failure replacing ambiguous ``None`` returns."""

    reason: Reason
    detail: str = ""


@dataclass(frozen=True)
class ReferencePlan:
    """Validated reference plan and HP service witness status."""

    action: ScheduleAction
    hp_missing: tuple[str, ...]
    all_hp_served: bool
    repair_status: str = "not_needed"
    diagnostics: FrozenMap = field(default_factory=FrozenMap)


@dataclass(frozen=True)
class PreparedProblem:
    """Candidate patterns and their validity horizon for this snapshot."""

    snapshot: PublicSnapshot
    patterns: tuple[Pattern, ...]
    expires_at: int
    remaining_capacity: FrozenMap
    gpu_unit: Decimal
    reference_pattern_indices: tuple[int, ...]
    running_spot: tuple[str, ...]
    waiting_spot: tuple[str, ...]
    pod_sizes: FrozenMap
    pools: FrozenMap
    diagnostics: FrozenMap = field(default_factory=FrozenMap)
    joint_hp: tuple[str, ...] = ()


@dataclass(frozen=True)
class EncodedLayout:
    """Variable index mapping for an encoded QUBO matrix."""

    task_pattern_vars: FrozenMap
    total_vars: int


@dataclass(frozen=True)
class EncodedRow:
    """Exact integer capacity constraint row."""

    coefficients: FrozenMap
    rhs: int


@dataclass(frozen=True)
class SolverInput:
    """Pure encoded QUBO input decoupled from cluster snapshot objects."""

    qubo_matrix: FrozenMap
    constant: float
    layout: EncodedLayout
    reference_bits: tuple[int, ...]
    task_groups: FrozenMap
    constraints: tuple[EncodedRow, ...]
    slack_groups: FrozenMap
    conflict_pairs: tuple[tuple[int, int], ...] = ()
    forbidden_vars: tuple[int, ...] = ()
    original_capacity_rows: tuple[EncodedRow, ...] = ()
    capacity_stats: FrozenMap = field(default_factory=FrozenMap)
    objective_weight_scale: float = 0.0

    @cached_property
    def conflict_neighbors(self) -> tuple[int, ...]:
        """Cache directed edge bitsets for large conflict graphs."""
        neighbors = [0] * self.layout.total_vars
        for i, j in self.conflict_pairs:
            neighbors[i] |= 1 << j
        return tuple(neighbors)

    def energy(self, bits: list[int] | tuple[int, ...]) -> float:
        """Evaluate QUBO energy ``constant + x^T Q x`` for a binary vector."""
        return self.constant + sum(
            weight for (i, j), weight in self.qubo_matrix.items() if bits[i] and bits[j]
        )


@dataclass(frozen=True)
class DecodeMap:
    """Mapping from binary solver variables back to physical patterns."""

    patterns: FrozenMap
    task_pattern_vars: FrozenMap
    running_spot: tuple[str, ...]
    waiting_tasks: tuple[str, ...]
    key: SnapshotKey
    expires_at: int


@dataclass(frozen=True)
class EncodedProblem:
    """Full output of QUBO encoding separating solver input from decode map."""

    solver_input: SolverInput
    decode_map: DecodeMap
    weights: FrozenMap
    objective_constant: float
    reference_energy: float
    objective_kind: str = "spot"
    objective_metadata: FrozenMap = field(default_factory=FrozenMap)


@dataclass(frozen=True)
class SolverResult:
    """Validated stage output produced by a solver port."""

    status: str
    backend: str
    samples: tuple[tuple[int, ...], ...]
    elapsed_ms: float
    seed: int
    diagnostics: FrozenMap

    def __post_init__(self) -> None:
        """Bound and freeze results from both built-in and user-supplied solvers."""
        rows = self.samples[:MAX_SOLVER_CANDIDATES]
        object.__setattr__(self, "samples", tuple(tuple(row) for row in rows))
        object.__setattr__(self, "diagnostics", freeze(self.diagnostics))


@dataclass(frozen=True)
class Decision:
    """Final scheduling decision returned for one cluster snapshot."""

    key: SnapshotKey
    action: ScheduleAction
    source: str
    reason: Reason
    hp_missing: tuple[str, ...] = ()
    timings: FrozenMap = field(default_factory=FrozenMap)
    diagnostics: FrozenMap = field(default_factory=FrozenMap)


class SolverPort(Protocol):  # pylint: disable=too-few-public-methods
    """Protocol for encoded-only QUBO/Ising optimization backends."""

    def solve(
        self, model: SolverInput, context: RoundContext
    ) -> SolverResult:
        """Return candidate binary vectors for ``model`` within budget."""
