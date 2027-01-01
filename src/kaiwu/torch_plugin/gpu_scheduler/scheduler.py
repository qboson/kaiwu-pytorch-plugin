# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Public scheduling API, snapshot construction and round orchestration."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

from .config import BudgetConfig, GuardrailConfig, SchedulerConfig, _RetrySolverConfig
from .modeling import OnlineQUBOBuilder
from .postprocess import (
    CandidateSelector,
    complete_hp_decision,
    decode_online,
    minimize_whole_spot_redo,
    relocate_small_spots_to_hp_nodes,
)
from .preprocess import LocalPreprocessor
from .solver import IsingSolver, resolve_mode, solve_with_recovery
from .util.admission import AdmissionPolicy
from .util.guards import is_small_waiting_spot
from .util.objective import ActionObjective, check_encoded_hp_priority
from .util.packing import compute_released_capacities, find_extensible_ready_hps, ready_hp_jobs
from .util.pruning import assess_hold, catalog_net_gain_pruned
from .util.reference import LightweightReferencePolicy, ReferencePlanner, build_initial_witness
from .util.types import (
    ACTIVE_STATUSES,
    Budget,
    Decision,
    FrozenMap,
    JobSpec,
    JobState,
    JobStatus,
    JobType,
    ModelError,
    NodeSpec,
    NodeState,
    PublicSnapshot,
    ReadonlyJob,
    ReadonlyNode,
    Reason,
    RoundContext,
    ScheduleAction,
    SnapshotKey,
    SnapshotMismatchError,
    SolverPort,
    StageFailure,
    derive_seed,
    freeze,
    parse_decimal,
)
from .util.validation import SLOValidator, ValidationReport


def _coerce_job_type(value: str | JobType) -> JobType:
    """Normalize a job type to HP or SPOT, ignoring case and surrounding whitespace."""
    if isinstance(value, JobType):
        return value
    normalized = str(value).strip().upper()
    if normalized == "HP":
        return JobType.HP
    if normalized == "SPOT":
        return JobType.SPOT
    raise ValueError(f"Unknown job_type: {value!r}")


def _coerce_job_status(value: str | JobStatus) -> JobStatus:
    """Resolve a status name to its enum member, accepting existing members directly."""
    if isinstance(value, JobStatus):
        return value
    normalized = str(value).strip().upper()
    return JobStatus[normalized]


def _coerce_placement(
    placement: tuple[tuple[str, int], ...] | Mapping[str, int] | None,
) -> tuple[tuple[str, int], ...] | None:
    """Sort node and worker-count pairs by node ID and preserve None for absent placements."""
    if placement is None:
        return None
    if isinstance(placement, Mapping):
        return tuple(sorted((str(k), int(v)) for k, v in placement.items()))
    return tuple(sorted((str(k), int(v)) for k, v in placement))


def build_snapshot(
    nodes: Iterable[NodeState | NodeSpec | Mapping[str, Any]],
    jobs: Iterable[JobState | ReadonlyJob | Mapping[str, Any]],
    *,
    now: int = 0,
    revision: int = 0,
) -> PublicSnapshot:
    """Build an immutable ``PublicSnapshot`` from plain dataclasses or dicts.

    Automatically derives per-node active placements from active jobs.

    Args:
        nodes: Cluster GPU node definitions.
        jobs: Currently arrived cluster jobs (waiting, active, or completed).
        now: Current logical tick.
        revision: Monotonic structural revision identifier.

    Returns:
        Frozen ``PublicSnapshot`` ready for ``GPUScheduler.schedule_snapshot``.
    """
    node_specs: dict[str, NodeSpec] = {}
    node_placements: dict[str, dict[str, tuple[Decimal, int]]] = {}
    for item in nodes:
        spec = _to_node_spec(item)
        if spec.node_id in node_specs:
            raise ValueError(f"Duplicate node_id: {spec.node_id!r}")
        node_specs[spec.node_id] = spec
        node_placements[spec.node_id] = {}

    readonly_jobs: dict[str, ReadonlyJob] = {}
    for item in jobs:
        ro_job = _to_readonly_job(item)
        tid = ro_job.spec.job_id
        if tid in readonly_jobs:
            raise ValueError(f"Duplicate job_id: {tid!r}")
        readonly_jobs[tid] = ro_job
        if ro_job.status in ACTIVE_STATUSES:
            if not ro_job.placement:
                raise ValueError(f"Active job {tid!r} requires a placement")
            for nid, count in ro_job.placement:
                if nid not in node_placements:
                    raise ValueError(
                        f"Job {tid!r} references unknown node {nid!r}"
                    )
                node_placements[nid][tid] = (ro_job.spec.gpu_per_worker, count)

    readonly_nodes = {
        nid: ReadonlyNode(spec=spec, placements=freeze(node_placements[nid]))
        for nid, spec in node_specs.items()
    }
    return PublicSnapshot(
        key=SnapshotKey(at=now, structural_revision=revision),
        jobs=FrozenMap(readonly_jobs),
        nodes=FrozenMap(readonly_nodes),
    )


def _to_node_spec(item: NodeState | NodeSpec | Mapping[str, Any]) -> NodeSpec:
    """Normalize a node record or mapping to a node specification with decimal capacity."""
    if isinstance(item, NodeSpec):
        return item
    if isinstance(item, NodeState):
        return NodeSpec(
            node_id=item.node_id,
            gpu_model=item.gpu_model,
            capacity=parse_decimal(item.capacity),
        )
    return NodeSpec(
        node_id=str(item["node_id"]),
        gpu_model=str(item["gpu_model"]),
        capacity=parse_decimal(item["capacity"]),
    )


def _to_readonly_job(
    item: JobState | ReadonlyJob | Mapping[str, Any],
) -> ReadonlyJob:
    """Build the immutable job view used by the scheduler from a public state record."""
    if isinstance(item, ReadonlyJob):
        return item
    state = item if isinstance(item, JobState) else JobState(**dict(item))
    spec = JobSpec(
        job_id=state.job_id,
        organization=state.organization,
        gpu_model=state.gpu_model,
        job_type=_coerce_job_type(state.job_type),
        worker_num=state.worker_num,
        gpu_per_worker=parse_decimal(state.gpu_per_worker),
        submit_at=state.submit_at,
        hp_deadline_at=state.hp_deadline_at,
    )
    status = _coerce_job_status(state.status)
    placement = _coerce_placement(state.placement)
    exec_seg = (
        state.exec_segments
        if state.exec_segments > 0 or status == JobStatus.WAITING
        else 1
    )
    eligible = (
        state.eligible_at if state.eligible_at is not None else spec.submit_at
    )
    return ReadonlyJob(
        spec=spec,
        status=status,
        exec_segments=exec_seg,
        eviction_count=state.eviction_count,
        saved_progress=state.saved_progress,
        unsaved_progress=state.unsaved_progress,
        wait_ticks=state.wait_ticks,
        placement=placement,
        eligible_at=eligible,
    )


class GPUScheduler:
    """End-to-end single-round HP/Spot GPU cluster scheduler.

    Provides a clean public entry point over the internal QUBO scheduling
    pipeline, accepting plain node/job descriptions or immutable
    ``PublicSnapshot`` objects and returning physically validated decisions.

    Args:
        solver: Backend name (``"kaiwu_sa"`` / ``"sa"``, ``"kaiwu_cim"`` /
            ``"cim"``) or a custom
            ``SolverPort`` instance. An explicit name overrides config.mode.
        config: Defaults to time-limited SA with stateful guardrails tuned for
            multi-node 8-GPU pools. The production trace replay explicitly enables
            fixed work and relaxed fragment limits for verified moves. Pass
            ``SchedulerConfig(guardrails=GuardrailConfig.disabled())`` for
            tiny single-node or stateless deployments.

    Examples:
        >>> from kaiwu.torch_plugin.gpu_scheduler import (
        ...     GPUScheduler,
        ...     JobState,
        ...     NodeState,
        ... )
        >>> scheduler = GPUScheduler()
        >>> nodes = [NodeState("n0", "A100", 8)]
        >>> jobs = [JobState("hp1", "A100", "HP", worker_num=1, gpu_per_worker=4)]
        >>> decision = scheduler.schedule(nodes=nodes, jobs=jobs, now=0)
        >>> [p.task_id for p in decision.action.starts]
        ['hp1']
    """

    def __init__(
        self,
        solver: str | SolverPort | None = None,
        config: SchedulerConfig | None = None,
    ) -> None:
        """Resolve the solver alias or custom backend and construct the scheduling pipeline."""
        self.config = config or SchedulerConfig()
        if isinstance(solver, str):
            self.config = replace(self.config, mode=resolve_mode(solver))
            solver = None
        self._engine = make_scheduler(self.config, solver_backend=solver)
        self.validator = self._engine.validator

    @property
    def engine(self) -> QUBOScheduler:
        """Underlying internal stage orchestrator."""
        return self._engine

    def export_state(self) -> dict[str, Any]:
        """Export JSON-serializable causal guardrail state for checkpointing.

        Returns:
            dict[str, Any]: Serializable state dictionary, or an empty dict
            when running with guardrails disabled.
        """
        admission = self._engine.admission
        if admission is None:
            return {}
        return admission.export_state()

    def import_state(self, state: Mapping[str, Any] | None) -> None:
        """Restore causal guardrail state previously returned by ``export_state()``.

        Args:
            state: Previously exported state dictionary, or ``None`` to ignore.
        """
        admission = self._engine.admission
        if admission is None or not state:
            return
        admission.import_state(state)

    def reset(self) -> None:
        """Clear all internal causal guardrail history for a fresh cluster episode."""
        admission = self._engine.admission
        if admission is not None:
            admission.reset()

    def next_policy_boundary(self, snapshot: PublicSnapshot) -> int | None:
        """Return the earliest future tick when any guardrail/cooldown boundary can flip.

        Event-driven callers should never skip past this tick after an aligned hold.

        Args:
            snapshot: Current immutable cluster snapshot.

        Returns:
            int | None: Earliest future expiry tick, or ``None`` when guardrails
            are disabled or no timed boundary is pending.
        """
        admission = self._engine.admission
        if admission is None:
            return None
        return admission.earliest_policy_expiry(snapshot)

    def next_guard_boundary(self, snapshot: PublicSnapshot) -> int | None:
        """Return the earliest expiry of a waiting HP, small Spot or eviction storm guard.

        Use this during a hold with no ready jobs to skip per-job cooldowns,
        eviction history windows and headroom changes.

        Args:
            snapshot: Current immutable cluster snapshot.

        Returns:
            int | None: Earliest future guard expiry tick, or ``None`` when
            guardrails are disabled or no guard window is pending.
        """
        admission = self._engine.admission
        if admission is None:
            return None
        return admission.earliest_policy_expiry(snapshot, guards_only=True)

    def schedule_snapshot(
        self,
        snapshot: PublicSnapshot,
        *,
        seed: int | None = None,
        budget_ms: float | None = None,
    ) -> Decision:
        """Compute one validated scheduling decision for an immutable snapshot.

        Args:
            snapshot: Immutable cluster state snapshot for the current round.
            seed: Optional master seed override for deterministic reproducibility.
            budget_ms: Optional total wall-clock budget override in milliseconds.

        Returns:
            Decision: Validated scheduling decision containing starts, evictions,
            source, reason, timings, and audit diagnostics.
        """
        round_seed = derive_seed(
            self.config.seed if seed is None else seed,
            "round",
            snapshot.at,
        )
        if self.config.offline_solve_only_timing and budget_ms is None:
            budget = Budget(None)
        else:
            limit_ms = (
                self.config.budgets.total_ms if budget_ms is None else budget_ms
            )
            budget = Budget.for_ms(limit_ms)
        context = RoundContext(
            key=snapshot.key,
            seed=round_seed,
            budget=budget,
            solve_only_timing=self.config.offline_solve_only_timing,
        )
        return self._engine.schedule(snapshot, context)

    def schedule(
        self,
        nodes: Iterable[NodeState | NodeSpec | Mapping[str, Any]],
        jobs: Iterable[JobState | ReadonlyJob | Mapping[str, Any]],
        *,
        now: int = 0,
        revision: int = 0,
        seed: int | None = None,
        budget_ms: float | None = None,
    ) -> Decision:
        """Schedule one cluster round directly from node and job descriptions.

        Args:
            nodes: Node specs, ``NodeState`` objects, or plain dictionaries.
            jobs: Job specs, ``JobState`` objects, or plain dictionaries.
            now: Logical cluster timestamp tick for this round.
            revision: Monotonic structural revision identifier for snapshot checks.
            seed: Optional master seed override.
            budget_ms: Optional total wall-clock budget override in milliseconds.

        Returns:
            Decision: Validated scheduling decision for the constructed snapshot.
        """
        snapshot = build_snapshot(nodes, jobs, now=now, revision=revision)
        return self.schedule_snapshot(
            snapshot, seed=seed, budget_ms=budget_ms
        )

    def validate(
        self,
        snapshot: PublicSnapshot,
        decision: Decision,
    ) -> ValidationReport:
        """Independently verify physical and SLO validity of ``decision``.

        Args:
            snapshot: Cluster snapshot against which ``decision`` was produced.
            decision: Scheduling decision returned by ``schedule`` or
                ``schedule_snapshot``.

        Returns:
            ValidationReport: Detailed physical feasibility and HP-safety report.
        """
        return self.validator.validate(snapshot, decision.action)


@dataclass
class _RoundTrace:
    """Track stage failures and elapsed time without retaining model artifacts."""

    clock: Callable[[], int]
    stage: str = "prepare"
    timings: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=lambda: {"reference_fallback": False})

    def measure(self, name: str, callback: Callable[[], Any]) -> Any:
        """Record elapsed milliseconds even when a stage raises."""
        began = self.clock()
        try:
            return callback()
        finally:
            self.timings[f"{name}_ms"] = (self.clock() - began) / 1e6

    def timeout(self, exc: TimeoutError) -> StageFailure:
        """Preserve the selector's detail and distinguish solve from model deadlines."""
        if self.stage == "select":
            return StageFailure(Reason.SELECTION_TIMEOUT, str(exc))
        reason = Reason.SOLVER_TIMEOUT if self.stage == "solve" else Reason.LOCAL_BUDGET_EXCEEDED
        return StageFailure(reason, f"{self.stage} deadline")


class QUBOScheduler:  # pylint: disable=too-few-public-methods
    """Stage-isolated model-first QUBO scheduler orchestrating the full round."""

    def __init__(
        self,
        reference_planner: ReferencePlanner,
        preprocessor: LocalPreprocessor,
        builder: OnlineQUBOBuilder,
        solver: SolverPort,
        selector: CandidateSelector,
        validator: SLOValidator,
        budgets: BudgetConfig,
        ticks_per_second: int = 1,
        *,
        hold_objective: ActionObjective,
        guardrails: GuardrailConfig | None = None,
        retry_solver: SolverPort | None = None,
        offline_fixed_work: bool = False,
    ) -> None:
        """Wire the planning, solving, selection and validation stages to their budgets."""
        self.reference_planner = reference_planner
        self.preprocessor = preprocessor
        self.builder = builder
        self.solver = solver
        self.selector = selector
        self.validator = validator
        self.budgets = budgets
        self.ticks_per_second = ticks_per_second
        self.hold_objective = hold_objective
        self.guardrails = guardrails or GuardrailConfig.disabled()
        self.retry_solver = retry_solver
        self.offline_fixed_work = offline_fixed_work
        self.admission = (
            AdmissionPolicy(self.guardrails, ticks_per_second=ticks_per_second)
            if self.guardrails.enabled else None
        )

    def schedule(self, snapshot: PublicSnapshot, context: RoundContext) -> Decision:
        """Scope optional stateful guardrails and run post-solve refiners.

        Post-solve order preserves feasibility and monotonically improves HP
        service and fragmentation: victim swap -> maximal HP completion ->
        HP-anchored small-Spot relocation -> admission bypass check.
        """
        if self.offline_fixed_work and (
            not context.solve_only_timing or context.budget.deadline_ns is not None
        ):
            raise ValueError("Fixed-work SA requires an unbounded offline round")
        # Reject stale rounds before observing guards or attempting any HP completion.
        if context.key != snapshot.key:
            return self._hold(snapshot, Reason.SNAPSHOT_MISMATCH)
        if self.admission is None:
            return self._schedule(snapshot, context)

        with self.admission.activate(snapshot):
            decision = self._schedule(snapshot, context)
            if decision.reason == Reason.SNAPSHOT_MISMATCH:
                return decision
            decision = self._complete_action(snapshot, decision)
            # Only admitted starts may move outside the fragment mask. Never let
            # the final location retroactively qualify an inadmissible start.
            before = decision.action
            if self.guardrails.relax_fragment_limit_on_move:
                self._verify_no_admission_bypass(snapshot, decision)
            decision = self._relocate(snapshot, decision)
            self._verify_hp_service(snapshot, decision)
            if not self.guardrails.relax_fragment_limit_on_move:
                self._verify_no_admission_bypass(snapshot, decision)
            elif decision.action is not before:
                moved = self._verified_moves(snapshot, before, decision.action)
                self._verify_no_admission_bypass(snapshot, decision, moved)
            return replace(
                decision,
                diagnostics=freeze(
                    {
                        **decision.diagnostics,
                        "admission_policy": self.admission.diagnostic(),
                    }
                ),
            )

    @staticmethod
    def _verify_hp_service(snapshot: PublicSnapshot, decision: Decision) -> None:
        """Check the final physical action after HP completion and relocation."""
        priority = decision.diagnostics.get("hp_priority_check")
        if priority and not priority["ok"]:
            raise ModelError(f"HP priority violated at {snapshot.at}")
        if any(snapshot.jobs[t].spec.job_type == JobType.HP for t in decision.action.evictions):
            raise ModelError(f"HP eviction at {snapshot.at}")
        ready = ready_hp_jobs(snapshot)
        started = [
            p
            for p in decision.action.starts
            if snapshot.jobs[p.task_id].spec.job_type == JobType.HP
        ]
        if len(started) < len(ready):
            remaining = find_extensible_ready_hps(
                snapshot, compute_released_capacities(snapshot), started, ready
            )
            if remaining:
                raise ModelError(f"Non-maximal HP admission at {snapshot.at}: {remaining}")

    def _complete_action(
        self, snapshot: PublicSnapshot, decision: Decision
    ) -> Decision:
        """Apply postprocessing to a selected action when guardrails are enabled."""
        diag_updates: dict[str, Any] = {}
        if decision.source == "qubo" and decision.action.evictions:
            revised, swaps = minimize_whole_spot_redo(
                snapshot, decision.action, self.validator
            )
            if swaps:
                decision = replace(decision, action=revised)
                diag_updates["whole_spot_victim_swaps"] = swaps
        decision, completion_stats = complete_hp_decision(snapshot, decision, self.validator)
        if completion_stats["append_rounds"] or completion_stats["repack_rounds"]:
            diag_updates["hp_completion"] = completion_stats
        if diag_updates:
            decision = replace(
                decision,
                diagnostics=freeze({**decision.diagnostics, **diag_updates}),
            )
        return decision

    def _relocate(self, snapshot: PublicSnapshot, decision: Decision) -> Decision:
        """Try alternate placements for starts while respecting admission restrictions."""
        if decision.source not in ("qubo", "hp_completion") or not decision.action.starts:
            return decision
        assert self.admission is not None
        action, stats = relocate_small_spots_to_hp_nodes(
            snapshot, decision.action, self.validator,
            repeat_spot_forbids_hp_fn=self.admission.relocation_forbids_hp
        )
        if action is decision.action:
            return decision
        return replace(
            decision, action=action,
            diagnostics=freeze({**decision.diagnostics, "hp_anchored_relocation": stats}),
        )

    @staticmethod
    def _verified_moves(
        snapshot: PublicSnapshot, before: ScheduleAction, after: ScheduleAction
    ) -> frozenset[str]:
        """Derive exemptions from the internal action pair, never from diagnostics."""
        if (
            replace(after, starts=before.starts) != before
            or len(before.starts) != len(after.starts)
        ):
            raise ModelError("Relocation changed more than the placement")
        moved = set()
        for old, new in zip(before.starts, after.starts):
            if old == new:
                continue
            if any(len(p.pods) != 1 or p.pods[0][1] != 1 for p in (old, new)):
                raise ModelError(f"Relocation requires exactly one worker for {old.task_id}")
            if (
                replace(old, pods=new.pods) != new
                or not is_small_waiting_spot(snapshot, snapshot.jobs[old.task_id])
                or old.pods[0][0] in snapshot.hp_nodes
                or new.pods[0][0] not in snapshot.hp_nodes
            ):
                raise ModelError(f"Invalid small Spot relocation for {old.task_id}")
            moved.add(old.task_id)
        return frozenset(moved)

    def _verify_no_admission_bypass(
        self, snapshot: PublicSnapshot, decision: Decision,
        moved: frozenset[str] = frozenset(),
    ) -> None:
        """Verify that every Spot start fits the capacities allowed by admission."""
        assert self.admission is not None
        for pattern in decision.action.starts:
            job = snapshot.jobs[pattern.task_id]
            if job.spec.job_type != JobType.SPOT:
                continue
            caps = self.admission.capacities(
                job,
                {n: node.spec.capacity for n, node in snapshot.nodes.items()},
                relocated=pattern.task_id in moved,
            )
            if (
                not self.admission.allows(snapshot, job)
                or self.admission.cooldown(job) > snapshot.at
                or any(
                    caps[n] < job.spec.gpu_per_worker * c
                    for n, c in pattern.pods
                )
            ):
                raise ValueError(
                    f"Admission bypass in selected action for Spot {job.spec.job_id}"
                )

    def _hold(self, snapshot: PublicSnapshot, reason: Reason) -> Decision:
        """Keep the current placement and report outstanding HP demand."""
        action = ScheduleAction(
            snapshot.at,
            snapshot.structural_revision,
            snapshot.at + self.ticks_per_second,
            (),
            (),
        )
        report = self.validator.validate(snapshot, action)
        return Decision(snapshot.key, action, "hold", reason, report.hp_missing)

    def _schedule(
        self,
        snapshot: PublicSnapshot,
        context: RoundContext,
    ) -> Decision:
        """Run one round, mapping errors to a hold or a validated reference action."""
        trace = _RoundTrace(context.budget.clock)
        started = trace.clock()
        try:
            context.check()
            result = self._run_pipeline(snapshot, context, trace)
        except SnapshotMismatchError as exc:
            result = StageFailure(Reason.SNAPSHOT_MISMATCH, str(exc))
        except TimeoutError as exc:
            result = trace.timeout(exc)
        except (ValueError, ModelError, RuntimeError) as exc:
            result = StageFailure(Reason.MODEL_INVALID, str(exc))

        if isinstance(result, StageFailure):
            result = self._resolve_failure(snapshot, context, trace, result)
        trace.timings["total_ms"] = (trace.clock() - started) / 1e6
        return replace(
            result,
            timings=freeze(trace.timings),
            diagnostics=freeze({**result.diagnostics, **trace.diagnostics}),
        )

    def _run_pipeline(
        self,
        snapshot: PublicSnapshot,
        context: RoundContext,
        trace: _RoundTrace,
    ) -> Decision | StageFailure:
        """Stop on a certified hold or the first failed stage.

        Keep preparation, encoding and solver outputs local to this round.
        Reserve selection, commit and fallback time until the solve is complete.
        """
        diagnostics = trace.diagnostics
        bound = trace.measure("hold_screen", lambda: assess_hold(snapshot, self.hold_objective))
        if bound.get("certified"):
            diagnostics["spot_hold_certificate"] = bound
            return StageFailure(Reason.NO_OPPORTUNITY)

        reserve = self.budgets.select_ms + self.budgets.commit_ms + self.budgets.reference_ms
        prepared = trace.measure(
            "prepare",
            lambda: self.preprocessor.prepare(
                snapshot,
                context.child(self.budgets.prepare_ms, reserve),
                expires_at=snapshot.at + self.ticks_per_second,
            ),
        )
        if isinstance(prepared, StageFailure):
            return prepared
        diagnostics.update(prepared.diagnostics)

        if self.guardrails.enabled and catalog_net_gain_pruned(prepared, self.hold_objective):
            diagnostics["spot_hold_certificate"] = {
                "result": "catalog_net_gain_pruned",
                "certified": True,
                "aligned_hold": True,
            }
            return StageFailure(Reason.NO_OPPORTUNITY, "catalog_net_gain_pruned")

        trace.stage = "encode"
        encoded = trace.measure(
            "encode",
            lambda: self.builder.build(
                prepared,
                context.child(self.budgets.encode_ms, reserve),
            ),
        )
        if isinstance(encoded, StageFailure):
            return encoded
        if self.guardrails.enabled and encoded.objective_kind == "hp_joint":
            priority = check_encoded_hp_priority(encoded)
            if priority["checked"]:
                diagnostics["hp_priority_check"] = priority

        solver_input = encoded.solver_input
        bits, strategy = build_initial_witness(prepared, encoded)
        if bits is not None:
            witness_action = decode_online(bits, encoded)
            if self.validator.validate(snapshot, witness_action).is_valid():
                solver_input = replace(solver_input, reference_bits=bits)
                diagnostics["warm_witness_strategy"] = strategy
                diagnostics["warm_witness_used"] = True

        trace.stage = "solve"
        diagnostics["solver_attempted"] = True
        diagnostics["objective_kind"] = encoded.objective_kind
        # Keep the same unbounded context for sampling and empty-pool recovery.
        solve_ctx = context if self.offline_fixed_work else context.child(
            self.budgets.solve_ms, reserve, solver=True
        )
        solved = trace.measure(
            "solve",
            lambda: solve_with_recovery(
                solver_input, solve_ctx, self.solver, self.retry_solver
            ),
        )
        diagnostics.update(
            backend=solved.backend,
            solver_status=solved.status,
            solver_diagnostics=solved.diagnostics,
        )
        trace.stage = "select"
        return trace.measure(
            "select",
            lambda: self.selector.select(
                snapshot, prepared, encoded, solved,
                context.child(self.budgets.select_ms, self.budgets.commit_ms),
            ),
        )

    def _resolve_failure(
        self,
        snapshot: PublicSnapshot,
        context: RoundContext,
        trace: _RoundTrace,
        failure: StageFailure,
    ) -> Decision:
        """Keep a hold for no opportunity or stale input. Otherwise try the reference."""
        hold = self._hold(snapshot, failure.reason)
        if failure.reason == Reason.NO_OPPORTUNITY:
            return hold
        diagnostics = trace.diagnostics
        diagnostics.update(
            failed_stage=trace.stage,
            stage_error=failure.detail,
            model_failure_reason=failure.reason.value,
        )
        if failure.reason == Reason.SNAPSHOT_MISMATCH:
            return hold
        try:
            fallback_ctx = context.child(self.budgets.reference_ms, self.budgets.commit_ms)
            fallback_ctx.check(snapshot)
            diagnostics["reference_fallback"] = True
            reference_plan = trace.measure(
                "reference",
                lambda: self.reference_planner.plan(snapshot, fallback_ctx),
            )
            return Decision(
                key=snapshot.key,
                action=reference_plan.action,
                source="reference",
                reason=failure.reason,
                hp_missing=reference_plan.hp_missing,
                diagnostics=freeze(
                    {
                        **reference_plan.diagnostics,
                        "reference_repair": reference_plan.repair_status,
                    }
                ),
            )
        except (ModelError, ValueError, RuntimeError, TimeoutError) as exc:
            diagnostics["reference_fallback_error"] = str(exc)
            return hold


def make_scheduler(
    config: SchedulerConfig | None = None,
    *,
    solver_backend: SolverPort | None = None,
) -> QUBOScheduler:
    """Assemble the planning, encoding, solving and selection stages for one scheduler.

    A supplied solver_backend replaces the configured solver. Fixed-work execution
    requires built-in Kaiwu SA.

    Built-in SA also gets a single-restart retry solver without a warm start. The same
    objective and validator are shared across the pipeline. Attach stateful admission
    only when guardrails are enabled.
    """
    cfg = config or SchedulerConfig()
    if cfg.solver.offline_fixed_work and solver_backend is not None:
        raise ValueError("Fixed-work mode requires the built-in Kaiwu SA backend")
    objective = ActionObjective(cfg.objective, cfg.ticks_per_second)
    validator = SLOValidator()
    policy = LightweightReferencePolicy(objective, cfg.ticks_per_second)
    planner = ReferencePlanner(policy, validator)
    solver = solver_backend
    retry_solver = None
    if solver is None:
        solver = IsingSolver(cfg.mode, cfg.solver)
        if cfg.mode == "kaiwu_sa":
            retry_solver = IsingSolver(
                "sa", _RetrySolverConfig(offline_fixed_work=cfg.solver.offline_fixed_work),
                warm_start=False,
            )
    return QUBOScheduler(
        reference_planner=planner,
        preprocessor=LocalPreprocessor(cfg.catalog, objective=objective),
        builder=OnlineQUBOBuilder(objective),
        solver=solver,
        selector=CandidateSelector(
            validator,
            objective,
        ),
        validator=validator,
        budgets=cfg.budgets,
        ticks_per_second=cfg.ticks_per_second,
        hold_objective=objective,
        guardrails=cfg.guardrails,
        retry_solver=retry_solver,
        offline_fixed_work=cfg.solver.offline_fixed_work,
    )
