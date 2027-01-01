"""Single-round scheduling decisions through GPUScheduler, including solver recovery."""

from __future__ import annotations

import pytest

from kaiwu.torch_plugin.gpu_scheduler import (
    Budget,
    GPUScheduler,
    GuardrailConfig,
    JobState,
    NodeState,
    SolverResult,
    Reason,
    RoundContext,
    SchedulerConfig,
    SnapshotKey,
    SolverConfig,
    build_snapshot,
)
from kaiwu.torch_plugin.gpu_scheduler.util.types import EmptyCandidateCatalogError, SnapshotMismatchError


@pytest.fixture
def witness_solver():
    """Return the verified initial solution without sampling or an SDK license."""

    class WitnessSolver:
        def solve(self, model, context):
            return SolverResult("ok", "witness", (model.reference_bits,), 0.0, context.seed, {})

    return WitnessSolver()


@pytest.mark.parametrize(
    "component, method, stage, reason",
    [
        ("preprocessor", "prepare", "prepare", Reason.LOCAL_BUDGET_EXCEEDED),
        ("builder", "build", "encode", Reason.LOCAL_BUDGET_EXCEEDED),
        ("solver", "solve", "solve", Reason.SOLVER_TIMEOUT),
        ("selector", "select", "select", Reason.SELECTION_TIMEOUT),
    ],
)
def test_stage_timeout_reports_origin_and_uses_reference(witness_solver, monkeypatch, component, method, stage, reason):
    """A failed stage must leave enough context to plan and validate a fallback."""
    scheduler = GPUScheduler(witness_solver, SchedulerConfig(guardrails=GuardrailConfig.disabled()))

    def expire(*args, **kwargs):
        raise TimeoutError("timer expired")

    monkeypatch.setattr(getattr(scheduler.engine, component), method, expire)
    decision = scheduler.schedule([NodeState("n", "A", 8)], [JobState("hp", "A", "HP", 1, 4)])
    assert decision.reason == reason and decision.source == "reference"
    assert decision.diagnostics["failed_stage"] == stage
    detail = "timer expired" if stage == "select" else f"{stage} deadline"
    assert decision.diagnostics["stage_error"] == detail
    assert decision.diagnostics["reference_fallback"]
    assert decision.action.starts[0].task_id == "hp"
    assert f"{stage}_ms" in decision.timings and "reference_ms" in decision.timings


def test_stale_selection_skips_reference_and_hp_completion(witness_solver, monkeypatch):
    """A snapshot mismatch detected after solving cannot authorize any starts."""
    scheduler = GPUScheduler(witness_solver)

    def stale(*args):
        raise SnapshotMismatchError("stale at selection")

    monkeypatch.setattr(scheduler.engine.selector, "select", stale)
    decision = scheduler.schedule([NodeState("n", "A", 8)], [JobState("hp", "A", "HP", 1, 4)])
    assert decision.reason == Reason.SNAPSHOT_MISMATCH
    assert decision.diagnostics["failed_stage"] == "select"
    assert not decision.diagnostics["reference_fallback"]
    assert not decision.action.starts and not decision.action.evictions


def test_scheduler_evicts_the_spot_with_less_unsaved_progress(witness_solver) -> None:
    """An eight-GPU HP can run on either node, so evict the cheaper Spot."""
    scheduler = GPUScheduler(solver=witness_solver)
    nodes = [NodeState("n0", "A100", 8), NodeState("n1", "A100", 8)]
    jobs = [
        JobState("spot_cheap", "A100", "Spot", 1, 4, status="RUNNING",
                 placement={"n0": 1}, unsaved_progress=5),
        JobState("spot_expensive", "A100", "Spot", 1, 4, status="RUNNING",
                 placement={"n1": 1}, unsaved_progress=2000),
        JobState("hp_big", "A100", "HP", 1, 8, submit_at=10),
    ]
    snapshot = build_snapshot(nodes, jobs, now=10, revision=1)
    decision = scheduler.schedule_snapshot(snapshot, seed=7)
    report = scheduler.validate(snapshot, decision)

    assert report.is_valid()
    assert report.hp_service_ok
    assert decision.reason == Reason.OK
    assert decision.action.evictions == ("spot_cheap",)
    assert [(p.task_id, p.pods) for p in decision.action.starts] == [("hp_big", (("n0", 1),))]


def test_empty_catalog_maps_to_hold_without_fallback(witness_solver, monkeypatch) -> None:
    """EmptyCandidateCatalogError maps cleanly to Reason.NO_OPPORTUNITY hold."""
    from kaiwu.torch_plugin.gpu_scheduler import preprocess

    def _empty(*args, **kwargs):
        raise EmptyCandidateCatalogError("empty_candidate_catalog")

    monkeypatch.setattr(preprocess, "build_all_nodes_problem", _empty)
    snap = build_snapshot(
        nodes=[NodeState(n, "A100", 8) for n in ("a", "b")],
        jobs=[JobState("s0", "A100", "Spot", worker_num=1, gpu_per_worker=4)],
        now=0,
    )
    decision = GPUScheduler(solver=witness_solver).schedule_snapshot(snap)
    assert decision.source == "hold"
    assert decision.reason == Reason.NO_OPPORTUNITY
    assert decision.diagnostics.get("reference_fallback") is False


def test_empty_solver_pool_uses_verified_initial_solution_to_start_hp() -> None:
    """A verified initial solution can still start the HP when the SDK pool is empty."""
    snap = build_snapshot(
        nodes=[NodeState("n0", "A100", 8)],
        jobs=[
            JobState("s_run", "A100", "Spot", 1, 4, status="RUNNING",
                     placement={"n0": 1}, unsaved_progress=10),
            JobState("hp0", "A100", "HP", 1, 8, status="WAITING"),
        ],
        now=10,
    )
    disabled_cfg = SchedulerConfig(guardrails=GuardrailConfig.disabled())

    class EmptyPoolBackend:
        """Returns an empty-pool marker alongside the initial witness bits."""

        def solve(self, model, context):
            return SolverResult(
                status="empty", backend="kaiwu_sa", samples=(model.reference_bits,),
                elapsed_ms=0.1, seed=context.seed,
                diagnostics={"sdk_empty_pool": True, "sdk_calls": 1},
            )

    scheduler = GPUScheduler(solver=EmptyPoolBackend(), config=disabled_cfg)
    decision = scheduler.schedule_snapshot(snap)

    assert scheduler.validate(snap, decision).is_valid()
    assert decision.diagnostics["warm_witness_strategy"] == "hp_preemption"
    assert decision.action.evictions == ("s_run",)
    assert [p.task_id for p in decision.action.starts] == ["hp0"]
    assert decision.diagnostics["solver_diagnostics"]["empty_pool_recovery"] == "verified_witness"


@pytest.mark.kaiwu_license
def test_kaiwu_sa_starts_whole_hp_with_default_guards() -> None:
    """Real Kaiwu SDK SA solves a default guarded scheduling round cleanly."""
    pytest.importorskip("kaiwu")
    sched = GPUScheduler(solver="kaiwu_sa")
    snap = build_snapshot(
        nodes=[NodeState(f"A100-n{i:02d}", "A100", 8) for i in range(4)],
        jobs=[
            JobState("s0", "A100", "Spot", 1, 4, status="RUNNING",
                     placement={"A100-n00": 1}, unsaved_progress=10),
            JobState("hp0", "A100", "HP", 1, 8, status="WAITING"),
        ],
        now=100,
    )
    decision = sched.schedule_snapshot(snap, seed=7)
    report = sched.validate(snap, decision)
    assert report.is_valid()
    assert report.hp_service_ok
    assert decision.source == "qubo"
    assert not decision.diagnostics["reference_fallback"]
    assert [p.task_id for p in decision.action.starts] == ["hp0"]
    assert decision.action.evictions == ()


@pytest.mark.kaiwu_license
def test_kaiwu_sa_starts_hp_and_spot_together_without_guards() -> None:
    """Real Kaiwu SDK SA solves a two-job round with guardrails disabled."""
    pytest.importorskip("kaiwu")
    scheduler = GPUScheduler(
        solver="kaiwu_sa",
        config=SchedulerConfig(guardrails=GuardrailConfig.disabled()),
    )
    snapshot = build_snapshot(
        nodes=[NodeState("n0", "A100", 8)],
        jobs=[
            JobState("s0", "A100", "Spot", worker_num=1, gpu_per_worker=4),
            JobState("hp0", "A100", "HP", worker_num=1, gpu_per_worker=4),
        ],
        now=0,
    )
    decision = scheduler.schedule_snapshot(snapshot, seed=7)
    report = scheduler.validate(snapshot, decision)
    assert report.is_valid()
    assert decision.source == "qubo"
    assert decision.diagnostics["objective_kind"] == "hp_joint"
    assert not decision.diagnostics["reference_fallback"]
    assert decision.diagnostics["solver_diagnostics"]["restarts_completed"] >= 1
    assert report.hp_service_ok
    assert {p.task_id for p in decision.action.starts} == {"hp0", "s0"}
    assert decision.action.evictions == ()


def test_config_mode_is_used_unless_explicitly_overridden() -> None:
    configured = GPUScheduler(config=SchedulerConfig(mode="kaiwu_cim"))
    assert configured.config.mode == "kaiwu_cim"
    assert GPUScheduler("cim", SchedulerConfig(mode="kaiwu_sa")).config.mode == "kaiwu_cim"


@pytest.mark.parametrize("fixed", [False, True])
def test_stale_context_cannot_trigger_hp_completion(fixed: bool) -> None:
    config = SchedulerConfig(
        solver=SolverConfig(offline_fixed_work=fixed),
        guardrails=GuardrailConfig(relax_fragment_limit_on_move=fixed),
    )
    scheduler = GPUScheduler(config=config)
    snapshot = build_snapshot(
        [NodeState("n", "A", 8)], [JobState("hp", "A", "HP", 1, 4)], now=1, revision=1
    )
    before = scheduler.export_state()
    context = RoundContext(SnapshotKey(1, 0), 7, Budget(None), solve_only_timing=True)
    result = scheduler.engine.schedule(snapshot, context)
    assert result.reason == Reason.SNAPSHOT_MISMATCH
    assert not result.action.starts and not result.action.evictions
    assert scheduler.export_state() == before


@pytest.mark.parametrize("tps", [1, 10])
def test_inclusive_eviction_windows_expire_one_tick_after_cutoff(tps: int) -> None:
    scheduler = GPUScheduler(config=SchedulerConfig(ticks_per_second=tps))
    nodes = [NodeState("n", "A", 8)]
    job = JobState("s", "A", "Spot", 1, 4, status="RUNNING", placement={"n": 1})
    scheduler.next_policy_boundary(build_snapshot(nodes, [job]))
    waiting = JobState("s", "A", "Spot", 1, 4, eviction_count=1, exec_segments=1, eligible_at=10)
    scheduler.next_policy_boundary(build_snapshot(nodes, [waiting], now=10))
    for seconds in (60, 300):
        now = 10 + seconds * tps
        snapshot = build_snapshot(nodes, [waiting], now=now)
        assert scheduler.next_policy_boundary(snapshot) == now + 1
