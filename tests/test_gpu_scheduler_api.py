"""GPU pool capacity, rollback cost, and action validation."""

from __future__ import annotations

from decimal import Decimal

import pytest

from kaiwu.torch_plugin.gpu_scheduler import (
    GPUScheduler,
    GuardrailConfig,
    JobState,
    SchedulerConfig,
    NodeState,
    Pattern,
    SLOValidator,
    ScheduleAction,
    SolverResult,
    build_snapshot,
    resolve_unsaved_progress,
)


@pytest.fixture
def witness_solver():
    """Return the verified initial solution without sampling or an SDK license."""

    class WitnessSolver:
        def solve(self, model, context):
            return SolverResult("ok", "witness", (model.reference_bits,), 0.0, context.seed, {})

    return WitnessSolver()


def test_validator_rejects_hp_eviction_oversubscription_and_partial_gang() -> None:
    """SLOValidator rejects HP eviction, node oversubscription, and partial gangs."""
    snapshot = build_snapshot(
        nodes=[NodeState("n0", "A100", 8)],
        jobs=[
            JobState(
                "hp_run", "A100", "HP", worker_num=1, gpu_per_worker=4,
                status="RUNNING", placement={"n0": 1},
            ),
            JobState("spot_wait", "A100", "Spot", worker_num=2, gpu_per_worker=4),
        ],
        now=5,
        revision=2,
    )
    validator = SLOValidator()

    evict_hp = ScheduleAction(5, 2, 6, (), ("hp_run",))
    report_evict = validator.validate(snapshot, evict_hp)
    assert not report_evict.is_valid()
    assert "INVALID_EVICTION:hp_run" in report_evict.reasons

    oversub = ScheduleAction(5, 2, 6, (Pattern("spot_wait", 0, (("n0", 2),)),), ())
    report_over = validator.validate(snapshot, oversub)
    assert not report_over.is_valid()
    assert "CAPACITY:n0" in report_over.reasons

    broken_gang = ScheduleAction(5, 2, 6, (Pattern("spot_wait", 0, (("n0", 1),)),), ())
    report_gang = validator.validate(snapshot, broken_gang)
    assert not report_gang.is_valid()
    assert "GANG_SIZE:spot_wait" in report_gang.reasons


def test_whole_worker_size_depends_on_gpu_model_and_snapshot() -> None:
    """A four-GPU worker fills a four-GPU pool but only part of a sixteen-GPU pool."""
    nodes = [NodeState("small", "A", 4), NodeState("big", "A", 16), NodeState("b", "B", 4)]
    jobs = [
        JobState("busy", "A", "Spot", 1, 16, status="RUNNING", placement={"big": 1}),
        JobState("a", "A", "HP", 1, 4),
        JobState("b", "B", "HP", 1, 4),
    ]
    snap = build_snapshot(nodes, jobs)
    assert snap.is_partial_worker(snap.jobs["a"])
    assert snap.is_whole_worker(snap.jobs["b"])
    assert not snap.is_full_size("small")
    assert snap.is_full_size("big") and not snap.is_full_size("big", Decimal(4))
    changed = build_snapshot(nodes[:1], jobs[1:2], revision=1)
    assert changed.is_whole_worker(changed.jobs["a"])


def test_spot_rollback_counts_only_work_since_the_last_checkpoint() -> None:
    assert resolve_unsaved_progress(segment_runtime=3599) == 3599
    assert resolve_unsaved_progress(segment_runtime=3600) == 0
    assert resolve_unsaved_progress(segment_runtime=7205) == 5
    assert resolve_unsaved_progress(unsaved_progress=0, segment_runtime=7205) == 0


def test_replay_settings_round_trip_and_reject_changed_algorithm_constants() -> None:
    """Archived defaults remain readable, but a different policy must not silently run."""
    config = SchedulerConfig()
    data = config.to_dict()
    assert SchedulerConfig.from_dict(data) == config
    for group, key in (("catalog", "top_k"), ("budgets", "prepare_ms"),
                       ("objective", "hp_wait_delta"), ("solver", "restarts"),
                       ("guardrails", "small_spot_max_empty_ratio")):
        changed = config.to_dict()
        changed[group][key] = 0
        with pytest.raises(ValueError, match=f"{group}.{key} is fixed"):
            SchedulerConfig.from_dict(changed)


@pytest.mark.parametrize("group,key,value", [
    ("catalog", "max_waiting_spot", 100000), ("solver", "cim_precision_step", 4),
])
def test_archived_defaults_load_without_reexporting_retired_fields(group, key, value):
    archived = {group: {key: value}}
    cfg = SchedulerConfig.from_dict(archived)
    assert cfg == SchedulerConfig()
    assert key not in cfg.to_dict()[group]
    assert archived[group][key] == value
    with pytest.raises(ValueError, match=f"{group}.{key} is retired"):
        SchedulerConfig.from_dict({group: {key: value + 1}})


@pytest.mark.parametrize("cards", [4, 8, 16])
def test_zero_reserves_allow_a_whole_spot_on_one_node(witness_solver, cards: int) -> None:
    """Small pools can admit a whole worker without disabling stateful protection."""
    guards = GuardrailConfig(
        clean_node_reserve=0, headroom_base_gpus=0, whole_spot_min_no_hp_nodes=0
    )
    scheduler = GPUScheduler(witness_solver, SchedulerConfig(guardrails=guards))
    decision = scheduler.schedule(
        [NodeState("node", "pool", cards)], [JobState("s", "pool", "Spot", 1, cards)]
    )
    assert [pattern.task_id for pattern in decision.action.starts] == ["s"]
