"""Repair and refinement of selected scheduling actions."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kaiwu.torch_plugin.gpu_scheduler import (
    Decision,
    GPUScheduler,
    GuardrailConfig,
    JobState,
    NodeState,
    Pattern,
    Reason,
    SLOValidator,
    ScheduleAction,
    SchedulerConfig,
    SolverResult,
    build_snapshot,
)
from kaiwu.torch_plugin.gpu_scheduler.postprocess import (
    complete_hp_decision,
    minimize_whole_spot_redo,
)
from kaiwu.torch_plugin.gpu_scheduler.util.objective import ActionObjective
from kaiwu.torch_plugin.gpu_scheduler.util.packing import can_pack_pool
from kaiwu.torch_plugin.gpu_scheduler.util.reference import LightweightReferencePolicy, repair_hp
from kaiwu.torch_plugin.gpu_scheduler.util.types import Budget, RoundContext
from kaiwu.torch_plugin.gpu_scheduler.util.validation import retain_unneeded_evictions


@pytest.fixture
def witness_solver():
    """Return the verified initial solution without sampling or an SDK license."""

    class WitnessSolver:
        def solve(self, model, context):
            return SolverResult("ok", "witness", (model.reference_bits,), 0.0, context.seed, {})

    return WitnessSolver()


def _fragment_snapshot(**waiting):
    nodes = [NodeState(f"A100-n{i:02d}", "A100", 8) for i in range(10)]
    jobs = [
        JobState("h_part", "A100", "HP", 1, 4, status="RUNNING", placement={"A100-n00": 1}),
        JobState("s_frag", "A100", "Spot", 1, 4, status="RUNNING",
                 placement={"A100-n01": 1}, unsaved_progress=100),
        *[
            JobState(f"h_full_{i}", "A100", "HP", 1, 8, status="RUNNING",
                     placement={f"A100-n{i:02d}": 1})
            for i in range(2, 10)
        ],
        JobState("s_wait", "A100", "Spot", 1, 1, status="WAITING", submit_at=0, **waiting),
    ]
    return build_snapshot(nodes, jobs, now=1900, revision=1)


def test_restore_spot_when_eviction_is_unnecessary() -> None:
    """Keep a running Spot when the new HP fits on a different node."""
    cleanup_snap = build_snapshot(
        nodes=[NodeState("n0", "A100", 8), NodeState("n1", "A100", 8)],
        jobs=[
            JobState("spot_idle", "A100", "Spot", 1, 4, status="RUNNING",
                     placement={"n1": 1}, unsaved_progress=50),
            JobState("hp1", "A100", "HP", 1, 4),
        ],
        now=10,
        revision=1,
    )
    action = ScheduleAction(10, 1, 11, (Pattern("hp1", 0, (("n0", 1),)),), ("spot_idle",))
    objective = ActionObjective()
    validator = SLOValidator()
    raw_score = objective.score(cleanup_snap, action)
    ctx = RoundContext(cleanup_snap.key, seed=7, budget=Budget.for_ms(200))

    cleaned = retain_unneeded_evictions(
        cleanup_snap, action, {"spot_idle"}, objective, validator, ctx, raw_score
    )
    assert cleaned.status == "cleaned"
    assert cleaned.restored == ("spot_idle",)
    assert cleaned.action.evictions == ()
    assert cleaned.score < raw_score


def test_repacking_starts_two_four_gpu_hp_jobs_instead_of_one_eight_gpu_job() -> None:
    """Repacking can admit two HP jobs instead of one."""
    validator = SLOValidator()
    snap_repack = build_snapshot(
        nodes=[NodeState("n0", "A100", 8)],
        jobs=[
            JobState("hp8", "A100", "HP", 1, 8, submit_at=10),
            JobState("hp4_a", "A100", "HP", 1, 4, submit_at=11),
            JobState("hp4_b", "A100", "HP", 1, 4, submit_at=12),
        ],
        now=20, revision=1,
    )
    dec = Decision(
        snap_repack.key,
        ScheduleAction(20, 1, 21, (Pattern("hp8", 0, (("n0", 1),)),), ()),
        "qubo", Reason.OK, ("hp4_a", "hp4_b"),
    )
    upgraded, stats = complete_hp_decision(snap_repack, dec, validator)
    assert {p.task_id for p in upgraded.action.starts} == {"hp4_a", "hp4_b"}
    assert stats["repack_rounds"] == 1
    assert validator.validate(snap_repack, upgraded.action).is_valid()


def test_fractional_workers_need_a_joint_placement() -> None:
    """Total capacity and individual slot bounds alone cannot certify a mixed gang."""
    snap = build_snapshot(
        [NodeState("n0", "A", "0.6"), NodeState("n1", "A", "0.6")],
        [JobState("a", "A", "HP", 2, "0.4"), JobState("b", "A", "HP", 1, "0.3")],
        now=10, revision=1,
    )
    caps = [node.free_capacity for node in snap.nodes.values()]
    assert not can_pack_pool(caps, snap.jobs.values())
    # Moving 0.2 GPU between nodes makes room for both 0.4 workers on one node.
    shift = snap.jobs["a"].spec.gpu_per_worker / 2
    assert can_pack_pool([caps[0] - shift, caps[1] + shift], snap.jobs.values())


def test_reference_repair_keeps_the_costlier_spot_when_hp_needs_four_gpus() -> None:
    """A full node can admit HP by evicting just the lower-cost running Spot."""
    snap = build_snapshot(
        [NodeState("n", "A", 8)],
        [
            JobState("cheap", "A", "Spot", 1, 4, status="RUNNING",
                     placement={"n": 1}, unsaved_progress=1),
            JobState("costly", "A", "Spot", 1, 4, status="RUNNING",
                     placement={"n": 1}, unsaved_progress=1000),
            JobState("hp", "A", "HP", 1, 4),
        ],
        now=10, revision=1,
    )
    validator = SLOValidator()
    action, status = repair_hp(
        snap, ScheduleAction(10, 1, 11, (), ()), validator, objective=ActionObjective()
    )
    assert status == "found" and action.evictions == ("cheap",)
    assert action.starts[0].task_id == "hp"
    assert validator.validate(snap, action).is_valid()


def test_reference_repair_obeys_state_limit_and_restores_failed_placements() -> None:
    """The first split blocks the second gang. Repair must undo it or retain the input."""
    snap = build_snapshot(
        [NodeState("n0", "A", 6), NodeState("n1", "A", 8)],
        [JobState("a", "A", "HP", 2, 4), JobState("b", "A", "HP", 2, 3)],
        now=10, revision=1,
    )
    original = ScheduleAction(10, 1, 11, (), ())
    validator = SLOValidator()
    objective = ActionObjective()
    trial, status = repair_hp(snap, original, validator, objective=objective, max_states=5)
    assert status == "budget_exhausted" and trial is original
    action, status = repair_hp(snap, original, validator, objective=objective)
    assert status == "found"
    assert action.starts == (Pattern("a", 0, (("n1", 2),)), Pattern("b", 0, (("n0", 2),)))
    assert validator.validate(snap, action).is_valid()


def test_reference_restores_unneeded_gang_and_releases_every_node_of_victim() -> None:
    """The first release cannot help the HP and must be undone before Spot filling."""
    snap = build_snapshot(
        [NodeState(n, "A", 8) for n in ("a", "b", "c")],
        [
            JobState("fixed", "A", "HP", 1, 4, status="RUNNING", placement={"a": 1}),
            JobState("cheap", "A", "Spot", 1, 4, status="RUNNING", placement={"a": 1}),
            JobState("gang", "A", "Spot", 2, 4, status="RUNNING",
                     placement={"b": 1, "c": 1}, unsaved_progress=10),
            JobState("hp", "A", "HP", 1, 8),
            JobState("spot", "A", "Spot", 2, 4),
        ],
        now=10, revision=1,
    )
    policy = LightweightReferencePolicy(ActionObjective())
    action, _ = policy.propose(snap, RoundContext(snap.key, 7, Budget(None)))
    assert action.evictions == ("gang",)
    assert action.starts == (Pattern("hp", 0, (("b", 1),)), Pattern("spot", 0, (("c", 2),)))
    assert SLOValidator().validate(snap, action).is_valid()


def test_reference_timeout_keeps_earlier_hp_and_discards_speculative_eviction() -> None:
    """Interrupt restoration after the deadline-priority HP has been placed."""
    snap = build_snapshot(
        [NodeState("n", "A", 8)],
        [
            JobState("s", "A", "Spot", 1, 4, status="RUNNING", placement={"n": 1}),
            JobState("a", "A", "HP", 1, 4),
            JobState("z", "A", "HP", 1, 4, hp_deadline_at=12),
        ],
        now=10, revision=1,
    )
    policy = LightweightReferencePolicy(ActionObjective())
    clock = iter(range(20))
    action, diagnostics = policy.propose(snap, RoundContext(snap.key, 7, Budget(9, clock.__next__)))
    assert diagnostics["reference_timeout"]
    assert action.starts == (Pattern("z", 0, (("n", 1),)),)
    assert action.evictions == ()


def test_swap_whole_node_victim_to_reduce_rollback() -> None:
    """Move the HP to the node with the cheaper Spot victim."""
    validator = SLOValidator()
    swap_snap = build_snapshot(
        [NodeState("n_hp", "A100", 8), NodeState("n_spot", "A100", 8)],
        [
            JobState("s_exp", "A100", "Spot", 1, 8, status="RUNNING",
                     placement={"n_hp": 1}, unsaved_progress=1000),
            JobState("s_cheap", "A100", "Spot", 1, 8, status="RUNNING",
                     placement={"n_spot": 1}, unsaved_progress=10),
            JobState("hp8", "A100", "HP", 1, 8, status="WAITING"),
        ],
        now=10, revision=1,
    )
    original = ScheduleAction(10, 1, 11, (Pattern("hp8", 0, (("n_hp", 1),)),), ("s_exp",))
    swapped, swaps = minimize_whole_spot_redo(swap_snap, original, validator)
    assert len(swaps) == 1
    assert swapped.evictions == ("s_cheap",)
    assert swapped.starts[0].pods == (("n_spot", 1),)
    assert validator.validate(swap_snap, swapped).is_valid()


def test_relaxed_small_spot_relocation_preserves_admission_and_cooldown(witness_solver) -> None:
    """Only a first-time Spot may move onto the HP node under the relaxed rule."""
    snap = _fragment_snapshot()
    strict_cfg = SchedulerConfig(guardrails=GuardrailConfig(clean_node_reserve=0))
    strict = GPUScheduler(solver=witness_solver, config=strict_cfg).schedule_snapshot(snap, seed=7)
    assert {p.task_id: p.pods for p in strict.action.starts}["s_wait"] == (("A100-n01", 1),)

    relaxed_guards = replace(strict_cfg.guardrails, relax_fragment_limit_on_move=True)
    relaxed_cfg = replace(strict_cfg, guardrails=relaxed_guards)
    relaxed_sched = GPUScheduler(solver=witness_solver, config=relaxed_cfg)
    relaxed = relaxed_sched.schedule_snapshot(snap, seed=7)
    assert relaxed_sched.validate(snap, relaxed).is_valid()
    assert relaxed.diagnostics["hp_anchored_relocation"]["relocated"] == 1
    assert relaxed.action == replace(
        strict.action,
        starts=(replace(strict.action.starts[0], pods=(("A100-n00", 1),)),),
    )

    # A previously evicted Spot can start but cannot use the relaxed placement.
    repeat_snap = _fragment_snapshot(
        eviction_count=1, exec_segments=1, wait_ticks=1800, eligible_at=100
    )
    repeat_dec = relaxed_sched.schedule_snapshot(repeat_snap)
    assert relaxed_sched.validate(repeat_snap, repeat_dec).is_valid()
    assert [p.pods for p in repeat_dec.action.starts] == [(("A100-n01", 1),)]

    # Before eligibility, even the original placement is forbidden.
    cooldown_snap = _fragment_snapshot(
        eviction_count=1, exec_segments=1, wait_ticks=1800, eligible_at=1899
    )
    cooldown_dec = relaxed_sched.schedule_snapshot(cooldown_snap)
    assert relaxed_sched.validate(cooldown_snap, cooldown_dec).is_valid()
    assert cooldown_dec.action.starts == ()


def test_append_preserves_spot_priority_across_multiple_hp_starts() -> None:
    """Sorting an accepted action must not reorder Spot requests for the next trial."""
    snap = build_snapshot(
        [NodeState("n", "A", 8)],
        [JobState(tid, "A", "HP", 1, 3) for tid in ("h1", "h2")]
        + [JobState(tid, "A", "Spot", 1, 2) for tid in ("z", "a")],
        now=10, revision=1,
    )
    spots = tuple(Pattern(tid, 0, (("n", 1),)) for tid in ("z", "a"))
    decision = Decision(snap.key, ScheduleAction(10, 1, 11, spots, ()), "qubo", Reason.OK, ())
    result, stats = complete_hp_decision(snap, decision, SLOValidator())
    assert stats["append_hps"] == 2
    assert [p.task_id for p in result.action.starts] == ["h1", "h2", "z"]


def test_repack_retries_without_spot_starts_if_validation_rejects_combination() -> None:
    """Only the HP-only retry can be accepted after the first validation fails."""
    snap = build_snapshot(
        [NodeState("n", "A", 8), NodeState("m", "B", 4)],
        [
            JobState("large", "A", "HP", 1, 8),
            JobState("h1", "A", "HP", 1, 4),
            JobState("h2", "A", "HP", 1, 4),
            JobState("spot", "B", "Spot", 1, 1),
        ],
        now=10, revision=1,
    )
    starts = (Pattern("large", 0, (("n", 1),)), Pattern("spot", 0, (("m", 1),)))
    decision = Decision(snap.key, ScheduleAction(10, 1, 11, starts, ()), "qubo", Reason.OK, ())
    attempts = []

    class RejectMixed(SLOValidator):
        def validate(self, snapshot, action):
            ids = tuple(p.task_id for p in action.starts)
            attempts.append(ids)
            report = super().validate(snapshot, action)
            return replace(report, physical_ok=False) if "spot" in ids else report

    result, stats = complete_hp_decision(snap, decision, RejectMixed())
    assert attempts == [("h1", "h2", "spot"), ("h1", "h2")]
    assert result.hp_missing == ("large",)
    assert stats["repack_hps"] == 1 and not stats["validation_failures"]
