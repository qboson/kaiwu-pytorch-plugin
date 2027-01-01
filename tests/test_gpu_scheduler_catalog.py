"""Candidate generation, pruning, and certificates for keeping the current placement."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from kaiwu.torch_plugin.gpu_scheduler import (
    CatalogConfig,
    GPUScheduler,
    JobState,
    NodeState,
    Pattern,
    Reason,
    SchedulerConfig,
    build_snapshot,
)
from kaiwu.torch_plugin.gpu_scheduler.modeling import LocalProblem
from kaiwu.torch_plugin.gpu_scheduler.preprocess import LocalPreprocessor, online_variable_count
from kaiwu.torch_plugin.gpu_scheduler.util.objective import (
    ActionObjective,
    check_encoded_hp_priority,
)
from kaiwu.torch_plugin.gpu_scheduler.util.patterns import base_patterns
from kaiwu.torch_plugin.gpu_scheduler.util.pruning import (
    assess_hold,
    catalog_net_gain_pruned,
    reduce_catalog,
    trim_with_checkpoints,
)
from kaiwu.torch_plugin.gpu_scheduler.util.types import (
    Budget,
    EmptyCandidateCatalogError,
    FrozenMap,
    RoundContext,
)


@pytest.mark.parametrize("tiers", [None, {"n0": 1, "n1": 0, "n2": 2}])
def test_exact_fit_has_only_one_placement_without_sampling(monkeypatch, tiers) -> None:
    """Seven workers must use all seven slots, even if nodes have different ranks."""
    def unexpected_sampling(*args):
        pytest.fail("An exact fit has no alternate placement")

    monkeypatch.setattr("numpy.random.default_rng", unexpected_sampling)
    caps = {"n0": Decimal(2), "n1": Decimal(4), "n2": Decimal(8)}
    snap = build_snapshot([NodeState(n, "A", c) for n, c in caps.items()],
                          [JobState("job", "A", "Spot", 7, 2)])
    patterns = base_patterns(
        snap.jobs["job"], caps, 10, 7, check=Budget(None).checkpoint, node_tiers=tiers
    )
    assert patterns == [Pattern("job", 0, (("n0", 1), ("n1", 2), ("n2", 4)))]


def test_hp_placement_includes_linked_spot_gangs_but_keeps_hp_load_fixed() -> None:
    """Only x fits the HP. Two running gangs connect it to y and then z."""
    snap = build_snapshot(
        [NodeState("x", "A", 8), NodeState("y", "A", 4), NodeState("z", "A", 4)],
        [
            JobState("hp", "A", "HP", 1, 8),
            JobState("xy", "A", "Spot", 2, 2, status="RUNNING", placement={"x": 1, "y": 1}),
            JobState("yz", "A", "Spot", 2, 2, status="RUNNING", placement={"y": 1, "z": 1}),
            JobState("fixed", "A", "HP", 1, 1, status="RUNNING", placement={"z": 1}),
        ],
    )
    prep = LocalPreprocessor(SchedulerConfig().catalog, objective=ActionObjective())
    problem = prep.prepare(snap, RoundContext(snap.key, 7, Budget(None)), expires_at=1)
    assert problem.running_spot == ("xy", "yz")
    assert dict(problem.remaining_capacity) == {"x": 8, "y": 4, "z": 3}
    assert [problem.patterns[i].task_id for i in problem.reference_pattern_indices] == ["xy", "yz"]


def test_timed_pruning_keeps_reference_and_drops_later_equal_gain_witness_first() -> None:
    """Remove alternatives before ordinary starts, then break equal protected gains by order."""
    keys = [("a", 0), ("a", 1), ("b", 0), ("c", 0), ("running", 0)]
    problem = LocalProblem(
        patterns=[Pattern(tid, index, ((f"n{index}", 1),)) for tid, index in keys],
        remaining_capacity={"n0": Decimal(8), "n1": Decimal(8)},
        gpu_unit=Decimal(1),
        reference_pattern_indices=[4],
        snapshot=build_snapshot(
            [NodeState("n0", "A", 8), NodeState("n1", "A", 8)],
            [JobState("running", "A", "Spot", 1, 1, status="RUNNING", placement={"n0": 1}),
             *[JobState(t, "A", "Spot", 1, 1) for t in ("a", "b", "c")]],
        ),
        running_spot=("running",),
        waiting_spot=("a", "b", "c"),
        pod_sizes={tid: Decimal(1) for tid, _ in keys},
        pools={tid: "A" for tid, _ in keys},
        expires_at=1,
        protected_spot_patterns={("a", 0): 2.0, ("b", 0): 2.0},
    )
    steps = []

    def measure(current):
        assert current.patterns[current.reference_pattern_indices[0]].task_id == "running"
        steps.append([(p.task_id, p.pattern_id) for p in current.patterns])
        return len(current.patterns)

    trim_with_checkpoints(problem, 2, Budget(None).checkpoint, measure)
    assert steps == [keys, [keys[0], *keys[2:]], [keys[0], keys[2], keys[4]], [keys[0], keys[4]]]


def test_timed_trim_tracks_references_across_out_of_order_removals() -> None:
    """Ordinary and protected removals can fall on either side of a running job."""
    ids = ("cheap", "r1", "ordinary", "r2", "valuable")
    problem = LocalProblem(
        patterns=[Pattern(tid, 0, (("n", 1),)) for tid in ids],
        remaining_capacity={"n": Decimal(8)}, gpu_unit=Decimal(1),
        reference_pattern_indices=[1, 3], running_spot=("r1", "r2"),
        snapshot=build_snapshot(
            [NodeState("n", "A", 8)],
            [JobState(t, "A", "Spot", 1, 1, status="RUNNING", placement={"n": 1})
             if t in ("r1", "r2") else JobState(t, "A", "Spot", 1, 1) for t in ids],
        ),
        waiting_spot=("cheap", "ordinary", "valuable"),
        pod_sizes={tid: Decimal(1) for tid in ids}, pools={tid: "A" for tid in ids},
        expires_at=1, protected_spot_patterns={("cheap", 0): 1.0, ("valuable", 0): 2.0},
    )
    positions = []

    def measure(current):
        refs = current.reference_pattern_indices
        assert [current.patterns[i].task_id for i in refs] == ["r1", "r2"]
        positions.append(tuple(refs))
        return len(current.patterns)

    trim_with_checkpoints(problem, 2, Budget(None).checkpoint, measure)
    assert positions == [(1, 3), (1, 2), (0, 1), (0, 1)]


@pytest.mark.parametrize("loss,pruned", [(5.0, False), (7.0, True)])
def test_net_gain_charges_one_eviction_for_a_two_node_gang(monkeypatch, loss, pruned) -> None:
    """A single eviction frees both nodes. Its cost competes with one gain of six."""
    snap = build_snapshot(
        [NodeState(n, "A", 8) for n in ("x", "y")],
        [JobState("run", "A", "Spot", 2, 8, status="RUNNING", placement={"x": 1, "y": 1}),
         JobState("wait", "A", "Spot", 2, 8)],
        now=10,
    )
    objective = ActionObjective()
    prepared = LocalPreprocessor(SchedulerConfig().catalog, objective=objective).prepare(
        snap, RoundContext(snap.key, seed=7, budget=Budget(None)), expires_at=11
    )
    monkeypatch.setattr(
        objective, "weights", lambda *args, **kwargs: {("run", 0): loss, ("wait", 0): 6.0}
    )
    assert catalog_net_gain_pruned(prepared, objective) is pruned


def test_spot_swap_with_no_net_gain_keeps_running_jobs() -> None:
    """Replacing two running Spots with one waiting Spot cannot improve the objective."""
    unprofitable = build_snapshot(
        nodes=[NodeState("n0", "A100", 8)],
        jobs=[
            JobState("s1", "A100", "Spot", 1, 4, status="RUNNING",
                     placement={"n0": 1}, unsaved_progress=100),
            JobState("s2", "A100", "Spot", 1, 4, status="RUNNING",
                     placement={"n0": 1}, unsaved_progress=100),
            JobState("s_wait", "A100", "Spot", 1, 8),
        ],
        now=100,
    )
    cert = assess_hold(unprofitable, ActionObjective())
    assert cert["certified"] is True
    assert cert["result"] in ("size", "dual")


def test_only_two_of_513_waiting_hp_jobs_fit_and_hp_priority_is_preserved() -> None:
    """Each of the two nodes has one free GPU. A weakened HP margin must fail validation."""
    nodes = [NodeState(n, "a", 8) for n in ("x", "y")]
    jobs = [JobState("busy", "a", "HP", 2, 7, status="RUNNING", placement={"x": 1, "y": 1})]
    jobs += [JobState(f"h{i:03}", "a", "HP", 1, 1) for i in range(513)]
    snap = build_snapshot(nodes, jobs)
    engine = GPUScheduler().engine
    ctx = RoundContext(snap.key, 7, Budget(None), True)
    with engine.admission.activate(snap):
        prepared = engine.preprocessor.prepare(snap, ctx, expires_at=1)
        assert len(prepared.joint_hp) == 513
        assert [p.task_id for p in prepared.patterns] == ["h000", "h001"]
        assert {p.pods for p in prepared.patterns} == {(("x", 1),), (("y", 1),)}
        encoded = engine.builder.build(prepared, ctx)
        assert encoded.solver_input.layout.total_vars == 2
        assert check_encoded_hp_priority(encoded)["ok"]
        bad = replace(encoded, objective_metadata=FrozenMap({
            **encoded.objective_metadata, "hp_spot_margin": 0.5,
        }))
        assert not check_encoded_hp_priority(bad)["ok"]


def test_pruning_keeps_running_spots_when_waiting_job_fits() -> None:
    """Retain the four running Spots when the waiting job fits in the remaining space."""
    def make_spot_problem(waiting_size: int) -> LocalProblem:
        spot_nodes = [NodeState("n", "a", 8)]
        running = [
            JobState(f"r{i}", "a", "Spot", 1, 1, status="RUNNING", placement={"n": 1})
            for i in range(4)
        ]
        waiting = JobState("w", "a", "Spot", 1, waiting_size)
        all_jobs = [*running, waiting]
        spot_snap = build_snapshot(spot_nodes, all_jobs)
        return LocalProblem(
            snapshot=spot_snap,
            patterns=[Pattern(j.job_id, 0, (("n", 1),)) for j in all_jobs],
            remaining_capacity={"n": Decimal(8)},
            gpu_unit=Decimal(1),
            reference_pattern_indices=list(range(4)),
            running_spot=tuple(j.job_id for j in running),
            waiting_spot=("w",),
            pod_sizes={tid: job.spec.gpu_per_worker for tid, job in spot_snap.jobs.items()},
            pools={j.job_id: "a" for j in all_jobs},
            expires_at=1,
        )

    for limit in (3, 4):
        problem = make_spot_problem(1)
        reduced = reduce_catalog(problem, limit, online_variable_count, ActionObjective())
        assert reduced.remaining_capacity == {"n": 4}
        assert reduced.running_spot == ()
        assert reduced.reference_pattern_indices == []
        assert [p.task_id for p in reduced.patterns] == ["w"]
        assert reduced.retention_certificate["fixed_running"] == 4

    # An eight-GPU job cannot fit after the four running jobs are fixed in place.
    with pytest.raises(EmptyCandidateCatalogError):
        reduce_catalog(make_spot_problem(8), 3, online_variable_count, ActionObjective())


def test_net_gain_bound_prunes_costly_spot_replacement() -> None:
    """A costly eviction outweighs the benefit of admitting the waiting Spot."""
    cfg = SchedulerConfig()
    obj = ActionObjective(cfg.objective)
    prep = LocalPreprocessor(cfg.catalog, objective=obj)
    unprof_snap = build_snapshot(
        nodes=[NodeState("n0", "A100", 8)],
        jobs=[
            JobState("s_run", "A100", "Spot", 1, 8, status="RUNNING",
                     placement={"n0": 1}, unsaved_progress=500),
            JobState("s_wait", "A100", "Spot", 1, 8, status="WAITING"),
        ],
        now=10,
    )
    unprof_prepared = prep.prepare(
        unprof_snap, RoundContext(unprof_snap.key, seed=7, budget=Budget(None)),
        expires_at=11,
    )
    assert catalog_net_gain_pruned(unprof_prepared, obj) is True


def test_hp_bit_lower_bound_counts_individual_gangs_in_the_selected_pool() -> None:
    """Reuse slot counts for equal sizes but check each gang width independently."""
    snap = build_snapshot(
        [NodeState("n", "A", 4), NodeState("m", "B", 16)],
        [JobState(f"h{i}", "A", "HP", width, "0.5") for i, width in enumerate((1, 7, 8, 9))]
        + [JobState("other", "B", "HP", 1, 8)],
    )
    pre = LocalPreprocessor(CatalogConfig(max_binary_variables=2), objective=ActionObjective())
    ctx = RoundContext(snap.key, 7, Budget(1_000_000, lambda: 0))
    result = pre.prepare(snap, ctx, expires_at=1)
    assert result.reason == Reason.LOCAL_BUDGET_EXCEEDED
    assert result.detail == "HP_TASK_BIT_LOWER_BOUND: 3 > 2"
