"""Spot admission, HP protection, and policy timing."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from kaiwu.torch_plugin.gpu_scheduler import (
    JobState,
    NodeState,
    build_snapshot,
)
from kaiwu.torch_plugin.gpu_scheduler.util.admission import AdmissionPolicy
from kaiwu.torch_plugin.gpu_scheduler.util.guards import SmallSpotAdmissionGuard, StormGuard


def _make_nodes(count: int) -> list[NodeState]:
    return [NodeState(f"A100-n{i:02d}", "A100", 8) for i in range(count)]


def _reserve_snapshot(*, hp: bool = False):
    nodes = [NodeState(f"n{i:02}", "A100", 8) for i in range(20)]
    jobs = [
        JobState(f"s{i}", "A100", "Spot", 1, 8, wait_ticks=3600)
        for i in range(2)
    ]
    if hp:
        jobs.append(JobState("hp", "A100", "HP", 1, 8))
    return build_snapshot(nodes, jobs, now=3600)


def test_only_long_waiting_spots_can_use_released_reserve_without_pending_hp() -> None:
    """Only eligible Spots use released nodes, and waiting HP stops the release."""
    policy = AdmissionPolicy()
    snapshot = _reserve_snapshot()
    with policy.activate(snapshot):
        assert len(policy.strict_protected) == 16
        assert len(policy.relax_ids) == 2
        assert len(policy.protected) == 14
        ordinary = replace(
            snapshot.jobs["s0"], wait_ticks=3599,
            spec=replace(snapshot.jobs["s0"].spec, job_id="new"),
        )
        full_caps = {n: v.spec.capacity for n, v in snapshot.nodes.items()}
        assert sum(v > 0 for v in policy.capacities(ordinary, full_caps).values()) == 4
        assert sum(v > 0 for v in policy.capacities(snapshot.jobs["s0"], full_caps).values()) == 6
    hp_snap = _reserve_snapshot(hp=True)
    with policy.activate(hp_snap):
        assert not policy.relax_ids
        assert policy.planned["hp"]


def test_large_spot_excludes_reserved_and_hp_nodes() -> None:
    """Both capacity queries and routing exclude reserved and HP nodes."""
    nodes = _make_nodes(24)
    jobs = [
        JobState("h0", "A100", "HP", 1, 4, status="RUNNING", placement={"A100-n00": 1}),
        JobState("h1", "A100", "HP", 1, 4, status="RUNNING", placement={"A100-n01": 1}),
        JobState("s_big", "A100", "Spot", worker_num=8, gpu_per_worker=4, status="WAITING"),
    ]
    snap = build_snapshot(nodes, jobs, now=100)
    policy = AdmissionPolicy()
    with policy.activate(snap):
        assert len(policy.strict_protected) == 16
        spot_job = snap.jobs["s_big"]
        assert policy.large_spot_forbids_hp_nodes(snap, spot_job)
        free = {nid: node.free_capacity for nid, node in snap.nodes.items()}
        allowed = policy.spot_free_capacities(snap, spot_job, free)
        routed, _ = policy.route(spot_job, free, {n: 0 for n in free})
        for nid in policy.strict_protected | {"A100-n00", "A100-n01"}:
            assert allowed[nid] == Decimal("0")
            assert routed[nid] == Decimal("0")


def test_waiting_hp_protects_newly_freed_nodes_from_large_spots() -> None:
    """A sudden release of whole nodes leaves only HP fragments available for routing."""
    wait_nodes = _make_nodes(26)
    partial_hp = [
        JobState(f"h{i}", "A100", "HP", 1, 4, status="RUNNING",
                 placement={f"A100-n{i:02d}": 1})
        for i in range(4)
    ]
    full_hp = [
        JobState(f"w{i}", "A100", "HP", 1, 8, status="RUNNING",
                 placement={f"A100-n{i:02d}": 1})
        for i in range(4, 22)
    ]
    post_jobs = [
        *partial_hp,
        JobState("h_big", "A100", "HP", worker_num=24, gpu_per_worker=8, status="WAITING"),
        JobState("s_big", "A100", "Spot", worker_num=8, gpu_per_worker=4, status="WAITING"),
    ]
    guard_policy = AdmissionPolicy()
    before = build_snapshot(wait_nodes, [*partial_hp, *full_hp], now=100)
    guard_policy.observe(before)
    snap_post = build_snapshot(wait_nodes, post_jobs, now=101)
    with guard_policy.activate(snap_post):
        spot_job = snap_post.jobs["s_big"]
        assert guard_policy.waiting_hp_guard is not None
        assert guard_policy.waiting_hp_guard.spot_blocked_on_no_hp(snap_post, spot_job)
        free = {nid: node.free_capacity for nid, node in snap_post.nodes.items()}
        hp_nodes = {f"A100-n{i:02d}" for i in range(4)}
        caps = guard_policy.capacities(spot_job, free)
        routed, _ = guard_policy.route(
            spot_job, free, {nid: (0 if nid in hp_nodes else 2) for nid in free}
        )
        assert all(caps[nid] == Decimal("4") and routed[nid] == Decimal("4") for nid in hp_nodes)
        assert all(
            caps[nid] == Decimal("0") and routed[nid] == Decimal("0")
            for nid in set(free) - hp_nodes
        )
        assert all(
            val == Decimal("0")
            for val in guard_policy.spot_free_capacities(snap_post, spot_job, free).values()
        )
        # The hold probe uses both restrictions without incrementing admission counters.
        before_probe = guard_policy.export_state()
        assert guard_policy.eviction_nodes(snap_post, spot_job, free) == set()
        assert guard_policy.export_state() == before_probe


def test_waiting_hp_release_ends_when_a_tracked_job_leaves_after_resume() -> None:
    """A shortfall expires first. The release hold lasts only while both jobs wait."""
    nodes = _make_nodes(24)
    running = JobState("busy", "A100", "HP", 20, 8, status="RUNNING",
                       placement={n.node_id: 1 for n in nodes[:20]})
    waiting = [JobState("wide", "A100", "HP", 25, 8), JobState("fit", "A100", "HP", 12, 8)]
    policy = AdmissionPolicy(ticks_per_second=2)
    policy.observe(build_snapshot(nodes, [running], now=99))
    after = build_snapshot(nodes, waiting, now=100)
    assert policy.earliest_policy_expiry(after, guards_only=True) == 220

    resumed = AdmissionPolicy(ticks_per_second=2)
    resumed.import_state(policy.export_state())
    short_end = build_snapshot(nodes, waiting, now=220)
    assert resumed.earliest_policy_expiry(short_end, guards_only=True) == 280
    departed = build_snapshot(nodes, waiting[:1], now=221)
    assert resumed.earliest_policy_expiry(departed, guards_only=True) is None


def test_spot_wakeup_uses_the_first_deadline_without_counting_admissions() -> None:
    """A large job reaches its wait cap before congestion lifts for a small Spot."""
    nodes = _make_nodes(3)
    busy = JobState("busy", "A100", "HP", 3, 8, status="RUNNING",
                    placement={n.node_id: 1 for n in nodes})
    small = JobState("small", "A100", "Spot", 1, 1, submit_at=100)
    large = JobState("large", "A100", "Spot", 2, 8)
    policy = AdmissionPolicy(ticks_per_second=2)
    policy.observe(build_snapshot(nodes, [busy, large], now=99))
    retry = replace(large, eviction_count=2, eligible_at=100, wait_ticks=28799 * 2)
    current = build_snapshot(nodes, [busy, small, retry], now=100)
    assert policy.earliest_policy_expiry(current, guards_only=True) == 102
    later = build_snapshot(nodes, [busy, small, replace(retry, wait_ticks=28800 * 2)], now=102)
    assert policy.earliest_policy_expiry(later, guards_only=True) == 3700
    assert policy.earliest_policy_expiry(later) == 221
    assert policy.small_spot_guard.stats["congestion_deferred_checks"] == 0
    assert policy.storm_guard.stats["large_shock_deferred_checks"] == 0


def test_pool_usage_is_local_to_each_snapshot_and_gpu_model() -> None:
    """Count full nodes by model but include HP residual slots on smaller nodes."""
    nodes = [
        NodeState("a0", "a", 8), NodeState("a1", "a", 4),
        NodeState("b0", "b", 4), NodeState("b1", "b", 4),
    ]
    jobs = [
        JobState("hp", "a", "HP", 1, "0.5", status="RUNNING", placement={"a1": 1}),
        JobState("spot", "b", "Spot", 1, 4, status="RUNNING", placement={"b0": 1}),
    ]
    snap = build_snapshot(nodes, jobs, now=40, revision=1)
    a, b = snap.pool_usage["a"], snap.pool_usage["b"]
    assert snap.hp_nodes == {"a1"}
    assert (a.full_nodes, a.hp_free, a.empty_nodes) == (1, 1, ("a0",))
    assert (a.half_slots, a.free_on_hp) == (1, 4)
    assert (b.full_nodes, b.hp_free, b.empty_nodes) == (2, 2, ("b1",))
    moved = replace(jobs[0], placement={"a0": 1})
    next_snap = build_snapshot(nodes, [moved, jobs[1]], now=40, revision=2)
    assert next_snap.pool_usage["a"].hp_free == 0
    assert next_snap.pool_usage["a"].empty_nodes == ()
    assert snap.pool_usage["a"] == a


@pytest.mark.parametrize(
    "guard_type,workers,share,history,window",
    [
        (SmallSpotAdmissionGuard, 1, 1, "recent_small_evicts", 1800),
        (StormGuard, 2, 8, "recent_large_evicts", 3600),
        (StormGuard, 1, 8, "recent_whole_evicts", 5400),
    ],
)
def test_eviction_history_roundtrip_and_cutoff(guard_type, workers, share, history, window):
    """Do not count pre-existing evictions, duplicate observations or expired events."""
    nodes = _make_nodes(2)
    job = JobState("s", "A100", "Spot", workers, share, eviction_count=3)
    guard = guard_type(tps=2)
    guard.observe(build_snapshot(nodes, [job], now=10))
    assert guard.export_state()[history] == {}
    job = replace(job, eviction_count=5)
    guard.observe(build_snapshot(nodes, [job], now=12))
    resumed = guard_type(tps=2)
    resumed.import_state(guard.export_state())
    end = 12 + window * 2
    resumed.observe(build_snapshot(nodes, [job], now=end - 1))
    assert resumed.export_state()[history] == {"A100": [[12, 2]]}
    resumed.observe(build_snapshot(nodes, [job], now=end))
    assert resumed.export_state()[history] == {"A100": []}


@pytest.mark.parametrize("total,threshold", [(107, 17), (264, 40), (432, 65)])
def test_small_spot_waits_during_congestion_or_after_evictions(total: int, threshold: int) -> None:
    """Pool empty-ratio gate defers first-time small Spots and eviction shocks trigger backoff."""
    nodes = [NodeState(str(i), "a", 8) for i in range(total)]
    nodes += [NodeState("other", "b", 8), NodeState("half", "a", 4)]
    jobs = [
        JobState("h", "a", "HP", total - threshold, 8, status="RUNNING",
                 placement={str(i): 1 for i in range(total - threshold)}),
        JobState("s", "a", "Spot", 1, 1, submit_at=100),
    ]
    events = [JobState(f"e{i}", "a", "Spot", 1, 1, submit_at=100) for i in range(4)]
    busy = JobState("busy", "a", "HP", 1, 8, status="RUNNING",
                    placement={str(total - threshold): 1})
    policy = AdmissionPolicy()
    guard = policy.small_spot_guard
    below = build_snapshot(nodes, jobs + events + [busy], now=100)
    assert guard.spot_deferred(below, below.jobs["s"])
    assert policy.earliest_policy_expiry(below, guards_only=True) == 1900

    at = build_snapshot(nodes, jobs + events, now=100, revision=1)
    assert not guard.spot_deferred(at, at.jobs["s"])
    assert policy.earliest_policy_expiry(at, guards_only=True) is None

    shocked = build_snapshot(
        nodes, jobs + [replace(j, eligible_at=101, eviction_count=1) for j in events],
        now=101, revision=2,
    )
    assert guard.spot_deferred(shocked, shocked.jobs["s"])
    exp = policy.earliest_policy_expiry(shocked, guards_only=True)
    assert exp is not None and 701 <= exp <= 1301


def test_mass_evictions_temporarily_block_large_and_whole_node_spots() -> None:
    """Large-shock guard activates on two evictions and ignores high wait_ticks for whole Spots."""
    guard = StormGuard()
    nodes = _make_nodes(80)
    mega = JobState("mega", "A100", "HP", 76, 8, status="RUNNING",
                    placement={f"A100-n{i:02d}": 1 for i in range(76)})
    w_spots = [JobState(f"w{i}", "A100", "Spot", 1, 8, submit_at=1000) for i in range(6)]
    l_spots = [JobState(f"l{i}", "A100", "Spot", 20, 1, submit_at=1000) for i in range(2)]
    guard.observe(build_snapshot(nodes, [mega, *w_spots, *l_spots], now=10000))

    other_hp = JobState("other", "A100", "HP", 40, 8, status="RUNNING",
                        placement={f"A100-n{i:02d}": 1 for i in range(40)})
    w_ev = [
        JobState(f"w{i}", "A100", "Spot", 1, 8, submit_at=1000, eligible_at=10500,
                 eviction_count=5, wait_ticks=100000)
        for i in range(6)
    ]
    l_ev = [
        JobState(f"l{i}", "A100", "Spot", 20, 1, submit_at=1000, eligible_at=10500,
                 eviction_count=1, wait_ticks=200)
        for i in range(2)
    ]
    snap_storm = build_snapshot(nodes, [other_hp, *w_ev, *l_ev], now=10500)
    assert guard.spot_deferred(snap_storm, snap_storm.jobs["l0"])
    assert guard.spot_deferred(snap_storm, snap_storm.jobs["w0"])
    snap_after = build_snapshot(nodes, [other_hp, *w_ev, *l_ev], now=17700)
    assert not guard.spot_deferred(snap_after, snap_after.jobs["w0"])
