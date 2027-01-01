# SPDX-License-Identifier: Apache-2.0
"""Window summaries and independent replay of recorded actions without a solver."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from kaiwu.torch_plugin.gpu_scheduler import Decision, JobStatus, JobType, Pattern, Reason, ScheduleAction
from .checkpoints import atomic_json, digest, read_checkpoint, verified_pointer
from .driver import plain
from .engine import SimulationConfig
from .window import Window, initial_engine


def all_jobs(engine, archive):
    return {**archive, **engine.jobs}


def compact(engine, archive):
    """Retain full completed records off the hot scheduling/integration path."""
    removed = False
    for tid, job in list(engine.jobs.items()):
        if job.status == JobStatus.COMPLETED:
            archive[tid] = engine.jobs.pop(tid)
            removed = True
    if removed:
        engine.invalidate_snapshot_cache()


def boundary(engine, archive):
    """Capture counters after natural events but before scheduling at a boundary."""
    jobs = all_jobs(engine, archive)
    return {
        "at": engine.at,
        "ledger": plain(vars(engine.ledger)),
        "wait": {tid: job.wait_ticks for tid, job in jobs.items()},
        "completed": [tid for tid, job in jobs.items() if job.completed_at is not None],
        "waiting": [tid for tid, job in jobs.items() if job.status == JobStatus.WAITING],
    }


def business(engine, archive, window, opening=None, closing=None):
    """Keep cohort lifetime JQT/JCT separate from within-window waiting area."""
    jobs = all_jobs(engine, archive)
    tps = engine.config.ticks_per_second
    result = {}
    for kind in (JobType.HP, JobType.SPOT):
        cohort_ids = {
            spec.job_id for spec in engine.job_specs.values()
            if spec.job_type == kind and window.start <= spec.submit_at < window.end
        }
        cohort = [job for tid, job in jobs.items() if tid in cohort_ids]
        expected = len(cohort_ids)
        completed = sum(job.completed_at is not None for job in cohort)
        wait = sum(job.wait_ticks for job in cohort)
        stats = {
            "tasks": expected, "arrived": len(cohort), "completed": completed,
            "unfinished": expected - completed, "lifetime_wait_task_s": wait / tps,
            "average_jqt_s": None, "average_jct_s": None,
        }
        if expected and completed == expected:
            total_jct = sum(job.completed_at - job.spec.submit_at for job in cohort)
            stats["average_jqt_s"] = wait / expected / tps
            stats["average_jct_s"] = total_jct / expected / tps
        if opening is not None and closing is not None:
            area = sum(
                closing["wait"].get(tid, 0) - opening["wait"].get(tid, 0)
                for tid, job in jobs.items() if job.spec.job_type == kind
            )
            stats["window_wait_task_s"] = area / tps
            stats["completed_by_window_end"] = len(cohort_ids.intersection(closing["completed"]))
            stats["waiting_at_window_end"] = sum(
                jobs[tid].spec.job_type == kind for tid in closing["waiting"]
            )
        result[kind.value] = stats
    return result


def verify_ledger(engine, archive):
    """Independently sum per-job progress/redo/overhead against the global ledger."""
    jobs = all_jobs(engine, archive)
    tps = Decimal(engine.config.ticks_per_second)
    effective = sum((j.spec.total_demand * (j.saved_progress+j.unsaved_progress) / tps
                     for j in jobs.values()), Decimal(0))
    redo = sum((j.spec.total_demand*j.redo_ticks/tps for j in jobs.values()), Decimal(0))
    overhead = sum((j.spec.total_demand*j.overhead_ticks/tps for j in jobs.values()), Decimal(0))
    expected = {
        "effective_gpu_seconds": effective,
        "rollback_gpu_seconds": redo,
        "allocated_gpu_seconds": effective + redo + overhead,
        "total_evictions": sum(j.eviction_count for j in jobs.values()),
        "total_completed_tasks": sum(j.completed_at is not None for j in jobs.values()),
    }
    for name, value in expected.items():
        actual = getattr(engine.ledger, name)
        if actual != value:
            raise ValueError(f"Ledger mismatch at {engine.at}: {name}={actual}, expected {value}")
    for tid, job in jobs.items():
        if job.spec.job_type == JobType.HP and job.eviction_count:
            raise ValueError(f"HP eviction at {engine.at}: {tid}")
    for nid, node in engine.nodes.items():
        if not 0 <= node.used_capacity <= node.spec.capacity:
            raise ValueError(f"Invalid node load at {engine.at}: {nid}={node.used_capacity}")
    return dict(passed=True, jobs=len(jobs), hp_evictions=0)


def status_report(state, window, status, audit):
    """Separate lifetime statistics from the ledger delta over [start, end)."""
    engine = state["engine"]
    opening, closing = state["opening"], state["closing"]
    phase = "warmup" if engine.at < window.start else "evaluation" if engine.at < window.end else "tail"
    report = dict(
        status=status, at=engine.at, phase=phase, rounds=state["rounds"],
        business=business(engine, state["archive"], window, opening, closing),
        ledger=plain(vars(engine.ledger)), ledger_audit=audit,
    )
    if opening is not None and closing is not None:
        report["window_ledger"] = {
            key: str(Decimal(closing["ledger"][key]) - Decimal(value))
            for key, value in opening["ledger"].items()
        }
    return report


def replay_action(engine, row):
    """Apply only committed actions. The ledger must agree after every decision."""
    engine.advance_to(row["at"])
    if row["commit_success"]:
        raw = row["action"]
        starts = tuple(
            Pattern(p["task_id"], p["pattern_id"], tuple(map(tuple, p["pods"])))
            for p in raw["starts"]
        )
        action = ScheduleAction(raw["snapshot_at"], raw["structural_revision"],
                                raw["expires_at"], starts, tuple(raw["evictions"]))
        receipt = engine.try_commit(Decision(engine.snapshot().key, action, "replay", Reason.OK))
        if not receipt.success:
            raise ValueError(f"Action replay rejected at {engine.at}: {receipt.reason}")
    if plain(vars(engine.ledger)) != row["ledger"]:
        raise ValueError(f"Action replay ledger mismatch at {engine.at}")


def replay_run(nodes_csv, jobs_csv, output):
    """Replay recorded actions without calling a solver and compare terminal state."""
    out = Path(output)
    plan = json.loads((out/'plan.json').read_text(encoding='utf-8'))
    if digest(nodes_csv) != plan['nodes_sha256'] or digest(jobs_csv) != plan['jobs_sha256']:
        raise ValueError('Audit input hash mismatch')
    window = Window(**plan['window'])
    opening = None
    if 'opening_sha256' in plan:
        raw = (out/'opening.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != plan['opening_sha256']:
            raise ValueError('Audit opening hash mismatch')
        opening = json.loads(raw)
    engine = initial_engine(nodes_csv, jobs_csv, window, SimulationConfig(**plan['simulation']), opening)
    archive = {}
    terminal = json.loads((out/'status.json').read_text(encoding='utf-8'))
    count = 0
    # Audit only the durable prefix, even if a process crashed after checkpoint.
    pointer = verified_pointer(out)
    if terminal["at"] != pointer["at"]:
        raise ValueError("Audit status and durable checkpoint disagree")
    with (out / "decisions.jsonl").open("rb") as stream:
        while stream.tell() < pointer["log_offset"]:
            replay_action(engine, json.loads(stream.readline()))
            compact(engine, archive)
            count += 1
    if count != terminal["rounds"]:
        raise ValueError("Audit decision count mismatch")
    engine.advance_to(terminal['at'])
    verification = verify_ledger(engine, archive)
    if plain(vars(engine.ledger)) != terminal['ledger']:
        raise ValueError('Terminal replay ledger mismatch')
    checkpoint = read_checkpoint(out, pointer)
    expected = all_jobs(checkpoint['engine'], checkpoint['archive'])
    if plain(all_jobs(engine, archive)) != plain(expected):
        raise ValueError('Terminal per-job replay state mismatch')
    if plain(engine.nodes) != plain(checkpoint['engine'].nodes):
        raise ValueError('Terminal node placement mismatch')
    audit = dict(passed=True, decisions=count, at=engine.at, ledger_audit=verification,
                 scope='recorded action replay plus independent per-job ledger sums')
    atomic_json(out/'replay-audit.json', audit)
    return audit
