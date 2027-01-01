# SPDX-License-Identifier: Apache-2.0
"""Run or audit a resumable, half-open GPU trace window."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path

from kaiwu.torch_plugin.gpu_scheduler import GPUScheduler, GuardrailConfig, JobStatus, SchedulerConfig
from .checkpoints import (
    atomic_json, digest, resume_checkpoint, run_lock, save_checkpoint, source_identity,
)
from .driver import decide, plain
from .engine import SimulationConfig
from .evaluation import boundary, compact, replay_run, status_report, verify_ledger
from .window import Window, initial_engine, load_window


def effective_config(config, solver=None, seed=None):
    """Resolve explicit overrides once, before planning, dry-run or execution."""
    solver = solver or config.mode
    if solver != "kaiwu_sa":
        raise ValueError(f"Unsupported long-run solver: {solver}")
    return replace(config, mode=solver, seed=config.seed if seed is None else seed)


def start_window(out, identity, nodes, jobs, window, simulation, initial_snapshot):
    """Create the engine and plan without overwriting a prior run."""
    if any(p.name != ".run.lock" for p in out.iterdir()):
        raise ValueError("Output directory must be new or empty")
    opening = None
    if initial_snapshot is not None:
        raw = Path(initial_snapshot).read_bytes()
        if hashlib.sha256(raw).hexdigest() != identity["opening_sha256"]:
            raise ValueError("Opening changed while loading")
        opening = json.loads(raw)
    engine = initial_engine(nodes, jobs, window, simulation, opening)
    if opening is not None:
        (out / "opening.json").write_bytes(raw)
    atomic_json(out / "plan.json", identity)
    return dict(identity=identity, engine=engine, archive={}, opening=None, closing=None,
                rounds=0, next_checkpoint=engine.at + window.checkpoint_ticks,
                phase="before_decision")


def advance(engine, planner, window, next_checkpoint, row):
    """Bound jumps by window edges, natural events and the applicable policy expiry."""
    limit = min(t for t in (window.start, window.end, window.tail_end, next_checkpoint)
                if t > engine.at)
    if row is None:  # All submitted jobs have already completed.
        engine.advance_to(limit)
    elif engine.jobs and all(j.status != JobStatus.WAITING for j in engine.jobs.values()):
        engine.advance_to_next_decision(limit, allow_idle_skip=True)
    elif row["source"] == "hold" and not row["starts"] and not row["evictions"]:
        target = min(limit, engine.at + window.hold_retry_ticks)
        if engine.event_queue:
            target = min(target, engine.event_queue[0].at)
        cert = row["diagnostics"].get("spot_hold_certificate", {})
        expiry = planner.next_policy_boundary if cert.get("aligned_hold") else planner.next_guard_boundary
        tick = expiry(engine.snapshot())
        if tick is not None and engine.at < tick < target:
            target = tick
        engine.advance_to(max(engine.at + planner.config.ticks_per_second, target))
    else:
        engine.advance_to(min(limit, engine.at + planner.config.ticks_per_second))


def checkpoint(out, state, log, planner, window, status):
    """Publish a checked state before reporting pause or completion."""
    while state["next_checkpoint"] <= state["engine"].at:
        state["next_checkpoint"] += window.checkpoint_ticks
    audit = verify_ledger(state["engine"], state["archive"])
    save_checkpoint(out, state, log, planner)
    report = status_report(state, window, status, audit)
    atomic_json(out / "status.json", report)
    if status in ("completed", "tail_limit"):
        atomic_json(out / "summary.json", report)
    return report


def play_window(out, state, log, planner, window, stop_after):
    """At each tick, capture window edges and persist before scheduling any work."""
    engine, archive = state["engine"], state["archive"]
    persisted = 0
    while True:
        if engine.at == window.start and state["opening"] is None:
            state["opening"] = boundary(engine, archive)
        if engine.at == window.end and state["closing"] is None:
            state["closing"] = boundary(engine, archive)

        done = engine.ledger.total_completed_tasks == len(engine.job_specs)
        finished = done and engine.at >= window.end
        exhausted = engine.at >= window.tail_end
        stop = (out / "STOP").exists()
        if finished or exhausted or stop or engine.at >= state["next_checkpoint"]:
            persisted += 1
            if finished:
                status = "completed"
            elif exhausted:
                status = "tail_limit"
            elif stop or (stop_after is not None and persisted >= stop_after):
                status = "paused"
            else:
                status = "running"
            report = checkpoint(out, state, log, planner, window, status)
            if status != "running":
                return report

        row = None
        if not done:
            row = decide(engine, planner.engine, planner.config, planner.config.seed)
            row["ledger"] = plain(vars(engine.ledger))
            log.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            state["rounds"] += 1
        compact(engine, archive)
        advance(engine, planner, window, state["next_checkpoint"], row)


def run_window(nodes_csv, jobs_csv, output, *, window, config, solver=None, seed=None,
               simulation=None, resume=False, stop_after_checkpoints=None, initial_snapshot=None):
    """Run one locked window. Only resume trusted local checkpoints from matching sources."""
    config = effective_config(config, solver, seed)
    sim = simulation or SimulationConfig(ticks_per_second=config.ticks_per_second)
    if sim.ticks_per_second != config.ticks_per_second:
        raise ValueError("Scheduler and simulation time units differ")
    identity = dict(
        format=1, nodes_sha256=digest(nodes_csv), jobs_sha256=digest(jobs_csv),
        window=asdict(window), config=config.to_dict(), solver=config.mode,
        simulation=asdict(sim), seed=config.seed, sources=source_identity(),
    )
    if initial_snapshot is not None:
        identity["opening_sha256"] = digest(initial_snapshot)

    out = Path(output)
    with run_lock(out):
        if resume:
            state = resume_checkpoint(out, identity)
        else:
            state = start_window(out, identity, nodes_csv, jobs_csv, window, sim, initial_snapshot)
        planner = GPUScheduler(solver=config.mode, config=config)
        planner.import_state(state.pop("policy_state", None))
        with (out / "decisions.jsonl").open("ab") as log:
            if not resume:
                save_checkpoint(out, state, log, planner)
                engine = state["engine"]
                atomic_json(out / "status.json", dict(
                    status="running", at=engine.at, rounds=0,
                    phase="warmup" if engine.at < window.start else "evaluation",
                    ledger=plain(vars(engine.ledger)),
                ))
            return play_window(out, state, log, planner, window, stop_after_checkpoints)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog='simulation.py window', description=__doc__)
    parser.add_argument('--nodes', required=True)
    parser.add_argument('--jobs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--solver', choices=['kaiwu_sa'])
    parser.add_argument('--disable-guardrails', action='store_true',
                        help='Disable stateful production 8-GPU guardrails')
    parser.add_argument('--config', help='JSON defaults overridden by explicit CLI options')
    parser.add_argument('--origin', default='2024-03-01')
    parser.add_argument('--eval-start', default='2024-04-01')
    parser.add_argument('--eval-end', default='2024-07-01')
    parser.add_argument('--tail-days', type=int, default=365)
    parser.add_argument('--pool', default='A100-SXM4-80GB')
    parser.add_argument('--warmup-spot', action='store_true')
    parser.add_argument('--checkpoint-every-s', type=int, default=86400)
    parser.add_argument('--hold-retry-s', type=int, default=60)
    parser.add_argument('--job-checkpoint-s', type=int, default=3600)
    parser.add_argument('--job-checkpoint-overhead-s', type=int, default=0)
    parser.add_argument('--restore-overhead-s', type=int, default=0)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-checkpoints', type=int)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs and print counts only')
    args = parser.parse_args(argv)
    if args.tail_days < 0:
        parser.error("--tail-days must be nonnegative")
    if args.stop_after_checkpoints is not None and args.stop_after_checkpoints <= 0:
        parser.error("--stop-after-checkpoints must be positive")
    return args


def run_from_args(args):
    config = SchedulerConfig.from_json(args.config) if args.config else SchedulerConfig()
    if args.disable_guardrails:
        config = replace(config, guardrails=GuardrailConfig.disabled())
    origin = datetime.fromisoformat(args.origin)
    tps = config.ticks_per_second
    start = int((datetime.fromisoformat(args.eval_start) - origin).total_seconds()) * tps
    end = int((datetime.fromisoformat(args.eval_end) - origin).total_seconds()) * tps
    window = Window(start, end, end + args.tail_days * 86400 * tps, args.warmup_spot,
                    args.pool, args.checkpoint_every_s * tps, args.hold_retry_s * tps)
    if args.dry_run:
        config = effective_config(config, args.solver, args.seed)
        nodes, arrivals = load_window(args.nodes, args.jobs, window, tps)
        return dict(
            nodes=len(nodes), gpu_capacity=str(sum(n.capacity for n in nodes.values())),
            background=dict(Counter(s.job_type.value for s, _ in arrivals if s.submit_at < start)),
            evaluation=dict(Counter(s.job_type.value for s, _ in arrivals if start <= s.submit_at < end)),
            solver=args.solver or config.mode, config=config.to_dict(), window=asdict(window),
        )
    simulation = SimulationConfig(tps, args.job_checkpoint_s * tps,
                                  args.job_checkpoint_overhead_s * tps, args.restore_overhead_s * tps)
    return run_window(args.nodes, args.jobs, args.output, window=window, config=config,
                      solver=args.solver, seed=args.seed, simulation=simulation, resume=args.resume,
                      stop_after_checkpoints=args.stop_after_checkpoints)


def window_cli(argv):
    args = parse_args(argv)
    result = replay_run(args.nodes, args.jobs, args.output) if args.audit_only else run_from_args(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get('status') == 'tail_limit':
        raise SystemExit(2)
