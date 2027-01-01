# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Replay custom GPU node/job CSV traces with the discrete-event simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


from kaiwu.torch_plugin.gpu_scheduler import (
    GPUScheduler,
    GuardrailConfig,
    SchedulerConfig,
)

from simulator import (
    SimulationConfig,
    SimulationEngine,
    TraceStore,
    decide,
    load_nodes,
)


def run_trace_simulation(
    nodes_csv: str | Path,
    jobs_csv: str | Path,
    *,
    solver: str = "kaiwu_sa",
    disable_guardrails: bool = False,
    max_ticks: int = 1000,
    seed: int = 7,
    checkpoint_interval: int = 3600,
) -> dict[str, object]:
    """Run a discrete-event trace-driven simulation and return summary metrics."""
    config = (
        SchedulerConfig(guardrails=GuardrailConfig.disabled())
        if disable_guardrails
        else SchedulerConfig()
    )
    scheduler = GPUScheduler(solver=solver, config=config)
    nodes = load_nodes(nodes_csv)
    store = TraceStore(jobs_csv, ticks_per_second=config.ticks_per_second)
    engine = SimulationEngine(
        nodes,
        store.jobs,
        SimulationConfig(
            ticks_per_second=config.ticks_per_second,
            checkpoint_interval=checkpoint_interval,
        ),
    )
    rounds = 0
    limit_at = max_ticks * config.ticks_per_second
    engine.advance_to(0)
    while engine.at <= limit_at:
        decide(engine, scheduler.engine, scheduler.config, seed)
        rounds += 1
        if engine.all_completed() or engine.at >= limit_at:
            break
        engine.advance_to_next_decision(limit_at, allow_idle_skip=True)
    return {
        "solver": solver,
        "guardrails_enabled": not disable_guardrails,
        "rounds": rounds,
        "summary": engine.summarize(),
    }


def main() -> None:
    """CLI entry point for running trace-driven simulations."""
    if sys.argv[1:2] == ["window"]:
        from simulator.replay import window_cli

        window_cli(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        description=(
            "Replay custom GPU node/job CSV traces (omit --nodes/--jobs to use "
            "the minimal template CSVs under samples/)."
        ),
        epilog="For warmup, checkpoints and audits, use simulation.py window --help.",
    )
    parser.add_argument("--nodes", type=Path, help="Custom node CSV (default: samples/nodes.csv)")
    parser.add_argument("--jobs", type=Path, help="Custom job CSV (default: samples/jobs.csv)")
    parser.add_argument(
        "--solver",
        default="kaiwu_sa",
        choices=["kaiwu_sa", "kaiwu_cim"],
        help="Optimization backend (default: kaiwu_sa)",
    )
    parser.add_argument(
        "--disable-guardrails",
        action="store_true",
        help="Disable production guardrails (automatic for the bundled sample)",
    )
    parser.add_argument("--max-ticks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if (args.nodes is None) != (args.jobs is None):
        parser.error("Supply --nodes and --jobs together")
    sample = Path(__file__).with_name("samples")
    result = run_trace_simulation(
        args.nodes or sample / "nodes.csv",
        args.jobs or sample / "jobs.csv",
        solver=args.solver,
        disable_guardrails=args.disable_guardrails or args.nodes is None,
        max_ticks=args.max_ticks,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
