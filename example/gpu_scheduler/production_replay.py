# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Minimal month-long production trace replay with action audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

DEFAULT_OPENING = Path(__file__).resolve().parent / "samples" / "production_opening.json"
POOL = "A100-SXM4-80GB"
EVAL_WINDOW = (13_219_200, 15_897_600, 47_433_600)  # Aug 2024 [start, end) + 365d drain
EXPECTED_NODES = 432
EXPECTED_GPUS = EXPECTED_NODES * 8
EXPECTED_CARRY_IN_GPUS = 2519
EXPECTED_COHORT = (813, 21_689, 8_227)  # (background, HP, Spot)
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _resolve_inputs(data_dir: Path) -> tuple[Path, Path, Path]:
    """Locate nodes/jobs CSVs (raw or short names) and the opening snapshot."""
    nodes_csv = next(
        (p for n in ("nodes.csv", "node_info_df.csv") if (p := data_dir / n).is_file()),
        data_dir / "nodes.csv",
    )
    jobs_csv = next(
        (p for n in ("jobs.csv", "job_info_df.csv") if (p := data_dir / n).is_file()),
        data_dir / "jobs.csv",
    )
    opening_json = data_dir / "opening.json"
    if not opening_json.is_file():
        opening_json = DEFAULT_OPENING
    for path in (nodes_csv, jobs_csv, opening_json):
        if not path.is_file():
            raise FileNotFoundError(f"Missing trace input file: {path}")
    return nodes_csv, jobs_csv, opening_json


def _validate_cohort(
    nodes_csv: Path, jobs_csv: Path, opening_json: Path, window: Any
) -> None:
    """Verify node capacity, carry-in usage and evaluation cohort counts."""
    # pylint: disable=import-outside-toplevel
    from simulator import SimulationConfig
    from simulator.evaluation import verify_ledger
    from simulator.window import initial_engine

    opening = json.loads(opening_json.read_bytes())
    engine = initial_engine(nodes_csv, jobs_csv, window, SimulationConfig(), opening)
    verify_ledger(engine, {})
    specs = engine.job_specs.values()
    background = sum(spec.submit_at < window.start for spec in specs)
    hp = sum(spec.job_type.value == "HP" and spec.submit_at >= window.start for spec in specs)
    spot = len(engine.job_specs) - background - hp
    total_gpus = sum(node.spec.capacity for node in engine.nodes.values())
    carry_in_gpus = sum(node.used_capacity for node in engine.nodes.values())
    if (
        len(engine.nodes) != EXPECTED_NODES
        or (background, hp, spot) != EXPECTED_COHORT
        or total_gpus != EXPECTED_GPUS
    ):
        raise ValueError(
            f"Unexpected production trace cohort or capacity: nodes={len(engine.nodes)}, "
            f"cohort={(background, hp, spot)}, gpus={total_gpus}"
        )
    if carry_in_gpus != EXPECTED_CARRY_IN_GPUS:
        raise ValueError(f"Unexpected carry-in GPUs: {carry_in_gpus}")


def run_replay(data_dir: Path, output: Path, *, resume: bool = False) -> dict[str, Any]:
    """Run or resume the production trace replay and audit completed decisions."""
    for name in THREAD_ENV_VARS:
        os.environ[name] = "1"
    # pylint: disable=import-outside-toplevel
    from kaiwu.torch_plugin.gpu_scheduler import GuardrailConfig, SchedulerConfig, SolverConfig
    from simulator.evaluation import replay_run
    from simulator.replay import run_window
    from simulator.window import Window

    nodes_csv, jobs_csv, opening_json = _resolve_inputs(data_dir)
    config = SchedulerConfig(
        mode="kaiwu_sa",
        seed=7,
        solver=SolverConfig(offline_fixed_work=True),
        guardrails=GuardrailConfig(relax_fragment_limit_on_move=True),
    )
    window = Window(*EVAL_WINDOW, warmup_spot=False, pool=POOL)
    _validate_cohort(nodes_csv, jobs_csv, opening_json, window)
    summary = run_window(
        nodes_csv, jobs_csv, output, window=window, config=config,
        initial_snapshot=opening_json, resume=resume,
    )
    if summary["status"] == "paused":
        return {"status": "paused", "at": summary["at"], "rounds": summary["rounds"]}
    if summary["status"] != "completed":
        raise RuntimeError(f"Production replay ended with status={summary['status']!r}")
    return {"summary": summary, "audit": replay_run(nodes_csv, jobs_csv, output)}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point enforcing deterministic hash order before heavy imports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Trace input directory")
    parser.add_argument("--output", type=Path, required=True, help="Run output directory")
    parser.add_argument("--resume", action="store_true", help="Resume from --output")
    args = parser.parse_args(argv)
    if os.environ.get("PYTHONHASHSEED") != "7":
        target = sys.argv if argv is None else [__file__, *argv]
        return subprocess.call(
            [sys.executable, "-B", *target], env={**os.environ, "PYTHONHASHSEED": "7"}
        )
    result = run_replay(args.data, args.output, resume=args.resume)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        sys.exit(f"Production replay failed: {exc}")
