# -*- coding: utf-8 -*-
# Copyright (C) 2026 Kaiwu GPU Scheduler Contributors.
#
# SPDX-License-Identifier: Apache-2.0
"""Minimal single-round end-to-end GPUScheduler usage example."""

from __future__ import annotations

import argparse

from kaiwu.torch_plugin.gpu_scheduler import GPUScheduler, JobState, NodeState


def main() -> None:
    """Run a single-round HP/Spot preemption-aware scheduling demonstration."""
    parser = argparse.ArgumentParser(
        description="Single-round HP/Spot GPU scheduling quickstart"
    )
    parser.add_argument(
        "--solver",
        default="kaiwu_sa",
        choices=["kaiwu_sa", "kaiwu_cim"],
        help="Optimization backend (default: kaiwu_sa)",
    )
    args = parser.parse_args()

    scheduler = GPUScheduler(solver=args.solver)
    nodes = [NodeState(f"gpu-node-{i}", "A100", 8) for i in range(2)]
    # Both nodes are half occupied. Starting the HP requires evicting one whole job.
    jobs = [
        JobState("spot-low-loss", "A100", "Spot", 1, 4, status="RUNNING",
                 placement={"gpu-node-0": 1}, unsaved_progress=10),
        JobState("spot-high-loss", "A100", "Spot", 1, 4, status="RUNNING",
                 placement={"gpu-node-1": 1}, unsaved_progress=2400),
        JobState("hp-urgent", "A100", "HP", 1, 8, submit_at=100),
    ]

    decision = scheduler.schedule(nodes=nodes, jobs=jobs, now=100, revision=1)
    print(f"Source:    {decision.source}")
    print(f"Reason:    {decision.reason.value}")
    print(f"Evictions: {decision.action.evictions}")
    print(
        "Starts:   ",
        [(p.task_id, p.pods) for p in decision.action.starts],
    )
    print(f"HP Miss:   {decision.hp_missing}")


if __name__ == "__main__":
    main()
