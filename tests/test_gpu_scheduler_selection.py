"""Selection preserves solver placements and running Spot jobs."""

from __future__ import annotations

from kaiwu.torch_plugin.gpu_scheduler import (
    GPUScheduler,
    GuardrailConfig,
    JobState,
    NodeState,
    SolverResult,
    SchedulerConfig,
    build_snapshot,
)
from kaiwu.torch_plugin.gpu_scheduler.modeling import encode_selection


class FirstPlacementSolver:
    """Offer the first HP placement and retain the running Spot, if present."""

    def solve(self, model, context):
        variables = model.layout.task_pattern_vars
        selected = [variables[("hp", 0)]]
        if ("spot", 0) in variables:
            selected.append(variables[("spot", 0)])
        return SolverResult(
            status="ok",
            backend="classical",
            samples=(tuple(encode_selection(model, selected)),),
            elapsed_ms=0.1,
            seed=context.seed,
            diagnostics={},
        )


def _schedule_small_hp(*, spot_on_exact_node: bool = False):
    # The first node has five free GPUs. The second has just one before Spot usage.
    nodes = [NodeState("n0", "A100", 8), NodeState("n1", "A100", 8)]
    jobs = [
        JobState("bg0", "A100", "HP", 1, 3, status="RUNNING", placement={"n0": 1}),
        JobState("bg1", "A100", "HP", 1, 7, status="RUNNING", placement={"n1": 1}),
        JobState("hp", "A100", "HP", 1, 1, submit_at=1),
    ]
    if spot_on_exact_node:
        jobs.append(JobState("spot", "A100", "Spot", 1, 1, status="RUNNING", placement={"n1": 1}))

    snapshot = build_snapshot(nodes, jobs, now=1)
    config = SchedulerConfig(guardrails=GuardrailConfig.disabled())
    scheduler = GPUScheduler(solver=FirstPlacementSolver(), config=config)
    decision = scheduler.schedule_snapshot(snapshot, seed=7)
    assert scheduler.validate(snapshot, decision).is_valid()
    return decision


def test_selection_retains_the_feasible_solver_placement() -> None:
    decision = _schedule_small_hp()
    assert decision.source == "qubo"
    assert decision.diagnostics["backend"] == "classical"
    assert decision.action.starts[0].pods == (("n0", 1),)

    with_spot = _schedule_small_hp(spot_on_exact_node=True)
    assert with_spot.action.starts[0].pods == (("n0", 1),)
    assert with_spot.action.evictions == ()
