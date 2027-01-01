"""QUBO objective, capacity encoding, and Ising energy equivalence."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from itertools import product

import numpy as np
import pytest

from kaiwu.torch_plugin.gpu_scheduler import (
    Budget,
    GPUScheduler,
    JobState,
    NodeState,
    Pattern,
    RoundContext,
    SchedulerConfig,
    build_snapshot,
)
from kaiwu.torch_plugin.gpu_scheduler.modeling import (
    LocalProblem,
    QUBOBuilder,
    constraints_satisfied,
    node_capacity_rows,
)
from kaiwu.torch_plugin.gpu_scheduler.solver import decode_spins, qubo_to_ising_numpy
from kaiwu.torch_plugin.gpu_scheduler.util.objective import (
    ActionObjective,
    effective_hp_whole_node_penalty,
)
from kaiwu.torch_plugin.gpu_scheduler.util.types import common_gpu_unit, to_units_exact


def test_whole_node_hp_penalty_rises_as_empty_nodes_disappear() -> None:
    """The penalty increases from zero at 32 empty nodes to 2000 at 24."""
    cfg = SchedulerConfig().objective
    for empty_n, expected in ((40, 0.0), (32, 0.0), (28, 1000.0), (24, 2000.0), (10, 2000.0)):
        nodes = [NodeState(f"A100-n{i:02d}", "A100", 8) for i in range(40)]
        jobs = [
            JobState(f"hp{i}", "A100", "HP", 1, 8, status="RUNNING",
                     placement={nodes[i].node_id: 1})
            for i in range(40 - empty_n)
        ]
        snap = build_snapshot(nodes, jobs, now=0)
        assert effective_hp_whole_node_penalty(snap, "A100", cfg) == pytest.approx(expected)


def test_fractional_gpu_requests_convert_to_exact_integer_units() -> None:
    """Fractional GPU shares convert cleanly without floating-point rounding."""
    unit = common_gpu_unit([Decimal("0.25"), Decimal("0.5"), Decimal("8")])
    assert unit == Decimal("0.25")
    assert to_units_exact(Decimal("8"), unit) == 32
    assert to_units_exact(Decimal("0.5"), unit) == 2


def test_gcd_reduction_encodes_incompatible_placements_as_one_conflict() -> None:
    """Two jobs needing 4 and 6 GPUs cannot share a 9-GPU node."""
    snapshot = build_snapshot(
        nodes=[NodeState("n0", "A100", "9")],
        jobs=[
            JobState("s1", "A100", "Spot", worker_num=1, gpu_per_worker="4"),
            JobState("s2", "A100", "Spot", worker_num=1, gpu_per_worker="6"),
        ],
        now=0,
    )
    patterns = [Pattern("s1", 0, (("n0", 1),)), Pattern("s2", 0, (("n0", 1),))]
    problem = LocalProblem(
        patterns=patterns,
        remaining_capacity={"n0": Decimal("9")},
        gpu_unit=Decimal("1"),
        reference_pattern_indices=[],
        snapshot=snapshot,
        running_spot=(),
        waiting_spot=("s1", "s2"),
        pod_sizes={"s1": Decimal("4"), "s2": Decimal("6")},
        pools={"s1": "A100", "s2": "A100"},
        expires_at=1,
    )
    # 4*q1 + 6*q2 <= 9 reduces to 2*q1 + 3*q2 <= 4 via row-GCD.
    _, row = next(node_capacity_rows(problem, {("s1", 0): 0, ("s2", 0): 1}))
    assert row.divisor == 2
    assert row.rhs == 4

    weights = ActionObjective().weights(snapshot, patterns)
    compact_model = QUBOBuilder().build(problem, weights)
    assert compact_model.layout.total_vars == 2
    assert compact_model.compact_capacity is not None
    assert (0, 1) in compact_model.compact_capacity.conflict_pairs

    best_bits = min(
        product((0, 1), repeat=compact_model.layout.total_vars),
        key=compact_model.energy,
    )
    assert constraints_satisfied(compact_model, best_bits)
    assert sum(best_bits) == 1


def test_ising_preserves_qubo_energy_for_every_bit_string() -> None:
    """Compare all 32 assignments and decode both signs of the auxiliary spin."""
    rng = np.random.default_rng(42)
    qubo = np.triu(rng.normal(size=(5, 5)))
    ising, bias = qubo_to_ising_numpy(qubo)
    for mask in range(1 << 5):
        bits = np.array([(mask >> bit) & 1 for bit in range(5)], dtype=float)
        spins = np.r_[2.0 * bits - 1.0, 1.0]
        assert abs(float(bits @ qubo @ bits) - float(-(spins @ ising @ spins) + bias)) < 1e-9
        assert decode_spins(spins, 5) == bits.astype(int).tolist()
        assert decode_spins(-spins, 5) == bits.astype(int).tolist()


def test_reference_indices_follow_catalog_order_when_variables_are_sorted() -> None:
    """A running job must retain its pattern even if the input order is reversed."""
    snap = build_snapshot(
        [NodeState("n", "A", 8)],
        [
            JobState("running", "A", "Spot", 1, 4, status="RUNNING", placement={"n": 1}),
            JobState("hp", "A", "HP", 1, 8),
        ],
        now=1,
    )
    ctx = RoundContext(snap.key, 7, Budget(None))
    scheduler = GPUScheduler().engine
    prepared = scheduler.preprocessor.prepare(snap, ctx, expires_at=2)
    assert prepared.reference_pattern_indices
    last = len(prepared.patterns) - 1
    reversed_catalog = replace(
        prepared,
        patterns=prepared.patterns[::-1],
        reference_pattern_indices=tuple(last - i for i in prepared.reference_pattern_indices),
    )
    original = scheduler.builder.build(prepared, ctx)
    reordered = scheduler.builder.build(reversed_catalog, ctx)
    assert reordered == original
    model = reordered.solver_input
    assert model.reference_bits[model.layout.task_pattern_vars[("running", 0)]] == 1


@pytest.mark.parametrize(
    "values, expected",
    [
        ([], "1"),
        (["0", "0.000"], "1"),
        (["0", "0.125", "0.2", "0.35"], "0.025"),
        (["1.20", "1.80", "6"], "0.6"),
    ],
)
def test_gpu_unit_handles_zero_and_mixed_denominators(values, expected) -> None:
    """The largest unit divides every nonzero input and never rounds a partial unit."""
    amounts = list(map(Decimal, values))
    unit = common_gpu_unit(amounts)
    assert unit == Decimal(expected)
    assert all(to_units_exact(x, unit) * unit == x for x in amounts)
    with pytest.raises(ValueError, match="not an exact multiple"):
        to_units_exact(unit / 2, unit)
