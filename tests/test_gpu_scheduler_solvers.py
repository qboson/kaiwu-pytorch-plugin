"""SA warm starts and empty results, and CIM sample reconstruction."""

from __future__ import annotations

import types
from dataclasses import replace

import numpy as np
import pytest

from kaiwu.torch_plugin.gpu_scheduler import (
    GPUScheduler,
    GuardrailConfig,
    IsingSolver,
    JobState,
    NodeState,
    SchedulerConfig,
    SolverConfig,
    SolverResult,
    build_snapshot,
)
from kaiwu.torch_plugin.gpu_scheduler.modeling import OnlineQUBOBuilder
from kaiwu.torch_plugin.gpu_scheduler.preprocess import LocalPreprocessor
from kaiwu.torch_plugin.gpu_scheduler import solver as solver_mod
from kaiwu.torch_plugin.gpu_scheduler.solver import solve_with_recovery
from kaiwu.torch_plugin.gpu_scheduler.util import backends as backends_mod
from kaiwu.torch_plugin.gpu_scheduler.util.objective import ActionObjective
from kaiwu.torch_plugin.gpu_scheduler.util.types import Budget, RoundContext
from kaiwu.torch_plugin.optimization.qubo import PrecisionSplitExplorer


def _build_small_encoded():
    snapshot = build_snapshot(
        nodes=[NodeState("n0", "A100", 8)],
        jobs=[
            JobState("s0", "A100", "Spot", worker_num=1, gpu_per_worker=4),
            JobState("s1", "A100", "Spot", worker_num=1, gpu_per_worker=4),
        ],
        now=0,
    )
    cfg = SchedulerConfig(guardrails=GuardrailConfig.disabled())
    obj = ActionObjective(cfg.objective, cfg.ticks_per_second)
    prep = LocalPreprocessor(cfg.catalog, objective=obj)
    ctx = RoundContext(snapshot.key, seed=7, budget=Budget.for_ms(1000))
    prepared = prep.prepare(snapshot, ctx, expires_at=1)
    return OnlineQUBOBuilder(obj).build(prepared, ctx).solver_input, replace(ctx, budget=Budget(None))


def test_sa_distinguishes_an_empty_sample_array_from_an_sdk_pool_error(monkeypatch) -> None:
    """Empty arrays do not count as completed chains or trigger SDK pool exceptions."""
    pytest.importorskip("kaiwu")
    backend = IsingSolver("sa")
    worker = types.SimpleNamespace(solve=lambda matrix, init_solution: np.array([]))
    monkeypatch.setattr(
        backend.optimizer.sdk.classical, "SimulatedAnnealingOptimizer", lambda **kwargs: worker
    )
    model, context = _build_small_encoded()
    result = backend.solve(model, context)
    assert result.status == "empty"
    assert result.diagnostics["restarts_completed"] == 0
    assert result.diagnostics["empty_return"]
    assert not result.diagnostics["sdk_empty_pool"]


def test_sa_restarts_use_distinct_seeds_and_the_full_initial_spin_vector(monkeypatch) -> None:
    """Modern SDK single_process_solve preserves seed and full initial spin vector."""
    pytest.importorskip("kaiwu.classical")
    backend = IsingSolver("sa")
    monkeypatch.setattr(backend.optimizer, "version", "1.4.4")
    observed = []

    class ModernSA:
        """Stand-in optimizer matching newer SDK solve signatures."""

        def __init__(self, **kwargs):
            self.seed = kwargs["rand_seed"]

        def solve(self, ising_matrix):
            raise AssertionError("The warm start must not be lost")

        def single_process_solve(self, matrix, init_solution, rand_seed):
            observed.append((self.seed, rand_seed, tuple(init_solution)))
            assert len(matrix) == len(init_solution)
            return init_solution[None, :]

    monkeypatch.setattr(backend.optimizer.sdk.classical, "SimulatedAnnealingOptimizer", ModernSA)
    model, context = _build_small_encoded()
    result = backend.solve(model, context)
    spins = tuple(2 * bit - 1 for bit in model.reference_bits) + (1,)
    assert result.status == "ok"
    assert observed == [(n, n, spins) for n in (7, 8, 9)]


def test_sa_counts_duplicate_rejections_but_polishes_each_vector_once(monkeypatch) -> None:
    """Repeated infeasible rows still get one opportunity to yield a feasible placement."""
    backend = IsingSolver("sa", SolverConfig(offline_fixed_work=True))
    model, context = _build_small_encoded()
    # Force one logical variable off. The SDK returns it set twice per chain.
    first, second = model.layout.task_pattern_vars.values()
    reference = [0] * model.layout.total_vars
    model = replace(model, forbidden_vars=(first,), reference_bits=tuple(reference))
    spins = np.full(len(reference) + 1, -1)
    spins[first] = spins[-1] = 1
    worker = types.SimpleNamespace(solve=lambda matrix, init_solution: np.stack([spins, spins]))
    monkeypatch.setattr(
        backend.optimizer.sdk.classical, "SimulatedAnnealingOptimizer", lambda **kwargs: worker
    )
    repaired = reference.copy()
    repaired[second] = 1
    monkeypatch.setattr(solver_mod, "matrix_descent", lambda *args: repaired)
    result = backend.solve(model, context)
    assert result.status == "ok"
    assert result.diagnostics["invalid_samples"] == 6
    assert result.diagnostics["polish_inputs"] == result.diagnostics["polish_tested"] == 1
    assert result.diagnostics["polished_candidates"] == (tuple(repaired),)
    assert sorted(result.samples) == sorted([tuple(reference), tuple(repaired)])


def test_sa_reserves_validation_time_before_starting_a_chain(monkeypatch) -> None:
    """A deadline inside the validation reserve keeps the witness without an SDK call."""
    backend = IsingSolver("sa")
    model, context = _build_small_encoded()
    monkeypatch.setattr(
        backend.optimizer.sdk.classical, "SimulatedAnnealingOptimizer",
        lambda **kwargs: pytest.fail("No time left for a chain"),
    )
    result = backend.solve(model, replace(context, budget=Budget(25_000_000, lambda: 0)))
    assert result.status == "ok"
    assert result.samples == (model.reference_bits,)
    assert result.diagnostics["sdk_calls"] == 0


def test_cim_reducer_rejects_inconsistent_split_samples(monkeypatch, tmp_path) -> None:
    """Consistent split spin rows survive while conflicting replica copies are rejected."""
    kw = pytest.importorskip("kaiwu")
    matrix = np.array([[0.0, 0.22, 0.198], [0.22, 0.0, 0.197], [0.198, 0.197, 0.0]])
    plan = PrecisionSplitExplorer(max_bits=550, max_precision=12).search(matrix)
    group_starts = np.r_[0, plan.last_var_idx[:-1] + 1]
    split_group = next(i for i, start in enumerate(group_starts) if start < plan.last_var_idx[i])

    class FakeCIMOptimizer:
        """Returns one consistent row and one row with a conflicting replica spin."""

        def __init__(self, **kwargs):
            pass

        def solve(self, submitted):
            assert np.array_equal(submitted, plan.split_matrix)
            valid = np.ones(len(submitted), dtype=np.int8)
            invalid = valid.copy()
            invalid[group_starts[split_group]] = -1
            return np.stack((valid, invalid))

    monkeypatch.setattr(kw.cim, "CIMOptimizer", FakeCIMOptimizer)
    config = SolverConfig(cim_max_precision=12, cim_save_dir=str(tmp_path))
    adapter = IsingSolver("cim", config).optimizer
    restored, diagnostics = adapter.submit_cim(kw, matrix)
    assert restored.tolist() == [[1, 1, 1]]
    assert diagnostics["cim_split_bits"] == plan.split_size


def test_solver_result_limits_samples_and_freezes_nested_values():
    """User-supplied rows and diagnostics cannot change after selection starts."""
    limit = SolverConfig().max_candidates
    rows = [[0, 1] for _ in range(limit + 1)]
    result = SolverResult("ok", "custom", rows, 0.0, 7, {"first": rows[0]})
    rows[0][0] = 1
    assert result.samples == ((0, 1),) * limit
    assert result.diagnostics["first"] == (0, 1)


@pytest.mark.parametrize("name", ["greedy", "local_search"])
def test_removed_solver_names_do_not_fall_back_to_sa(name):
    """An old configuration must not silently choose another backend."""
    with pytest.raises(ValueError, match="Unknown solver"):
        GPUScheduler(name)
    with pytest.raises(ValueError, match="Unknown mode"):
        SchedulerConfig(mode=name)


@pytest.mark.parametrize("backend", ["sa", "cim"])
@pytest.mark.parametrize("status", ["ok", "empty", "unavailable", "timeout"])
def test_shared_sampling_preserves_witness_and_reports_status(monkeypatch, backend, status):
    """Both adapters report empty, invalid and late batches without losing the witness."""
    model, context = _build_small_encoded()
    solver = IsingSolver(backend)
    if status == "timeout":
        context = replace(context, budget=Budget(0, lambda: 0))

    def sample(matrix, init_solution=None):
        assert status != "timeout"
        if status == "empty":
            return np.array([])
        if status == "unavailable":
            return np.zeros(len(matrix))
        spins = np.append(2 * np.asarray(model.reference_bits) - 1, 1)
        return np.stack([spins, -spins])

    if backend == "cim":
        monkeypatch.setattr(solver.optimizer, "submit_cim", lambda sdk, m: (sample(m), {}))
    else:
        worker = types.SimpleNamespace(solve=sample)
        monkeypatch.setattr(
            solver.optimizer.sdk.classical, "SimulatedAnnealingOptimizer", lambda **kw: worker
        )

    result = solver.solve(model, context)
    assert result.status == status
    assert model.reference_bits in result.samples
    assert len(set(result.samples)) == len(result.samples)
    calls = 3 if backend == "sa" and status in ("ok", "empty") else 1
    assert result.diagnostics["sdk_calls"] == (0 if status == "timeout" else calls)
    if status == "unavailable":
        assert result.diagnostics["sdk_error"] == "Invalid Kaiwu Ising sample"


def test_known_empty_sa_pool_retries_once_without_warm_start(monkeypatch):
    """Only the random restart should receive no reference spin vector."""
    model, context = _build_small_encoded()
    engine = GPUScheduler("sa").engine
    observed = []

    def sample(matrix, init_solution=None):
        observed.append(init_solution is not None)
        if init_solution is not None:
            raise ValueError("empty pool")
        return np.append(2 * np.asarray(model.reference_bits) - 1, 1)

    worker = types.SimpleNamespace(solve=sample)
    for solver in (engine.solver, engine.retry_solver):
        monkeypatch.setattr(solver.optimizer, "version", "1.3.1")
    monkeypatch.setattr(
        engine.solver.optimizer.sdk.classical, "SimulatedAnnealingOptimizer", lambda **kw: worker
    )
    monkeypatch.setattr(
        backends_mod,
        "is_sdk_empty_pool_error",
        lambda exc: str(exc) == "empty pool",
    )
    result = solve_with_recovery(model, context, engine.solver, engine.retry_solver)
    assert observed == [True, True, True, False]
    assert result.status == "ok" and result.seed != context.seed
    assert result.diagnostics["sdk_calls"] == 4
    assert result.diagnostics["empty_pool_recovery"] == "random_restart"
