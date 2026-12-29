"""Regression tests for AIFS split_sa option forwarding, RNG isolation, and attribution."""

from itertools import product
import threading

import numpy as np
import pytest
import torch

import kaiwu as kw
from kaiwu.torch_plugin import usage_stats
from kaiwu.torch_plugin.aifs import qubo
from kaiwu.torch_plugin.aifs.plugin import FeatureSelectionWrapper


def _binary_states(size: int) -> np.ndarray:
    return np.array(list(product((0, 1), repeat=size)), dtype=int)


def _qubo_energies(
    states: np.ndarray,
    quadratic: np.ndarray,
    linear: np.ndarray,
) -> np.ndarray:
    return np.array(
        [0.5 * float(bits @ quadratic @ bits) + float(linear @ bits) for bits in states],
        dtype=float,
    )


def _sdk_minimum(matrix: np.ndarray) -> np.ndarray:
    spins = np.array(list(product((-1, 1), repeat=len(matrix))), dtype=int)
    energies = kw.common.hamiltonian(matrix, spins)
    return spins[[int(np.argmin(energies))]]


@pytest.fixture(autouse=True)
def _preserve_caller_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.fixture
def offline_split_sa(monkeypatch):
    """Run real PrecisionSplitExplorer and SA setup while replacing licensed annealing."""
    optimizer_class = kw.classical.SimulatedAnnealingOptimizer
    original_init = qubo.PrecisionSplitExplorer.__init__
    state = {
        "explorers": [],
        "optimizers": [],
        "caller_sources": [],
        "rng_draws": [],
        "raise_error": None,
    }

    def tracked_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        state["explorers"].append(self)

    def single_process(instance, ising_matrix=None, init_solution=None, rand_seed=None):
        assert type(instance) is optimizer_class
        instance.set_matrix(ising_matrix)
        state["optimizers"].append(instance)
        ctx = usage_stats._kpp_caller_context
        state["caller_sources"].append(
            None if ctx is None else getattr(ctx, "source", None)
        )
        state["rng_draws"].append(float(np.random.rand()))
        if state["raise_error"] is not None:
            raise state["raise_error"]
        return _sdk_minimum(instance.matrix)

    monkeypatch.setattr(qubo.PrecisionSplitExplorer, "__init__", tracked_init)
    monkeypatch.setattr(optimizer_class, "single_process_solve", single_process)
    return state


def test_split_sa_forwards_all_precision_split_explorer_options_via_solve_qubo(
    offline_split_sa,
):
    quadratic = np.array([[2.0, 0.0], [4.0, -2.0]])
    linear = np.array([-3.0, 4.0])
    states = _binary_states(2)
    expected = _qubo_energies(states, quadratic, linear)

    result = qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=states[0],
        solver="split_sa",
        target_precision=4,
        max_bits=32,
        max_precision=6,
        precision_step=2,
        start_precision=4,
        min_increment=1.0,
        penalty=20.0,
        round_to_increment=False,
        size_limit=2,
    )

    assert len(offline_split_sa["explorers"]) == 1
    explorer = offline_split_sa["explorers"][0]
    assert explorer.target_precision == 4
    assert explorer.max_bits == 32
    assert explorer.max_precision == 6
    assert explorer.precision_step == 2
    assert explorer.start_precision == 4
    assert explorer.min_precision == 4
    assert explorer.min_increment == pytest.approx(1.0)
    assert explorer.penalty == pytest.approx(20.0)
    assert explorer.round_to_increment is False
    assert offline_split_sa["optimizers"][-1]._size_limit == 2
    assert _qubo_energies(result[None], quadratic, linear)[0] == pytest.approx(
        expected.min()
    )


def test_split_sa_forwards_min_precision_alias_and_validates_bounds(offline_split_sa):
    quadratic = np.zeros((2, 2))
    linear = np.array([-2.0, 4.0])
    states = _binary_states(2)

    result = qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=states[0],
        solver="split_sa",
        target_precision=4,
        min_precision=5,
        max_precision=6,
        max_bits=32,
    )

    explorer = offline_split_sa["explorers"][-1]
    assert explorer.start_precision == 5
    assert explorer.min_precision == 5
    np.testing.assert_array_equal(result, np.array([1, 0]))

    with pytest.raises(ValueError, match="start_precision"):
        qubo.solve_qubo(
            quadratic,
            linear,
            initial_state=states[0],
            solver="split_sa",
            target_precision=4,
            start_precision=1,
            max_precision=6,
            max_bits=32,
        )

    with pytest.raises(ValueError, match="max_precision"):
        qubo.solve_qubo(
            quadratic,
            linear,
            initial_state=states[0],
            solver="split_sa",
            target_precision=4,
            min_precision=8,
            max_precision=6,
            max_bits=32,
        )


def test_split_sa_forwards_options_through_feature_selection_wrapper(offline_split_sa):
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 0.0]]))

    selector = FeatureSelectionWrapper(
        model,
        feature_dim=2,
        lambda_reg=0.125,
        solver="split_sa",
        solver_kwargs={
            "target_precision": 4,
            "max_precision": 4,
            "max_bits": 32,
            "start_precision": 4,
            "min_increment": 1.0,
            "penalty": 5.0,
            "round_to_increment": False,
            "size_limit": 2,
        },
        min_selected_features=0,
    )

    states = _binary_states(2)
    objectives = [0.5 * (a - 1) ** 2 + 0.125 * (a + b) for a, b in states]
    result = selector.update_mask(
        [(torch.eye(2), torch.tensor([[1.0], [0.0]]))],
        torch.nn.MSELoss(),
    )

    explorer = offline_split_sa["explorers"][-1]
    assert explorer.start_precision == 4
    assert explorer.min_increment == pytest.approx(1.0)
    assert explorer.penalty == pytest.approx(5.0)
    assert explorer.round_to_increment is False
    assert offline_split_sa["optimizers"][-1]._size_limit == 2
    np.testing.assert_array_equal(result, states[int(np.argmin(objectives))])


def test_split_sa_rejects_unknown_optimizer_kwargs(offline_split_sa):
    with pytest.raises(RuntimeError, match="unexpected keyword argument"):
        qubo.solve_qubo(
            np.zeros((2, 2)),
            np.array([-2.0, 4.0]),
            initial_state=np.array([0, 0]),
            solver="split_sa",
            target_precision=4,
            max_precision=4,
            max_bits=32,
            unknown_split_sa_option=123,
        )


def test_split_sa_preserves_caller_numpy_rng_state_and_applies_random_state(
    offline_split_sa,
):
    quadratic = np.zeros((2, 2))
    linear = np.array([-2.0, 4.0])

    np.random.seed(2026)
    expected_sequence = np.random.rand(5)

    np.random.seed(2026)
    qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=np.array([0, 0]),
        solver="split_sa",
        target_precision=4,
        max_precision=4,
        max_bits=32,
        random_state=77,
    )
    actual_sequence = np.random.rand(5)
    np.testing.assert_array_equal(actual_sequence, expected_sequence)

    qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=np.array([0, 0]),
        solver="split_sa",
        target_precision=4,
        max_precision=4,
        max_bits=32,
        random_state=77,
    )
    qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=np.array([0, 0]),
        solver="split_sa",
        target_precision=4,
        max_precision=4,
        max_bits=32,
        random_state=88,
    )
    assert offline_split_sa["rng_draws"][0] == offline_split_sa["rng_draws"][1]
    assert offline_split_sa["rng_draws"][0] != offline_split_sa["rng_draws"][2]
    assert (
        offline_split_sa["optimizers"][0]._rand_seed
        == offline_split_sa["optimizers"][1]._rand_seed
    )
    assert (
        offline_split_sa["optimizers"][0]._rand_seed
        != offline_split_sa["optimizers"][2]._rand_seed
    )


def test_split_sa_restores_caller_numpy_rng_state_on_solver_error(offline_split_sa):
    quadratic = np.zeros((2, 2))
    linear = np.array([-2.0, 4.0])

    np.random.seed(4321)
    expected_sequence = np.random.rand(5)

    offline_split_sa["raise_error"] = RuntimeError("simulated solver failure")
    np.random.seed(4321)
    with pytest.raises(RuntimeError, match="simulated solver failure"):
        qubo.solve_qubo(
            quadratic,
            linear,
            initial_state=np.array([0, 0]),
            solver="split_sa",
            target_precision=4,
            max_precision=4,
            max_bits=32,
            random_state=99,
        )

    actual_sequence = np.random.rand(5)
    np.testing.assert_array_equal(actual_sequence, expected_sequence)


def test_split_sa_attributes_solve_with_kpp_caller_context(
    offline_split_sa,
    monkeypatch,
):
    ctx = threading.local()
    monkeypatch.setattr(usage_stats, "_kpp_caller_context", ctx)
    monkeypatch.setattr(usage_stats, "_STATS_ENABLED", True)

    quadratic = np.zeros((2, 2))
    linear = np.array([-2.0, 4.0])

    # Default (no outer caller): attributed as "kpp" during solve and restored to None.
    qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=np.array([0, 0]),
        solver="split_sa",
        target_precision=4,
        max_precision=4,
        max_bits=32,
    )
    assert offline_split_sa["caller_sources"][-1] == "kpp"
    assert getattr(ctx, "source", None) is None

    # Nested outer caller and exception safety: restored to outer value even on failure.
    ctx.source = "outer_caller"
    offline_split_sa["raise_error"] = RuntimeError("solver boom")
    with pytest.raises(RuntimeError, match="solver boom"):
        qubo.solve_qubo(
            quadratic,
            linear,
            initial_state=np.array([0, 0]),
            solver="split_sa",
            target_precision=4,
            max_precision=4,
            max_bits=32,
        )
    assert offline_split_sa["caller_sources"][-1] == "kpp"
    assert ctx.source == "outer_caller"

    # Disabled stats: caller context is left untouched.
    offline_split_sa["raise_error"] = None
    ctx.source = None
    monkeypatch.setattr(usage_stats, "_STATS_ENABLED", False)
    qubo.solve_qubo(
        quadratic,
        linear,
        initial_state=np.array([0, 0]),
        solver="split_sa",
        target_precision=4,
        max_precision=4,
        max_bits=32,
    )
    assert offline_split_sa["caller_sources"][-1] is None
