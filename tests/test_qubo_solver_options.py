# -*- coding: utf-8 -*-
"""Regression tests for solver option validation in optimization.qubo.solve_qubo."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import kaiwu as kw
from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.optimization import qubo
from kaiwu.torch_plugin.optimization._solver_options import validate_solver_options

QUBO_MAT = np.array([[1.0, 0.25], [0.25, 2.0]], dtype=float)
LINEAR_VEC = np.array([-2.0, 0.5], dtype=float)
INIT_STATE = np.array([0, 1], dtype=int)


def _spy_qubo_conversion(monkeypatch) -> list[int]:
    """Track QuadraticLinearSolver.solve calls to verify fail-fast option validation."""
    calls: list[int] = []
    original = qubo.QuadraticLinearSolver.solve

    def _wrapped(self, quadratic_matrix, linear_vector):
        calls.append(1)
        return original(self, quadratic_matrix, linear_vector)

    monkeypatch.setattr(qubo.QuadraticLinearSolver, "solve", _wrapped)
    return calls


@pytest.mark.parametrize(
    ("solver_name", "bad_kwargs", "expected_bad_fragment", "expected_supported"),
    [
        (
            "local_search",
            {"max_iters": 10},
            r"max_iters",
            r"Supported options: max_iter",
        ),
        (
            "local_search",
            {"random_state": 0, "bogus": True},
            r"bogus, random_state",
            r"Supported options: max_iter",
        ),
        (
            "kaiwu_cim",
            {"bogus_flag": True},
            r"bogus_flag",
            r"Supported options: cleanup_records, interval, max_bits, max_precision, "
            r"precision_step, project_no, sample_number, save_dir, target_precision, task_mode",
        ),
        (
            "kaiwu_cim",
            {"max_iter": 10, "sample_numbers": 5},
            r"max_iter, sample_numbers",
            r"Supported options: .*sample_number",
        ),
        (
            "sa",
            {"max_iters": 10},
            r"max_iters",
            r"Supported options: .*max_iter.*random_state",
        ),
        (
            "sa",
            {"save_dir": "/tmp", "ising_matrix": None, "initial_binary": None},
            r"initial_binary, ising_matrix, save_dir",
            r"Supported options: ",
        ),
        (
            "split_sa",
            {"max_iters": 10, "sample_number": 5},
            r"max_iters, sample_number",
            r"Supported options: .*target_precision.*vote",
        ),
        (
            "split_sa",
            {"ising_matrix": None},
            r"ising_matrix",
            r"Supported options: ",
        ),
    ],
)
def test_solve_qubo_rejects_unsupported_options_before_conversion_or_solver(
    monkeypatch, solver_name, bad_kwargs, expected_bad_fragment, expected_supported
):
    """Unsupported options raise ValueError listing supported keys with zero work."""
    conversion_calls = _spy_qubo_conversion(monkeypatch)
    pattern = (
        rf"Unsupported option\(s\) for solver '{solver_name}': "
        rf"{expected_bad_fragment}\. {expected_supported}"
    )
    with pytest.raises(ValueError, match=pattern) as exc_info:
        qubo.solve_qubo(
            QUBO_MAT,
            LINEAR_VEC,
            INIT_STATE,
            solver=solver_name,
            **bad_kwargs,
        )
    assert "self" not in str(exc_info.value)
    assert not conversion_calls


def test_solve_qubo_rejects_unknown_solver_before_conversion_or_options(monkeypatch):
    """Unknown solver names fail immediately before QUBO conversion or option checks."""
    conversion_calls = _spy_qubo_conversion(monkeypatch)
    with pytest.raises(
        ValueError,
        match=r"Unsupported solver 'unknown_backend'\. Available solvers: ",
    ):
        qubo.solve_qubo(
            QUBO_MAT,
            LINEAR_VEC,
            INIT_STATE,
            solver="unknown_backend",
            max_iters=10,
        )
    assert not conversion_calls


def test_validate_solver_options_rejects_unknown_solver_directly():
    """Direct helper calls reject unknown solver names for both empty and non-empty kwargs."""
    with pytest.raises(ValueError, match=r"Unsupported solver 'nonexistent'"):
        validate_solver_options("nonexistent", {})
    with pytest.raises(ValueError, match=r"Unsupported solver 'nonexistent'"):
        validate_solver_options("nonexistent", {"a": 1})


def test_local_search_accepts_valid_max_iter_and_default_options():
    """local_search accepts both default kwargs and explicit max_iter."""
    sol_default = qubo.solve_qubo(
        QUBO_MAT, LINEAR_VEC, INIT_STATE, solver="local_search"
    )
    sol_explicit = qubo.solve_qubo(
        QUBO_MAT, LINEAR_VEC, INIT_STATE, solver="local_search", max_iter=5
    )
    assert sol_default.shape == (2,)
    assert np.array_equal(sol_default, np.array([1, 0]))
    assert np.array_equal(sol_explicit, np.array([1, 0]))


def test_kaiwu_cim_accepts_all_ten_documented_options(monkeypatch, tmp_path):
    """kaiwu_cim accepts every documented CIM option without rejection."""
    captured: dict[str, object] = {}

    def _fake_cim(ising_matrix, **kwargs):
        captured["shape"] = ising_matrix.shape
        captured.update(kwargs)
        return np.array([[1, -1, 1]], dtype=int)

    monkeypatch.setattr(qubo, "_solve_ising_kaiwu_cim", _fake_cim)
    result = qubo.solve_qubo(
        QUBO_MAT,
        LINEAR_VEC,
        INIT_STATE,
        solver="kaiwu_cim",
        target_precision=8,
        max_bits=64,
        max_precision=16,
        precision_step=2,
        sample_number=3,
        save_dir=tmp_path,
        cleanup_records=False,
        project_no="proj-1",
        task_mode="optimization",
        interval=5,
    )
    assert np.array_equal(result, np.array([1, 0]))
    assert captured["shape"] == (3, 3)
    assert captured["target_precision"] == 8
    assert captured["max_bits"] == 64
    assert captured["max_precision"] == 16
    assert captured["precision_step"] == 2
    assert captured["sample_number"] == 3
    assert captured["save_dir"] == tmp_path
    assert captured["cleanup_records"] is False
    assert captured["project_no"] == "proj-1"
    assert captured["task_mode"] == "optimization"
    assert captured["interval"] == 5


def test_real_sa_and_split_sa_construct_sdk_optimizer_end_to_end(monkeypatch):
    """Real SimulatedAnnealingOptimizer.__init__ accepts all validated sa/split_sa options."""
    optimizer_cls = kw.classical.SimulatedAnnealingOptimizer
    constructed: list[object] = []

    def _stub_single_process(self, ising_matrix=None, init_solution=None, rand_seed=None):
        del init_solution, rand_seed
        constructed.append(self)
        return np.ones((1, ising_matrix.shape[0]), dtype=int)

    monkeypatch.setattr(optimizer_cls, "single_process_solve", _stub_single_process)

    sdk_kwargs = {
        "initial_temperature": 50.0,
        "alpha": 0.95,
        "cutoff_temperature": 0.01,
        "iterations_per_t": 5,
        "size_limit": 2,
        "flag_evolution_history": False,
        "verbose": False,
        "rand_seed": 11,
        "process_num": 1,
    }
    sol_sa = qubo.solve_qubo(
        QUBO_MAT,
        LINEAR_VEC,
        INIT_STATE,
        solver="sa",
        max_iter=50,
        random_state=7,
        **sdk_kwargs,
    )
    sol_split = qubo.solve_qubo(
        QUBO_MAT,
        LINEAR_VEC,
        INIT_STATE,
        solver="split_sa",
        target_precision=4,
        max_bits=32,
        max_precision=4,
        precision_step=2,
        vote=False,
        random_state=3,
        max_iter=20,
        **sdk_kwargs,
    )
    assert sol_sa.shape == (2,)
    assert sol_split.shape == (2,)
    assert len(constructed) == 2
    assert all(isinstance(inst, optimizer_cls) for inst in constructed)


def test_sa_validation_uses_qubo_kw_single_source_and_handles_missing_attr(monkeypatch):
    """Validation reads qubo.kw (single source) and never leaks AttributeError."""

    class _CustomKwOptimizer:
        """Fake optimizer accepting a custom knob."""

        def __init__(self, custom_x=1, size_limit=1):
            self.custom_x = custom_x
            self.size_limit = size_limit

        def get_params(self):
            """Expose stored params."""
            return (self.custom_x, self.size_limit)

        def solve(self, matrix):
            """Return deterministic valid spin row."""
            return np.ones((1, matrix.shape[0]), dtype=int)

    fake_kw = SimpleNamespace(
        classical=SimpleNamespace(SimulatedAnnealingOptimizer=_CustomKwOptimizer)
    )
    monkeypatch.setattr(qubo, "kw", fake_kw)

    sol = qubo.solve_qubo(
        QUBO_MAT, LINEAR_VEC, INIT_STATE, solver="sa", custom_x=2
    )
    assert np.array_equal(sol, np.array([1, 1]))

    conversion_calls = _spy_qubo_conversion(monkeypatch)
    with pytest.raises(
        ValueError,
        match=r"Unsupported option\(s\) for solver 'sa': process_num\. "
        r"Supported options: custom_x, max_iter, random_state, size_limit",
    ):
        qubo.solve_qubo(
            QUBO_MAT, LINEAR_VEC, INIT_STATE, solver="sa", process_num=2
        )
    assert not conversion_calls

    # Missing SimulatedAnnealingOptimizer attribute falls back without AttributeError.
    stub_kw = SimpleNamespace(classical=SimpleNamespace())
    monkeypatch.setattr(qubo, "kw", stub_kw)
    with pytest.raises(
        ValueError,
        match=r"Unsupported option\(s\) for solver 'sa': ising_matrix\.",
    ):
        qubo.solve_qubo(
            QUBO_MAT, LINEAR_VEC, INIT_STATE, solver="sa", ising_matrix=None
        )
    with pytest.raises(
        RuntimeError,
        match=r"AIFS solver 'sa' failed\. Original error: AttributeError:",
    ):
        qubo.solve_qubo(
            QUBO_MAT, LINEAR_VEC, INIT_STATE, solver="sa", alpha=0.95
        )


def test_sa_option_validation_handles_var_keyword_and_uninspectable_optimizer(monkeypatch):
    """Fallback handles **kwargs, positional-only, and uninspectable optimizers cleanly."""

    class _VarKwOptimizer:
        """Fake optimizer accepting arbitrary **kwargs."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get_kwargs(self):
            """Expose captured kwargs."""
            return self.kwargs

        def solve(self, matrix):
            """Return deterministic valid spin row."""
            return np.ones((1, matrix.shape[0]), dtype=int)

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", _VarKwOptimizer)
    sol = qubo.solve_qubo(
        QUBO_MAT,
        LINEAR_VEC,
        INIT_STATE,
        solver="sa",
        custom_sdk_knob=42,
    )
    assert np.array_equal(sol, np.array([1, 1]))

    # Reserved internal collision keys are still rejected even under **kwargs.
    with pytest.raises(
        ValueError,
        match=r"Unsupported option\(s\) for solver 'sa': initial_binary, ising_matrix\.",
    ):
        qubo.solve_qubo(
            QUBO_MAT,
            LINEAR_VEC,
            INIT_STATE,
            solver="sa",
            ising_matrix=None,
            initial_binary=None,
        )

    # Positional-only and *args parameters are excluded from accepted keyword options.
    class _PosOnlyOptimizer:
        """Fake optimizer with positional-only and var-positional parameters."""

        def __init__(self, pos_only=1, /, *extra, alpha=0.9, size_limit=1):
            self.config = (pos_only, extra, alpha, size_limit)

        def get_config(self):
            """Expose captured config."""
            return self.config

        def solve(self, matrix):
            """Return deterministic valid spin row."""
            return np.ones((1, matrix.shape[0]), dtype=int)

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", _PosOnlyOptimizer)
    sol_pos = qubo.solve_qubo(QUBO_MAT, LINEAR_VEC, INIT_STATE, solver="sa", alpha=0.95)
    assert np.array_equal(sol_pos, np.array([1, 1]))
    with pytest.raises(
        ValueError,
        match=r"Unsupported option\(s\) for solver 'sa': extra, pos_only\. "
        r"Supported options: alpha, max_iter, random_state, size_limit",
    ):
        qubo.solve_qubo(
            QUBO_MAT,
            LINEAR_VEC,
            INIT_STATE,
            solver="sa",
            pos_only=2,
            extra=(),
        )

    # Uninspectable optimizer signature falls back safely as well.
    def _raise_sig(_obj):
        raise ValueError("no signature")

    monkeypatch.setattr(inspect, "signature", _raise_sig)
    with pytest.raises(
        ValueError,
        match=r"Unsupported option\(s\) for solver 'split_sa': ising_matrix\.",
    ):
        qubo.solve_qubo(
            QUBO_MAT,
            LINEAR_VEC,
            INIT_STATE,
            solver="split_sa",
            ising_matrix=None,
        )


def test_feature_selection_wrapper_surfaces_unsupported_solver_option():
    """FeatureSelectionWrapper.update_mask raises ValueError without modifying mask."""
    model = torch.nn.Linear(2, 1, bias=False)
    selector = FeatureSelectionWrapper(
        model,
        feature_dim=2,
        min_selected_features=0,
        solver="local_search",
        solver_kwargs={"max_iters": 10},
    )
    mask_before = selector.mask.detach().clone()
    loader = [(torch.eye(2), torch.tensor([[1.0], [0.0]]))]

    with pytest.raises(
        ValueError,
        match=r"Unsupported option\(s\) for solver 'local_search': max_iters\. "
        r"Supported options: max_iter",
    ):
        selector.update_mask(loader, torch.nn.MSELoss())

    assert torch.equal(selector.mask.detach(), mask_before)
