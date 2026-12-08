"""Regression tests for KPP caller-context attribution in MAIFS QUBO solvers."""

from __future__ import annotations

import importlib
import threading

import numpy as np
import pytest
import torch

import kaiwu as kw


def _live_modules():
    """Return the currently active plugin modules (resilient to sys.modules reloads)."""
    plugin = importlib.import_module("kaiwu.torch_plugin")
    qubo = importlib.import_module("kaiwu.torch_plugin.optimization.qubo")
    usage_stats = importlib.import_module("kaiwu.torch_plugin.usage_stats")
    return plugin, qubo, usage_stats


@pytest.fixture
def caller_context(monkeypatch):
    """Install a fresh thread-local caller context and clean usage-stats switch."""
    _, _, usage_stats = _live_modules()
    ctx = threading.local()
    ctx.source = None
    monkeypatch.setattr(usage_stats, "_kpp_caller_context", ctx)
    monkeypatch.setattr(usage_stats, "_STATS_ENABLED", None)
    monkeypatch.setattr(usage_stats, "_ENV_STATS_CACHE", None)
    monkeypatch.delenv("KPP_STATS_ENABLED", raising=False)
    return ctx


def _cim_kwargs(tmp_path):
    return {
        "save_dir": tmp_path,
        "cleanup_records": False,
        "target_precision": 4,
        "max_precision": 4,
        "max_bits": 32,
    }


def _patch_sdk_solvers(monkeypatch, caller_ctx, observed, *, fail_with=None):
    """Replace SA and CIM solver execution while recording caller-context state."""

    class RecordingSA:  # pylint: disable=too-few-public-methods
        """Offline stand-in for SimulatedAnnealingOptimizer."""

        def __init__(self, **_kwargs):
            pass

        def solve(self, matrix):
            """Record caller context during SA solve."""
            observed.append(("sa", getattr(caller_ctx, "source", None)))
            if fail_with is not None:
                raise fail_with
            return np.ones((1, matrix.shape[0]), dtype=int)

    class RecordingCIM:  # pylint: disable=too-few-public-methods
        """Offline stand-in for CIMOptimizer."""

        def __init__(self, **_kwargs):
            pass

        def solve(self, matrix):
            """Record caller context during CIM solve."""
            observed.append(("kaiwu_cim", getattr(caller_ctx, "source", None)))
            if fail_with is not None:
                raise fail_with
            return np.ones((1, matrix.shape[0]), dtype=int)

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", RecordingSA)
    monkeypatch.setattr(kw.cim, "CIMOptimizer", RecordingCIM)
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", None)


@pytest.mark.parametrize("backend", ["sa", "kaiwu_cim"])
@pytest.mark.parametrize("initial_source", [None, "outer"])
def test_solve_qubo_attributes_sdk_solves_and_restores_context(
    monkeypatch, tmp_path, caller_context, backend, initial_source
):
    """SA and CIM QUBO solves set kpp caller attribution and restore prior state."""
    _, qubo, _ = _live_modules()
    observed = []
    _patch_sdk_solvers(monkeypatch, caller_context, observed)
    caller_context.source = initial_source

    quadratic = np.zeros((2, 2))
    linear = np.array([-2.0, 4.0])
    kwargs = _cim_kwargs(tmp_path) if backend == "kaiwu_cim" else {}

    qubo.solve_qubo(quadratic, linear, np.array([0, 0]), solver=backend, **kwargs)

    assert observed == [(backend, "kpp")]
    assert caller_context.source == initial_source


@pytest.mark.parametrize("backend", ["sa", "kaiwu_cim"])
def test_feature_selection_wrapper_attributes_mask_update_solves(
    monkeypatch, tmp_path, caller_context, backend
):
    """FeatureSelectionWrapper.update_mask propagates kpp attribution to SDK solvers."""
    plugin, _, _ = _live_modules()
    observed = []
    _patch_sdk_solvers(monkeypatch, caller_context, observed)

    model = torch.nn.Linear(2, 1, bias=False)
    kwargs = _cim_kwargs(tmp_path) if backend == "kaiwu_cim" else {}
    selector = plugin.FeatureSelectionWrapper(
        model,
        feature_dim=2,
        solver=backend,
        solver_kwargs=kwargs,
        min_selected_features=0,
    )
    batch = [(torch.eye(2), torch.tensor([[1.0], [0.0]]))]

    selector.update_mask(batch, torch.nn.MSELoss())

    assert observed == [(backend, "kpp")]
    assert caller_context.source is None


@pytest.mark.parametrize("backend", ["sa", "kaiwu_cim"])
def test_solve_qubo_respects_disabled_usage_stats(
    monkeypatch, tmp_path, caller_context, backend
):
    """Disabling usage stats prevents MAIFS SDK solves from setting kpp attribution."""
    plugin, qubo, _ = _live_modules()
    observed = []
    _patch_sdk_solvers(monkeypatch, caller_context, observed)
    caller_context.source = "existing"

    plugin.disable_usage_stats()
    try:
        kwargs = _cim_kwargs(tmp_path) if backend == "kaiwu_cim" else {}
        qubo.solve_qubo(
            np.zeros((2, 2)),
            np.array([-2.0, 4.0]),
            np.array([0, 0]),
            solver=backend,
            **kwargs,
        )
    finally:
        plugin.enable_usage_stats()

    assert observed == [(backend, "existing")]
    assert caller_context.source == "existing"


@pytest.mark.parametrize("backend", ["sa", "kaiwu_cim"])
def test_solve_qubo_restores_caller_context_on_solver_error(
    monkeypatch, tmp_path, caller_context, backend
):
    """Caller context is restored when the underlying SDK optimizer raises."""
    _, qubo, _ = _live_modules()
    observed = []
    _patch_sdk_solvers(
        monkeypatch,
        caller_context,
        observed,
        fail_with=OSError("simulated solver failure"),
    )
    caller_context.source = "outer"

    kwargs = _cim_kwargs(tmp_path) if backend == "kaiwu_cim" else {}
    with pytest.raises(RuntimeError, match="simulated solver failure"):
        qubo.solve_qubo(
            np.zeros((2, 2)),
            np.array([-2.0, 4.0]),
            np.array([0, 0]),
            solver=backend,
            **kwargs,
        )

    assert observed == [(backend, "kpp")]
    assert caller_context.source == "outer"


def test_local_search_does_not_set_caller_context(caller_context):
    """Local search does not invoke a Kaiwu SDK optimizer or alter caller context."""
    _, qubo, _ = _live_modules()
    caller_context.source = "outer"
    qubo.solve_qubo(
        np.zeros((2, 2)),
        np.array([-2.0, 4.0]),
        np.array([0, 0]),
        solver="local_search",
    )
    assert caller_context.source == "outer"


@pytest.mark.parametrize("backend", ["sa", "kaiwu_cim"])
def test_solve_qubo_succeeds_without_sdk_caller_context_hook(
    monkeypatch, tmp_path, backend
):
    """Solvers remain functional when the installed SDK omits _caller_context."""
    _, qubo, usage_stats = _live_modules()
    observed = []
    monkeypatch.setattr(usage_stats, "_kpp_caller_context", None)
    _patch_sdk_solvers(monkeypatch, None, observed)

    kwargs = _cim_kwargs(tmp_path) if backend == "kaiwu_cim" else {}
    result = qubo.solve_qubo(
        np.zeros((2, 2)),
        np.array([-2.0, 4.0]),
        np.array([0, 0]),
        solver=backend,
        **kwargs,
    )

    assert observed == [(backend, None)]
    assert result.shape == (2,)
