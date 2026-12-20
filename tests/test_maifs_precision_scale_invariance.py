# -*- coding: utf-8 -*-
"""Regression tests for scale invariance in MAIFS precision splitting."""

from __future__ import annotations

import inspect
from itertools import product
import math
import warnings

import kaiwu as kw
import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.optimization import qubo
from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


def _sdk_minimum(matrix: np.ndarray) -> np.ndarray:
    """Return an exact minimum-energy spin state under Kaiwu's Hamiltonian."""
    spins = np.array(list(product((-1, 1), repeat=len(matrix))))
    energies = kw.common.hamiltonian(matrix, spins)
    return spins[[int(np.argmin(energies))]]


@pytest.fixture
def offline_cim(monkeypatch):
    """Run real Kaiwu precision/splitting locally while stubbing cloud calls."""
    signature = inspect.signature(kw.cim.CIMOptimizer)
    submitted: list[np.ndarray] = []

    class OfflineCIM:
        def __init__(self, **kwargs):
            signature.bind(**kwargs)

        def solve(self, matrix):
            submitted.append(np.array(matrix, copy=True))
            return _sdk_minimum(matrix)

    monkeypatch.setattr(kw.cim, "CIMOptimizer", OfflineCIM)
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", None)
    return submitted


@pytest.mark.parametrize(
    "scale",
    [1e-315, 1e-300, 1e-100, 1e-20, 1e-12, 1e-11, 1e20, 1e100, 1e307],
)
def test_adjust_to_precision_is_scale_invariant_across_small_and_large_magnitudes(
    scale: float,
):
    """Positive scaling must not crash below 1e-10 or overflow near float64 max."""
    base = np.array(
        [
            [0.0, 1.0, -math.pi],
            [1.0, 0.0, math.e],
            [-math.pi, math.e, 0.0],
        ],
        dtype=np.float64,
    )
    expected, _ = qubo.PrecisionSplitExplorer._adjust_to_precision(base, 8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        adjusted, _ = qubo.PrecisionSplitExplorer._adjust_to_precision(base * scale, 8)

    assert not caught, f"Unexpected runtime warnings: {[str(w.message) for w in caught]}"
    np.testing.assert_array_equal(adjusted, expected)


@pytest.mark.parametrize("scale", [1e-300, 1e-12, 1.0, 1e100, 1e307])
def test_adjust_to_precision_rescales_finite_multiplier_for_exact_rational_matrices(
    scale: float,
):
    """Finite precision multipliers must map the original matrix to the integer grid."""
    base = np.array(
        [
            [0.0, -0.5, 0.5],
            [-0.5, 0.0, 1.0],
            [0.5, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    expected_matrix, _ = qubo.PrecisionSplitExplorer._adjust_to_precision(base, 4)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        adjusted, info = qubo.PrecisionSplitExplorer._adjust_to_precision(
            base * scale,
            4,
        )

    assert not caught, f"Unexpected runtime warnings: {[str(w.message) for w in caught]}"
    np.testing.assert_array_equal(adjusted, expected_matrix)
    multiplier = float(info["multiplier"])
    assert np.isfinite(multiplier) and multiplier > 0.0
    np.testing.assert_allclose(adjusted, (base * scale) * multiplier, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("scale", [1e-12, 1e307])
def test_precision_split_explorer_search_matches_unit_scale_plan(scale: float):
    """PrecisionSplitExplorer.search should build identical split matrices across scales."""
    base = np.array(
        [
            [0.0, 1.0, -math.pi],
            [1.0, 0.0, math.e],
            [-math.pi, math.e, 0.0],
        ],
        dtype=np.float64,
    )
    unit_explorer = qubo.PrecisionSplitExplorer(
        max_bits=32,
        target_precision=8,
        max_precision=8,
        start_precision=8,
    )
    unit_plan = unit_explorer.search(base)

    scaled_explorer = qubo.PrecisionSplitExplorer(
        max_bits=32,
        target_precision=8,
        max_precision=8,
        start_precision=8,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        scaled_plan = scaled_explorer.search(base * scale)

    assert not caught, f"Unexpected runtime warnings: {[str(w.message) for w in caught]}"
    np.testing.assert_array_equal(
        scaled_plan.adjusted_matrix,
        unit_plan.adjusted_matrix,
    )
    np.testing.assert_array_equal(scaled_plan.split_matrix, unit_plan.split_matrix)
    np.testing.assert_array_equal(scaled_plan.last_var_idx, unit_plan.last_var_idx)
    assert scaled_plan.adjusted_matrix.dtype.kind in "iu"


def test_feature_selection_wrapper_kaiwu_cim_handles_small_scale_regression(
    offline_cim,
    tmp_path,
):
    """Small-scale MSE objectives (~1e-12) must work under solver='kaiwu_cim'."""
    scale = 1e-6
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[scale, 0.0]]))

    selector = FeatureSelectionWrapper(
        model,
        feature_dim=2,
        lambda_reg=0.125 * (scale ** 2),
        solver="kaiwu_cim",
        solver_kwargs={
            "save_dir": tmp_path,
            "cleanup_records": False,
            "target_precision": 8,
            "max_precision": 8,
            "max_bits": 32,
        },
        min_selected_features=0,
    )
    inputs = torch.eye(2)
    targets = torch.tensor([[scale], [0.0]])

    mask = selector.update_mask([(inputs, targets)], torch.nn.MSELoss())

    assert len(offline_cim) == 1
    np.testing.assert_array_equal(mask, np.array([1.0, 0.0]))
    np.testing.assert_array_equal(selector.get_support(), np.array([True, False]))
