"""Regression tests for cardinality-preserving swaps in AIFS support capping."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.aifs import plugin


def _qubo_objective(
    mask: np.ndarray,
    quadratic: np.ndarray,
    linear: np.ndarray,
) -> float:
    """Evaluate 0.5 * m^T Q m + l^T m."""
    vec = np.asarray(mask, dtype=float)
    return float(0.5 * vec @ quadratic @ vec + linear @ vec)


def test_update_mask_performs_swap_under_cardinality_penalty(monkeypatch) -> None:
    """A cardinality-penalized update accepts a 2-bit swap instead of freezing."""
    model = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        # Features 0, 1 hurt the zero-target loss while features 2, 3 lower it
        # via a positive target alignment in the training batch.
        model.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0]]))

    selector = FeatureSelectionWrapper(
        model,
        feature_dim=4,
        cardinality_k=2,
        cardinality_penalty=10.0,
        min_selected_features=2,
        max_selected_features=2,
        max_support_changes=2,
    )
    with torch.no_grad():
        selector.mask.copy_(torch.tensor([1.0, 1.0, 0.0, 0.0]))

    def fake_solve_qubo(
        quadratic_matrix: np.ndarray,
        linear_vector: np.ndarray,
        initial_state: np.ndarray,
        solver: str,
        **solver_kwargs: object,
    ) -> np.ndarray:
        _ = quadratic_matrix, linear_vector, initial_state, solver, solver_kwargs
        return np.array([0, 0, 1, 1], dtype=int)

    monkeypatch.setattr(plugin, "solve_qubo", fake_solve_qubo)

    # Active features [0, 1] produce prediction -2 vs target +2 (large error),
    # while inactive features [2, 3] have positive signal pushing toward +2.
    loader = [
        (
            torch.tensor([[-1.0, -1.0, 2.0, 3.0]]),
            torch.tensor([[2.0]]),
        )
    ]
    grad, hess = selector.compute_mask_derivatives(loader, nn.MSELoss())
    q_mat, l_vec = selector._build_qubo(grad, hess)
    before_mask = np.array([1, 1, 0, 0], dtype=int)
    before_obj = _qubo_objective(before_mask, q_mat, l_vec)

    updated = selector.update_mask(loader, nn.MSELoss())

    assert int(updated.sum()) == 2
    assert int(np.count_nonzero(updated != before_mask)) == 2
    assert _qubo_objective(updated, q_mat, l_vec) < before_obj


def test_limit_support_changes_swap_matches_exact_quadratic_delta() -> None:
    """With off-diagonal interactions, the chosen swap minimizes exact QUBO energy."""
    current = np.array([1, 1, 0, 0, 0], dtype=int)
    proposed = np.array([0, 0, 1, 1, 1], dtype=int)

    # Asymmetric quadratic matrix + strong cardinality penalty at k=2.
    base_q = np.array(
        [
            [0.4, -0.2, 0.6, -1.5, 0.1],
            [0.4, 0.2, -0.3, 0.5, -0.8],
            [-0.2, 0.1, 0.3, 0.2, 0.0],
            [0.5, -0.1, 0.0, 0.6, 0.2],
            [0.3, 0.2, -0.4, 0.0, 0.5],
        ],
        dtype=float,
    )
    penalty = 20.0
    quadratic = base_q + 2.0 * penalty * np.ones((5, 5), dtype=float)
    linear = np.array([0.5, 0.2, -1.0, -0.4, -0.9], dtype=float) - 2.0 * penalty * 2

    actual = FeatureSelectionWrapper._limit_support_changes(
        current,
        proposed,
        quadratic,
        linear,
        max_changes=2,
    )

    sym_q = 0.5 * (quadratic + quadratic.T)
    candidates = []
    for drop_idx in (0, 1):
        for add_idx in (2, 3, 4):
            cand = current.copy()
            cand[drop_idx] = 0
            cand[add_idx] = 1
            candidates.append((_qubo_objective(cand, sym_q, linear), drop_idx, add_idx, cand))
    best_obj, _, _, best_cand = min(candidates, key=lambda item: (item[0], item[1], item[2]))

    assert best_obj < _qubo_objective(current, sym_q, linear)
    np.testing.assert_array_equal(actual, best_cand)


def test_limit_support_changes_respects_budget_and_non_improving_proposals() -> None:
    """Budget caps of 0, 1, and 3 are never exceeded and worsening proposals are rejected."""
    penalty = 10.0
    quadratic = 2.0 * penalty * np.ones((4, 4), dtype=float)
    linear = np.array([0.0, 0.0, -2.0, -3.0], dtype=float) - 2.0 * penalty * 2
    current = np.array([1, 1, 0, 0], dtype=int)
    proposed = np.array([0, 0, 1, 1], dtype=int)

    for budget, expected_flips in ((0, 0), (1, 0), (2, 2), (3, 2)):
        result = FeatureSelectionWrapper._limit_support_changes(
            current, proposed, quadratic, linear, max_changes=budget
        )
        assert int(np.count_nonzero(result != current)) == expected_flips
        assert int(result.sum()) == 2

    # When proposed is strictly worse than current, no swap is accepted.
    worse_linear = np.array([-3.0, -2.0, 0.0, 0.0], dtype=float) - 2.0 * penalty * 2
    unchanged = FeatureSelectionWrapper._limit_support_changes(
        current, proposed, quadratic, worse_linear, max_changes=2
    )
    np.testing.assert_array_equal(unchanged, current)


def test_limit_support_changes_keeps_single_bit_steps_when_improving() -> None:
    """Single-bit flips remain preferred whenever they directly lower the objective."""
    quadratic = np.zeros((4, 4), dtype=float)
    linear = np.array([-5.0, -1.0, -4.0, -2.0], dtype=float)
    current = np.array([0, 0, 0, 0], dtype=int)
    proposed = np.array([1, 1, 1, 1], dtype=int)

    result = FeatureSelectionWrapper._limit_support_changes(
        current, proposed, quadratic, linear, max_changes=2
    )
    np.testing.assert_array_equal(result, np.array([1, 0, 1, 0], dtype=int))
