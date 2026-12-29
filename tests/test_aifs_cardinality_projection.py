"""Regression tests for AIFS empty-mask recovery and cardinality_k projection."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.optimization import plugin


@pytest.mark.parametrize(
    ("feature_dim", "cardinality_k"),
    [
        (6, 1),
        (20, 1),
        (20, 2),
        (20, 3),
        (25, 2),
    ],
)
def test_empty_mask_recovery_respects_small_cardinality_k(
    feature_dim: int,
    cardinality_k: int,
) -> None:
    """Implicit min_selected_features must not overshoot cardinality_k on empty masks."""
    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=feature_dim,
        cardinality_k=cardinality_k,
    )
    assert selector.min_selected_features == cardinality_k

    quadratic = np.zeros((feature_dim, feature_dim), dtype=float)
    linear = np.arange(feature_dim, dtype=float)
    # Make the last `cardinality_k` indices strictly cheapest to verify greedy order.
    expected_indices = list(range(feature_dim - cardinality_k, feature_dim))
    for rank, idx in enumerate(expected_indices):
        linear[idx] = -10.0 + rank

    projected = selector._project_selected_feature_count(
        np.zeros(feature_dim, dtype=int),
        quadratic,
        linear,
    )

    assert int(projected.sum()) == cardinality_k
    assert np.flatnonzero(projected).tolist() == expected_indices


def test_empty_mask_recovery_respects_zero_cardinality_k() -> None:
    """A zero cardinality target with implicit minimum should keep an empty mask empty."""
    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=0,
    )
    assert selector.min_selected_features == 0

    projected = selector._project_selected_feature_count(
        np.zeros(20, dtype=int),
        np.eye(20),
        np.arange(20, dtype=float),
    )

    assert int(projected.sum()) == 0


@pytest.mark.parametrize("cardinality_k", [4, 10, 20])
def test_empty_mask_recovery_uses_implicit_minimum_when_cardinality_k_is_larger(
    cardinality_k: int,
) -> None:
    """When cardinality_k >= ceil(0.2 * feature_dim), implicit minimum stays ceil(0.2 * d)."""
    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=cardinality_k,
    )
    assert selector.min_selected_features == 4

    projected = selector._project_selected_feature_count(
        np.zeros(20, dtype=int),
        np.zeros((20, 20), dtype=float),
        np.arange(20, dtype=float),
    )

    assert int(projected.sum()) == 4
    assert np.flatnonzero(projected).tolist() == [0, 1, 2, 3]


def test_empty_and_nonempty_projection_without_cardinality_k() -> None:
    """Without cardinality_k, empty masks recover to ceil(0.2*d) while non-empty masks stay."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=20)
    assert selector.min_selected_features == 4

    quadratic = np.zeros((20, 20), dtype=float)
    linear = np.arange(20, dtype=float)

    recovered = selector._project_selected_feature_count(
        np.zeros(20, dtype=int),
        quadratic,
        linear,
    )
    assert int(recovered.sum()) == 4
    assert np.flatnonzero(recovered).tolist() == [0, 1, 2, 3]

    sparse_candidate = np.zeros(20, dtype=int)
    sparse_candidate[[5, 11]] = 1
    kept = selector._project_selected_feature_count(sparse_candidate, quadratic, linear)
    assert np.array_equal(kept, sparse_candidate)


def test_nonempty_candidates_around_cardinality_k_with_implicit_minimum() -> None:
    """Non-empty masks below or above soft cardinality_k are only clipped by hard bounds."""
    quadratic = np.zeros((20, 20), dtype=float)
    linear = np.arange(20, dtype=float)

    # 0 < selected_count < cardinality_k: kept when min_selected_features is implicit.
    selector_below = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=3,
    )
    one_hot = np.zeros(20, dtype=int)
    one_hot[9] = 1
    assert np.array_equal(
        selector_below._project_selected_feature_count(one_hot, quadratic, linear),
        one_hot,
    )

    # cardinality_k < selected_count <= max_selected_features: kept (soft penalty target).
    selector_above = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=1,
    )
    three_hot = np.zeros(20, dtype=int)
    three_hot[[2, 7, 14]] = 1
    assert np.array_equal(
        selector_above._project_selected_feature_count(three_hot, quadratic, linear),
        three_hot,
    )

    # selected_count > max_selected_features: trimmed to max_selected_features.
    selector_capped = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=1,
        max_selected_features=2,
    )
    trimmed = selector_capped._project_selected_feature_count(
        three_hot,
        quadratic,
        linear,
    )
    assert int(trimmed.sum()) == 2
    assert np.flatnonzero(trimmed).tolist() == [2, 7]


def test_implicit_minimum_also_respects_max_selected_features() -> None:
    """Empty-mask recovery respects min(implicit_min, max_selected_features, cardinality_k)."""
    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=3,
        max_selected_features=2,
    )
    assert selector.min_selected_features == 2

    projected = selector._project_selected_feature_count(
        np.zeros(20, dtype=int),
        np.zeros((20, 20), dtype=float),
        np.arange(20, dtype=float),
    )
    assert int(projected.sum()) == 2
    assert np.flatnonzero(projected).tolist() == [0, 1]

    zero_cap = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=2,
        max_selected_features=0,
    )
    assert zero_cap.min_selected_features == 0
    assert int(
        zero_cap._project_selected_feature_count(
            np.ones(20, dtype=int),
            np.zeros((20, 20), dtype=float),
            np.arange(20, dtype=float),
        ).sum()
    ) == 0


def test_explicit_min_selected_features_is_always_honored() -> None:
    """An explicit min_selected_features remains a hard lower bound regardless of cardinality_k."""
    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=1,
        min_selected_features=4,
    )
    assert selector.min_selected_features == 4

    quadratic = np.zeros((20, 20), dtype=float)
    linear = np.arange(20, dtype=float)

    from_empty = selector._project_selected_feature_count(
        np.zeros(20, dtype=int),
        quadratic,
        linear,
    )
    assert int(from_empty.sum()) == 4

    partial = np.zeros(20, dtype=int)
    partial[[10, 15]] = 1
    from_partial = selector._project_selected_feature_count(partial, quadratic, linear)
    assert int(from_partial.sum()) == 4
    assert np.flatnonzero(from_partial).tolist() == [0, 1, 10, 15]

    explicit_zero = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=20,
        cardinality_k=2,
        min_selected_features=0,
    )
    assert explicit_zero.min_selected_features == 0
    assert int(
        explicit_zero._project_selected_feature_count(
            np.zeros(20, dtype=int),
            quadratic,
            linear,
        ).sum()
    ) == 0


def test_post_init_cardinality_and_max_updates_respected_for_implicit_minimum() -> None:
    """Updating cardinality_k or max_selected_features after __init__ still bounds recovery."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=20)
    assert selector.min_selected_features == 4
    selector.cardinality_k = 1

    projected = selector._project_selected_feature_count(
        np.zeros(20, dtype=int),
        np.zeros((20, 20), dtype=float),
        np.arange(20, dtype=float),
    )
    assert int(projected.sum()) == 1
    assert np.flatnonzero(projected).tolist() == [0]

    selector.cardinality_k = 3
    selector.max_selected_features = 2
    projected_capped = selector._project_selected_feature_count(
        np.zeros(20, dtype=int),
        np.zeros((20, 20), dtype=float),
        np.arange(20, dtype=float),
    )
    assert int(projected_capped.sum()) == 2
    assert np.flatnonzero(projected_capped).tolist() == [0, 1]


def test_update_mask_end_to_end_recovers_to_cardinality_k_with_local_search() -> None:
    """Real local_search returning an all-zero mask recovers to exactly cardinality_k=1."""
    model = nn.Linear(20, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
        model.weight[0, 7] = 2.0

    # Target > current masked output makes feature 7's mask gradient negative,
    # while large lambda_reg makes the unconstrained QUBO minimizer all-zero.
    selector = FeatureSelectionWrapper(
        model,
        feature_dim=20,
        lambda_reg=50.0,
        cardinality_k=1,
        cardinality_penalty=1.0,
        solver="local_search",
    )
    with torch.no_grad():
        selector.mask.zero_()

    x = torch.ones(4, 20)
    y = torch.full((4, 1), 3.0)
    mask = selector.update_mask([(x, y)], nn.MSELoss(), hessian_mode="first_order")

    assert int(mask.sum()) == 1
    assert selector.num_selected() == 1
    assert selector.selected_indices().tolist() == [7]


@pytest.mark.parametrize("cardinality_k", [1, 2])
def test_update_mask_recovers_empty_solver_proposal_to_cardinality_k(
    monkeypatch: pytest.MonkeyPatch,
    cardinality_k: int,
) -> None:
    """update_mask respects cardinality_k when the QUBO solver proposes an all-zero mask."""
    monkeypatch.setattr(
        plugin,
        "solve_qubo",
        lambda *_args, **_kwargs: np.zeros(20, dtype=int),
    )

    model = nn.Linear(20, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.linspace(0.1, 2.0, 20).unsqueeze(0))

    selector = FeatureSelectionWrapper(
        model,
        feature_dim=20,
        cardinality_k=cardinality_k,
    )
    x = torch.ones(4, 20)
    y = torch.zeros(4, 1)
    mask = selector.update_mask([(x, y)], nn.MSELoss())

    assert int(mask.sum()) == cardinality_k
    assert selector.num_selected() == cardinality_k
    assert np.array_equal(selector.get_support().astype(int), mask)


def test_projection_rejects_invalid_candidate_shape_or_values() -> None:
    """Candidate shape and binary-value validation remain enforced."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=6, cardinality_k=1)
    quadratic = np.zeros((6, 6), dtype=float)
    linear = np.zeros(6, dtype=float)

    with pytest.raises(ValueError, match="shape"):
        selector._project_selected_feature_count(np.zeros(5, dtype=int), quadratic, linear)
    with pytest.raises(ValueError, match="binary"):
        selector._project_selected_feature_count(
            np.array([0, 2, 0, 0, 0, 0]),
            quadratic,
            linear,
        )
